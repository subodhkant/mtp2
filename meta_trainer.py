"""
Meta-Learning Training Framework for Writer-Adaptive HTR

Implements:
1. MAML-style bi-level optimization
2. Episode-based training (each writer is an episode)
3. Inner loop: adapt on unlabeled examples with auxiliary tasks
4. Outer loop: optimize primary HTR task on labeled examples
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from typing import Dict, List, Tuple
import copy
from tqdm import tqdm


class MetaLearningTrainer:
    """
    Meta-learning trainer for writer-adaptive HTR
    
    Key idea: Learn model parameters that can quickly adapt to new writers
    via a few gradient steps on auxiliary tasks
    """
    def __init__(
        self,
        model: nn.Module,
        inner_lr: float = 1e-3,
        outer_lr: float = 1e-4,
        num_inner_steps: int = 5,
        device: str = 'cuda'
    ):
        self.model = model.to(device)
        self.device = device
        
        # Meta-learning hyperparameters
        self.inner_lr = inner_lr
        self.outer_lr = outer_lr
        self.num_inner_steps = num_inner_steps
        
        # Outer loop optimizer
        self.meta_optimizer = optim.Adam(model.parameters(), lr=outer_lr)
        
        # Track which parameters to adapt in inner loop
        # Typically: encoder parameters only
        self.adaptable_params = []
        for name, param in model.named_parameters():
            if 'encoder' in name or 'style_encoder' in name:
                self.adaptable_params.append(param)
    
    def meta_train_step(
        self,
        support_images: torch.Tensor,
        support_masked: torch.Tensor,
        query_images: torch.Tensor,
        query_tokens: torch.Tensor,
        writer_ids: torch.Tensor = None
    ) -> Dict[str, float]:
        """
        Single meta-training step
        
        Args:
            support_images: [B, 3, H, W] unlabeled images for adaptation
            support_masked: [B, 3, H, W] masked versions for MAE
            query_images: [B, 3, H, W] labeled images for evaluation
            query_tokens: [B, T] ground truth tokens for query
            writer_ids: [B] writer labels
        
        Returns:
            Dictionary of losses
        """
        # Clone model for inner loop
        adapted_model = self._clone_model()
        
        # ===== INNER LOOP: Adapt on support set via auxiliary tasks =====
        inner_losses = []
        
        for step in range(self.num_inner_steps):
            # Forward pass on support set
            support_outputs = adapted_model(
                support_masked,
                return_all=True
            )
            
            # Compute auxiliary losses
            aux_losses = adapted_model.compute_auxiliary_losses(
                support_outputs,
                support_images,
                writer_ids
            )
            
            # Total auxiliary loss
            total_aux_loss = sum(aux_losses.values())
            inner_losses.append(total_aux_loss.item())
            
            # Gradient step on auxiliary loss
            # Only update adaptable parameters
            grads = torch.autograd.grad(
                total_aux_loss,
                self.adaptable_params,
                create_graph=True,  # Important for meta-gradient
                allow_unused=True
            )
            
            # Manual SGD update
            with torch.no_grad():
                for param, grad in zip(self.adaptable_params, grads):
                    if grad is not None:
                        param.data = param.data - self.inner_lr * grad
        
        # ===== OUTER LOOP: Evaluate on query set =====
        # Forward pass with adapted parameters
        query_outputs = adapted_model(
            query_images,
            query_tokens[:, :-1],  # Teacher forcing
            writer_ids,
            return_all=False
        )
        
        # Primary HTR loss
        htr_logits = query_outputs['htr_logits']
        target_tokens = query_tokens[:, 1:]  # Shift for prediction
        
        # Compute cross-entropy loss
        vocab_size = htr_logits.shape[-1]
        htr_loss = nn.CrossEntropyLoss()(
            htr_logits.reshape(-1, vocab_size),
            target_tokens.reshape(-1)
        )
        
        # Meta-update: optimize for good post-adaptation performance
        self.meta_optimizer.zero_grad()
        htr_loss.backward()
        
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        
        self.meta_optimizer.step()
        
        return {
            'inner_loss': sum(inner_losses) / len(inner_losses),
            'outer_loss': htr_loss.item(),
            'total_loss': htr_loss.item()
        }
    
    def _clone_model(self):
        """
        Create a functional clone of the model for inner loop
        Uses the same parameter tensors (for meta-gradient computation)
        """
        return self.model
    
    def train_epoch(
        self,
        train_loader: DataLoader,
        epoch: int
    ) -> Dict[str, float]:
        """
        Train for one epoch with episodic meta-learning
        
        Args:
            train_loader: DataLoader that yields writer-specific episodes
            epoch: current epoch number
        
        Returns:
            Average losses for the epoch
        """
        self.model.train()
        
        total_losses = {
            'inner_loss': 0.0,
            'outer_loss': 0.0,
            'total_loss': 0.0
        }
        num_batches = 0
        
        pbar = tqdm(train_loader, desc=f'Epoch {epoch}')
        for batch in pbar:
            # Each batch is an episode (one writer)
            support_images = batch['support_images'].to(self.device)
            support_masked = batch['support_masked'].to(self.device)
            query_images = batch['query_images'].to(self.device)
            query_tokens = batch['query_tokens'].to(self.device)
            writer_ids = batch['writer_ids'].to(self.device)
            
            # Meta-training step
            losses = self.meta_train_step(
                support_images,
                support_masked,
                query_images,
                query_tokens,
                writer_ids
            )
            
            # Accumulate
            for key, val in losses.items():
                total_losses[key] += val
            num_batches += 1
            
            # Update progress bar
            pbar.set_postfix({
                'outer_loss': f"{losses['outer_loss']:.4f}",
                'inner_loss': f"{losses['inner_loss']:.4f}"
            })
        
        # Average losses
        avg_losses = {k: v / num_batches for k, v in total_losses.items()}
        
        return avg_losses
    
    def validate(
        self,
        val_loader: DataLoader
    ) -> Dict[str, float]:
        """
        Validate the meta-learned model
        
        Tests: How well does the model adapt to new writers?
        """
        self.model.eval()
        
        total_losses = {
            'adaptation_loss': 0.0,
            'htr_loss': 0.0
        }
        num_batches = 0
        
        with torch.no_grad():
            for batch in tqdm(val_loader, desc='Validation'):
                support_images = batch['support_images'].to(self.device)
                support_masked = batch['support_masked'].to(self.device)
                query_images = batch['query_images'].to(self.device)
                query_tokens = batch['query_tokens'].to(self.device)
                
                # Simulate adaptation
                adapted_model = self.test_time_adapt(
                    support_images,
                    support_masked
                )
                
                # Evaluate on query
                query_outputs = adapted_model(
                    query_images,
                    query_tokens[:, :-1]
                )
                
                htr_logits = query_outputs['htr_logits']
                target_tokens = query_tokens[:, 1:]
                
                vocab_size = htr_logits.shape[-1]
                htr_loss = nn.CrossEntropyLoss()(
                    htr_logits.reshape(-1, vocab_size),
                    target_tokens.reshape(-1)
                )
                
                total_losses['htr_loss'] += htr_loss.item()
                num_batches += 1
        
        avg_losses = {k: v / num_batches for k, v in total_losses.items()}
        
        return avg_losses
    
    def test_time_adapt(
        self,
        support_images: torch.Tensor,
        support_masked: torch.Tensor,
        num_steps: int = None
    ) -> nn.Module:
        """
        Adapt model to a new writer at test time
        
        Args:
            support_images: [K, 3, H, W] few unlabeled examples from new writer
            support_masked: [K, 3, H, W] masked versions
            num_steps: number of adaptation steps (default: use training value)
        
        Returns:
            Adapted model
        """
        if num_steps is None:
            num_steps = self.num_inner_steps
        
        # Create a copy of the model to adapt
        adapted_model = copy.deepcopy(self.model)
        adapted_model.train()  # Enable dropout/batchnorm updates
        
        # Create optimizer for adaptation
        adapt_params = []
        for name, param in adapted_model.named_parameters():
            if 'encoder' in name or 'style_encoder' in name:
                param.requires_grad = True
                adapt_params.append(param)
            else:
                param.requires_grad = False
        
        adapt_optimizer = optim.Adam(adapt_params, lr=self.inner_lr)
        
        # Adaptation loop
        for step in range(num_steps):
            adapt_optimizer.zero_grad()
            
            # Forward pass
            outputs = adapted_model(
                support_masked,
                return_all=True
            )
            
            # Compute auxiliary losses
            aux_losses = adapted_model.compute_auxiliary_losses(
                outputs,
                support_images
            )
            
            # Backward and update
            total_loss = sum(aux_losses.values())
            total_loss.backward()
            adapt_optimizer.step()
        
        adapted_model.eval()
        return adapted_model
    
    def save_checkpoint(self, path: str, epoch: int, metrics: Dict):
        """Save model checkpoint"""
        torch.save({
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.meta_optimizer.state_dict(),
            'metrics': metrics,
            'config': {
                'inner_lr': self.inner_lr,
                'outer_lr': self.outer_lr,
                'num_inner_steps': self.num_inner_steps
            }
        }, path)
        print(f"Checkpoint saved to {path}")
    
    def load_checkpoint(self, path: str):
        """Load model checkpoint"""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.meta_optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        print(f"Checkpoint loaded from {path}")
        return checkpoint['epoch'], checkpoint['metrics']


class EpisodeDataset(torch.utils.data.Dataset):
    """
    Dataset that yields writer-specific episodes for meta-learning
    
    Each episode contains:
    - Support set: K unlabeled images from one writer (for adaptation)
    - Query set: N labeled images from same writer (for evaluation)
    """
    def __init__(
        self,
        data_root: str,
        num_support: int = 5,
        num_query: int = 5,
        mask_ratio: float = 0.75,
        img_size: Tuple[int, int] = (512, 512)
    ):
        """
        Args:
            data_root: path to dataset
            num_support: number of support examples per episode
            num_query: number of query examples per episode
            mask_ratio: ratio of image to mask for MAE
            img_size: target image size (H, W)
        """
        self.data_root = data_root
        self.num_support = num_support
        self.num_query = num_query
        self.mask_ratio = mask_ratio
        self.img_size = img_size
        
        # Load dataset metadata
        # This should be customized for your specific dataset
        self.writers = self._load_writers()
        
    def _load_writers(self) -> List[Dict]:
        """
        Load writer-specific data
        
        Returns:
            List of writer dictionaries with image paths and transcriptions
        """
        # TODO: Implement dataset loading
        # For now, return placeholder
        return []
    
    def __len__(self):
        return len(self.writers)
    
    def __getitem__(self, idx):
        """
        Sample one episode (one writer)
        
        Returns:
            Dictionary with support and query sets
        """
        writer_data = self.writers[idx]
        
        # Sample support and query sets
        # Ensure no overlap
        total_samples = self.num_support + self.num_query
        sampled_indices = torch.randperm(len(writer_data['images']))[:total_samples]
        
        support_idx = sampled_indices[:self.num_support]
        query_idx = sampled_indices[self.num_support:]
        
        # Load support images
        support_images = self._load_images(writer_data['images'][support_idx])
        support_masked = self._mask_images(support_images)
        
        # Load query images and labels
        query_images = self._load_images(writer_data['images'][query_idx])
        query_tokens = self._load_tokens(writer_data['transcriptions'][query_idx])
        
        return {
            'support_images': support_images,
            'support_masked': support_masked,
            'query_images': query_images,
            'query_tokens': query_tokens,
            'writer_ids': torch.tensor([idx] * self.num_query, dtype=torch.long)
        }
    
    def _load_images(self, image_paths):
        """Load and preprocess images"""
        # TODO: Implement image loading
        # Return placeholder
        return torch.randn(len(image_paths), 3, *self.img_size)
    
    def _mask_images(self, images):
        """Apply random masking for MAE"""
        B, C, H, W = images.shape
        
        # Create random mask
        mask = torch.rand(B, 1, H, W) > self.mask_ratio
        
        # Apply mask
        masked_images = images * mask.float()
        
        return masked_images
    
    def _load_tokens(self, transcriptions):
        """Convert transcriptions to token sequences"""
        # TODO: Implement tokenization
        # Return placeholder
        return torch.randint(3, 100, (len(transcriptions), 256))
