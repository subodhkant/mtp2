"""
Writer-Adaptive Page-Level HTR Model

Combines:
- Page-level processing (like Meta-DAN, DocTTT, InkFM)
- Test-time writer adaptation (extending DocTTT)
- Writer-specific auxiliary tasks (novel contribution)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple, Optional, List
import math


class PositionalEncoding2D(nn.Module):
    """2D positional encoding for page features"""
    def __init__(self, channels):
        super().__init__()
        self.channels = channels
        
    def forward(self, x):
        """
        Args:
            x: [B, C, H, W]
        Returns:
            [B, C, H, W] with added positional encoding
        """
        B, C, H, W = x.shape
        
        # Create position indices
        y_pos = torch.arange(H, device=x.device).float().unsqueeze(1).repeat(1, W)
        x_pos = torch.arange(W, device=x.device).float().unsqueeze(0).repeat(H, 1)
        
        # Normalize positions
        y_pos = y_pos / H
        x_pos = x_pos / W
        
        # Create sinusoidal encodings
        div_term = torch.exp(torch.arange(0, C//2, 2, device=x.device).float() * 
                            (-math.log(10000.0) / (C//2)))
        
        pos_enc = torch.zeros(B, C, H, W, device=x.device)
        
        # Encode Y position in first half of channels
        pos_enc[:, 0:C//2:2, :, :] = torch.sin(y_pos.unsqueeze(0).unsqueeze(0) * div_term.view(1, -1, 1, 1))
        pos_enc[:, 1:C//2:2, :, :] = torch.cos(y_pos.unsqueeze(0).unsqueeze(0) * div_term.view(1, -1, 1, 1))
        
        # Encode X position in second half of channels
        pos_enc[:, C//2::2, :, :] = torch.sin(x_pos.unsqueeze(0).unsqueeze(0) * div_term.view(1, -1, 1, 1))
        pos_enc[:, C//2+1::2, :, :] = torch.cos(x_pos.unsqueeze(0).unsqueeze(0) * div_term.view(1, -1, 1, 1))
        
        return x + pos_enc


class FCNEncoder(nn.Module):
    """
    Fully Convolutional Network encoder for page-level feature extraction
    Based on DAN/DocTTT architecture
    """
    def __init__(self, in_channels=3, base_channels=64, out_channels=256):
        super().__init__()
        
        # Initial convolution blocks
        self.conv_blocks = nn.ModuleList()
        
        # Block 1: 3 -> 64
        self.conv_blocks.append(self._make_conv_block(in_channels, base_channels, stride=2))
        
        # Block 2: 64 -> 128
        self.conv_blocks.append(self._make_conv_block(base_channels, base_channels*2, stride=2))
        
        # Block 3: 128 -> 256
        self.conv_blocks.append(self._make_conv_block(base_channels*2, out_channels, stride=2))
        
        # Depthwise separable convolutions (12 layers)
        self.depthwise_blocks = nn.ModuleList([
            self._make_depthwise_block(out_channels) for _ in range(12)
        ])
        
        # Final projection
        self.proj = nn.Conv2d(out_channels, out_channels, 1)
        
        # Positional encoding
        self.pos_encoding = PositionalEncoding2D(out_channels)
        
    def _make_conv_block(self, in_ch, out_ch, stride=1):
        return nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1),
            nn.InstanceNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Dropout2d(0.1)
        )
    
    def _make_depthwise_block(self, channels):
        return nn.Sequential(
            # Depthwise
            nn.Conv2d(channels, channels, 3, padding=1, groups=channels),
            nn.InstanceNorm2d(channels),
            nn.ReLU(inplace=True),
            # Pointwise
            nn.Conv2d(channels, channels, 1),
            nn.InstanceNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Dropout2d(0.1)
        )
    
    def forward(self, x):
        """
        Args:
            x: [B, 3, H, W] page image
        Returns:
            features: [B, C, H', W'] where H'=H/8, W'=W/8
        """
        # Standard conv blocks
        for block in self.conv_blocks:
            x = block(x)
        
        # Depthwise separable blocks with skip connections
        for block in self.depthwise_blocks:
            x = x + block(x)
        
        x = self.proj(x)
        x = self.pos_encoding(x)
        
        return x


class TransformerDecoder(nn.Module):
    """
    Transformer decoder for autoregressive token prediction
    """
    def __init__(self, vocab_size, d_model=256, nhead=8, num_layers=8, 
                 dim_feedforward=1024, dropout=0.1):
        super().__init__()
        
        self.d_model = d_model
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoding = nn.Embedding(2048, d_model)  # Max sequence length
        
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True
        )
        self.transformer = nn.TransformerDecoder(decoder_layer, num_layers)
        
        self.output_projection = nn.Linear(d_model, vocab_size)
        
    def forward(self, tgt_tokens, memory, tgt_mask=None):
        """
        Args:
            tgt_tokens: [B, T] target token indices
            memory: [B, HW, C] flattened image features
            tgt_mask: causal mask for autoregressive decoding
        Returns:
            logits: [B, T, vocab_size]
        """
        B, T = tgt_tokens.shape
        
        # Embed tokens
        tgt_emb = self.token_embedding(tgt_tokens)
        
        # Add positional encoding
        positions = torch.arange(T, device=tgt_tokens.device).unsqueeze(0).expand(B, -1)
        pos_emb = self.pos_encoding(positions)
        tgt_emb = tgt_emb + pos_emb
        
        # Create causal mask if not provided
        if tgt_mask is None:
            tgt_mask = nn.Transformer.generate_square_subsequent_mask(T, device=tgt_tokens.device)
        
        # Decode
        output = self.transformer(tgt_emb, memory, tgt_mask=tgt_mask)
        
        # Project to vocabulary
        logits = self.output_projection(output)
        
        return logits


class WriterStyleEncoder(nn.Module):
    """
    Encodes writer-specific style from image features
    """
    def __init__(self, in_channels=256, style_dim=128):
        super().__init__()
        
        # Global pooling to get page-level representation
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.gmp = nn.AdaptiveMaxPool2d(1)
        
        # Style embedding network
        self.style_net = nn.Sequential(
            nn.Linear(in_channels * 2, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, style_dim)
        )
        
    def forward(self, features):
        """
        Args:
            features: [B, C, H, W]
        Returns:
            style_embedding: [B, style_dim]
        """
        B, C, H, W = features.shape
        
        # Global statistics
        gap = self.gap(features).view(B, C)
        gmp = self.gmp(features).view(B, C)
        
        # Concatenate and embed
        global_feat = torch.cat([gap, gmp], dim=1)
        style_emb = self.style_net(global_feat)
        
        return style_emb


class MAEDecoder(nn.Module):
    """
    Masked Autoencoder decoder for image reconstruction
    Auxiliary task for test-time adaptation
    """
    def __init__(self, in_channels=256, out_channels=3):
        super().__init__()
        
        # Upsample and reconstruct
        self.decoder = nn.Sequential(
            # 256 -> 128, 2x upsample
            nn.ConvTranspose2d(in_channels, 128, 4, stride=2, padding=1),
            nn.InstanceNorm2d(128),
            nn.ReLU(),
            
            # 128 -> 64, 2x upsample
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1),
            nn.InstanceNorm2d(64),
            nn.ReLU(),
            
            # 64 -> 32, 2x upsample
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1),
            nn.InstanceNorm2d(32),
            nn.ReLU(),
            
            # 32 -> output channels
            nn.Conv2d(32, out_channels, 3, padding=1),
            nn.Tanh()
        )
        
    def forward(self, features):
        """
        Args:
            features: [B, C, H', W']
        Returns:
            reconstruction: [B, 3, H, W]
        """
        return self.decoder(features)


class WriterAdaptivePageHTR(nn.Module):
    """
    Main model: Page-level HTR with writer-specific test-time adaptation
    
    Key innovations:
    1. Page-level processing (not line/word level)
    2. Multiple writer-specific auxiliary tasks
    3. Meta-learning for optimal initialization
    4. Test-time adaptation to new writers
    """
    def __init__(self, vocab_size, config=None):
        super().__init__()
        
        if config is None:
            config = {
                'encoder_channels': 256,
                'decoder_dim': 256,
                'decoder_heads': 8,
                'decoder_layers': 8,
                'style_dim': 128,
                'num_writer_classes': 1000,  # For writer identification task
            }
        
        self.config = config
        
        # Shared encoder (adapted during test-time)
        self.encoder = FCNEncoder(
            in_channels=3,
            out_channels=config['encoder_channels']
        )
        
        # Primary task: HTR decoder (frozen during adaptation)
        self.decoder = TransformerDecoder(
            vocab_size=vocab_size,
            d_model=config['decoder_dim'],
            nhead=config['decoder_heads'],
            num_layers=config['decoder_layers']
        )
        
        # Writer-specific auxiliary tasks
        self.style_encoder = WriterStyleEncoder(
            in_channels=config['encoder_channels'],
            style_dim=config['style_dim']
        )
        
        # Auxiliary Task 1: MAE reconstruction
        self.mae_decoder = MAEDecoder(
            in_channels=config['encoder_channels'],
            out_channels=3
        )
        
        # Auxiliary Task 2: Writer identification
        self.writer_classifier = nn.Sequential(
            nn.Linear(config['style_dim'], 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, config['num_writer_classes'])
        )
        
        # Auxiliary Task 3: Style consistency predictor
        self.style_consistency = nn.Sequential(
            nn.Linear(config['style_dim'] * 2, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 1),
            nn.Sigmoid()
        )
        
    def forward(self, images, target_tokens=None, writer_ids=None, 
                return_all=False):
        """
        Forward pass for training or inference
        
        Args:
            images: [B, 3, H, W]
            target_tokens: [B, T] for teacher forcing
            writer_ids: [B] writer identity labels
            return_all: whether to return auxiliary outputs
        
        Returns:
            Dictionary with primary and auxiliary outputs
        """
        B = images.shape[0]
        
        # Encode page image
        features = self.encoder(images)  # [B, C, H', W']
        B, C, H, W = features.shape
        
        # Flatten for transformer
        memory = features.flatten(2).transpose(1, 2)  # [B, HW, C]
        
        outputs = {}
        
        # Primary task: HTR
        if target_tokens is not None:
            logits = self.decoder(target_tokens, memory)
            outputs['htr_logits'] = logits
        
        # Auxiliary tasks (for test-time adaptation)
        if return_all or self.training:
            # Task 1: Style embedding
            style_emb = self.style_encoder(features)
            outputs['style_embedding'] = style_emb
            
            # Task 2: MAE reconstruction
            reconstruction = self.mae_decoder(features)
            outputs['mae_reconstruction'] = reconstruction
            
            # Task 3: Writer identification
            if writer_ids is not None:
                writer_logits = self.writer_classifier(style_emb)
                outputs['writer_logits'] = writer_logits
        
        return outputs
    
    def generate(self, images, max_length=512, sos_token=1, eos_token=2):
        """
        Autoregressive generation for inference
        
        Args:
            images: [B, 3, H, W]
            max_length: maximum sequence length
            sos_token: start of sequence token
            eos_token: end of sequence token
        
        Returns:
            generated_tokens: [B, T]
        """
        B = images.shape[0]
        device = images.device
        
        # Encode
        features = self.encoder(images)
        memory = features.flatten(2).transpose(1, 2)
        
        # Initialize with SOS token
        generated = torch.full((B, 1), sos_token, dtype=torch.long, device=device)
        
        # Autoregressive generation
        for _ in range(max_length - 1):
            # Get logits for next token
            logits = self.decoder(generated, memory)
            next_token_logits = logits[:, -1, :]
            
            # Sample next token (greedy)
            next_token = next_token_logits.argmax(dim=-1, keepdim=True)
            
            # Append
            generated = torch.cat([generated, next_token], dim=1)
            
            # Check if all sequences have EOS
            if (next_token == eos_token).all():
                break
        
        return generated
    
    def compute_auxiliary_losses(self, outputs, images, writer_ids=None,
                                 same_writer_pairs=None):
        """
        Compute all auxiliary losses for test-time adaptation
        
        Args:
            outputs: model outputs dictionary
            images: [B, 3, H, W] original images
            writer_ids: [B] writer labels
            same_writer_pairs: [B, 2] pairs of same writer samples
        
        Returns:
            Dictionary of auxiliary losses
        """
        losses = {}
        
        # Loss 1: MAE reconstruction (SSIM)
        if 'mae_reconstruction' in outputs:
            recon_loss = self.ssim_loss(outputs['mae_reconstruction'], images)
            losses['mae_loss'] = recon_loss
        
        # Loss 2: Writer identification
        if 'writer_logits' in outputs and writer_ids is not None:
            writer_loss = F.cross_entropy(outputs['writer_logits'], writer_ids)
            losses['writer_id_loss'] = writer_loss
        
        # Loss 3: Style consistency (contrastive)
        if 'style_embedding' in outputs and same_writer_pairs is not None:
            style_emb = outputs['style_embedding']
            # Compute similarity for same vs different writers
            consistency_loss = self.style_consistency_loss(
                style_emb, same_writer_pairs
            )
            losses['style_consistency_loss'] = consistency_loss
        
        return losses
    
    @staticmethod
    def ssim_loss(pred, target, window_size=11):
        """
        Structural Similarity Index Measure loss
        Better for handwriting than MSE
        """
        C1 = 0.01 ** 2
        C2 = 0.03 ** 2
        
        # Compute means
        mu_x = F.avg_pool2d(pred, window_size, stride=1, padding=window_size//2)
        mu_y = F.avg_pool2d(target, window_size, stride=1, padding=window_size//2)
        
        # Compute variances and covariance
        sigma_x = F.avg_pool2d(pred ** 2, window_size, stride=1, padding=window_size//2) - mu_x ** 2
        sigma_y = F.avg_pool2d(target ** 2, window_size, stride=1, padding=window_size//2) - mu_y ** 2
        sigma_xy = F.avg_pool2d(pred * target, window_size, stride=1, padding=window_size//2) - mu_x * mu_y
        
        # Compute SSIM
        ssim = ((2 * mu_x * mu_y + C1) * (2 * sigma_xy + C2)) / \
               ((mu_x ** 2 + mu_y ** 2 + C1) * (sigma_x + sigma_y + C2))
        
        # Return 1 - SSIM as loss
        return 1 - ssim.mean()
    
    def style_consistency_loss(self, style_embeddings, same_writer_pairs):
        """
        Contrastive loss for writer style consistency
        
        Args:
            style_embeddings: [B, style_dim]
            same_writer_pairs: [N, 2] indices of same-writer pairs
        
        Returns:
            Scalar loss
        """
        if same_writer_pairs is None or len(same_writer_pairs) == 0:
            return torch.tensor(0.0, device=style_embeddings.device)
        
        # Get embeddings for pairs
        emb1 = style_embeddings[same_writer_pairs[:, 0]]
        emb2 = style_embeddings[same_writer_pairs[:, 1]]
        
        # Compute similarity
        similarity = F.cosine_similarity(emb1, emb2, dim=1)
        
        # We want high similarity for same writer pairs
        loss = 1 - similarity.mean()
        
        return loss
