"""
Inference script with test-time writer adaptation

Usage:
    # Adapt to new writer with few samples, then transcribe
    python inference.py --model checkpoints/best_model.pt \
                       --adapt_images writer_samples/*.jpg \
                       --test_images test_pages/*.jpg \
                       --output results/
"""

import torch
import argparse
from pathlib import Path
import json
from PIL import Image
import torchvision.transforms as transforms
from tqdm import tqdm
import time

from model import WriterAdaptivePageHTR
from meta_trainer import MetaLearningTrainer


def parse_args():
    parser = argparse.ArgumentParser(description='Test-time writer adaptation for HTR')
    
    parser.add_argument('--model', type=str, required=True,
                       help='Path to trained model checkpoint')
    parser.add_argument('--adapt_images', type=str, nargs='+', required=True,
                       help='Images from new writer for adaptation (unlabeled)')
    parser.add_argument('--test_images', type=str, nargs='+', required=True,
                       help='Test images to transcribe')
    parser.add_argument('--output', type=str, default='results',
                       help='Output directory for results')
    parser.add_argument('--num_adapt_steps', type=int, default=5,
                       help='Number of adaptation steps')
    parser.add_argument('--device', type=str, default='cuda',
                       help='Device to use')
    parser.add_argument('--vocab_file', type=str, default='vocab.json',
                       help='Vocabulary file for decoding')
    parser.add_argument('--mask_ratio', type=float, default=0.75,
                       help='Masking ratio for MAE adaptation')
    parser.add_argument('--save_visualizations', action='store_true',
                       help='Save adaptation visualizations')
    
    return parser.parse_args()


class Vocabulary:
    """Token vocabulary for encoding/decoding"""
    def __init__(self, vocab_file):
        with open(vocab_file, 'r') as f:
            self.vocab = json.load(f)
        
        self.token_to_id = self.vocab['token_to_id']
        self.id_to_token = {int(v): k for k, v in self.token_to_id.items()}
        self.sos_token = self.token_to_id['<SOS>']
        self.eos_token = self.token_to_id['<EOS>']
        self.pad_token = self.token_to_id['<PAD>']
    
    def decode(self, token_ids):
        """Convert token IDs to text"""
        tokens = []
        for tid in token_ids:
            if tid == self.eos_token:
                break
            if tid not in [self.sos_token, self.pad_token]:
                tokens.append(self.id_to_token.get(tid, '<UNK>'))
        
        # Join tokens and clean up
        text = ''.join(tokens)
        return text


def load_image(image_path, img_size=(512, 512)):
    """Load and preprocess image"""
    img = Image.open(image_path).convert('RGB')
    
    transform = transforms.Compose([
        transforms.Resize(img_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                           std=[0.229, 0.224, 0.225])
    ])
    
    return transform(img)


def mask_image(image, mask_ratio=0.75):
    """Apply random masking to image for MAE"""
    C, H, W = image.shape
    
    # Create random mask
    mask = torch.rand(1, H, W) > mask_ratio
    
    # Apply mask
    masked = image * mask.float()
    
    return masked


def visualize_adaptation(original, masked, reconstructed, output_path):
    """Save visualization of adaptation process"""
    import matplotlib.pyplot as plt
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # Denormalize for visualization
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    
    def denorm(img):
        return torch.clamp(img * std + mean, 0, 1)
    
    axes[0].imshow(denorm(original).permute(1, 2, 0).cpu())
    axes[0].set_title('Original')
    axes[0].axis('off')
    
    axes[1].imshow(denorm(masked).permute(1, 2, 0).cpu())
    axes[1].set_title(f'Masked ({int((1-mask_ratio)*100)}% visible)')
    axes[1].axis('off')
    
    axes[2].imshow(denorm(reconstructed).permute(1, 2, 0).cpu())
    axes[2].set_title('Reconstructed')
    axes[2].axis('off')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()


def adapt_to_writer(
    model,
    adapt_images,
    mask_ratio,
    num_steps,
    inner_lr,
    device,
    save_vis=False,
    output_dir=None
):
    """
    Adapt model to new writer using few unlabeled samples
    
    Args:
        model: WriterAdaptivePageHTR model
        adapt_images: List of image paths for adaptation
        mask_ratio: Ratio for masking
        num_steps: Number of adaptation steps
        inner_lr: Learning rate for adaptation
        device: torch device
        save_vis: Whether to save visualizations
        output_dir: Output directory for visualizations
    
    Returns:
        Adapted model
    """
    print(f"\nAdapting to new writer with {len(adapt_images)} samples...")
    
    # Load and preprocess adaptation images
    images = []
    masked_images = []
    
    for img_path in adapt_images:
        img = load_image(img_path).to(device)
        masked = mask_image(img, mask_ratio).to(device)
        images.append(img)
        masked_images.append(masked)
    
    images = torch.stack(images)
    masked_images = torch.stack(masked_images)
    
    # Create adapted model
    import copy
    adapted_model = copy.deepcopy(model)
    adapted_model.train()
    
    # Set up optimizer (only encoder parameters)
    adapt_params = []
    for name, param in adapted_model.named_parameters():
        if 'encoder' in name or 'style_encoder' in name:
            param.requires_grad = True
            adapt_params.append(param)
        else:
            param.requires_grad = False
    
    optimizer = torch.optim.Adam(adapt_params, lr=inner_lr)
    
    # Adaptation loop
    print(f"Running {num_steps} adaptation steps...")
    
    adaptation_losses = []
    
    for step in tqdm(range(num_steps), desc='Adapting'):
        optimizer.zero_grad()
        
        # Forward pass
        outputs = adapted_model(masked_images, return_all=True)
        
        # Compute auxiliary losses
        aux_losses = adapted_model.compute_auxiliary_losses(
            outputs,
            images
        )
        
        # Total loss
        total_loss = sum(aux_losses.values())
        adaptation_losses.append(total_loss.item())
        
        # Backward and update
        total_loss.backward()
        optimizer.step()
        
        # Save visualization for first image
        if save_vis and step == num_steps - 1 and output_dir is not None:
            with torch.no_grad():
                final_outputs = adapted_model(masked_images[:1], return_all=True)
                reconstructed = final_outputs['mae_reconstruction'][0]
                
                vis_path = Path(output_dir) / 'adaptation_visualization.png'
                visualize_adaptation(
                    images[0],
                    masked_images[0],
                    reconstructed,
                    vis_path
                )
                print(f"\nVisualization saved to: {vis_path}")
    
    print(f"Adaptation complete! Final loss: {adaptation_losses[-1]:.4f}")
    
    adapted_model.eval()
    return adapted_model


def transcribe_images(
    model,
    image_paths,
    vocab,
    device,
    batch_size=4
):
    """
    Transcribe images using adapted model
    
    Args:
        model: Adapted WriterAdaptivePageHTR model
        image_paths: List of image paths to transcribe
        vocab: Vocabulary object
        device: torch device
        batch_size: Batch size for inference
    
    Returns:
        List of transcriptions
    """
    model.eval()
    transcriptions = []
    
    print(f"\nTranscribing {len(image_paths)} images...")
    
    # Process in batches
    for i in tqdm(range(0, len(image_paths), batch_size), desc='Transcribing'):
        batch_paths = image_paths[i:i+batch_size]
        
        # Load images
        images = torch.stack([
            load_image(path) for path in batch_paths
        ]).to(device)
        
        # Generate transcriptions
        with torch.no_grad():
            generated = model.generate(
                images,
                max_length=512,
                sos_token=vocab.sos_token,
                eos_token=vocab.eos_token
            )
        
        # Decode tokens to text
        for tokens in generated:
            text = vocab.decode(tokens.cpu().tolist())
            transcriptions.append(text)
    
    return transcriptions


def main():
    args = parse_args()
    
    # Create output directory
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Set device
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load vocabulary
    print(f"Loading vocabulary from {args.vocab_file}...")
    vocab = Vocabulary(args.vocab_file)
    print(f"Vocabulary size: {len(vocab.token_to_id)}")
    
    # Load model
    print(f"Loading model from {args.model}...")
    checkpoint = torch.load(args.model, map_location=device)
    
    # Create model
    model = WriterAdaptivePageHTR(
        vocab_size=len(vocab.token_to_id),
        config=checkpoint.get('config', {})
    )
    
    # Load weights
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    
    print(f"Model loaded successfully!")
    print(f"Training epoch: {checkpoint.get('epoch', 'unknown')}")
    
    # === STEP 1: Adapt to new writer ===
    start_time = time.time()
    
    adapted_model = adapt_to_writer(
        model=model,
        adapt_images=args.adapt_images,
        mask_ratio=args.mask_ratio,
        num_steps=args.num_adapt_steps,
        inner_lr=1e-3,
        device=device,
        save_vis=args.save_visualizations,
        output_dir=output_dir
    )
    
    adaptation_time = time.time() - start_time
    print(f"\nAdaptation time: {adaptation_time:.2f} seconds")
    
    # === STEP 2: Transcribe test images ===
    start_time = time.time()
    
    transcriptions = transcribe_images(
        model=adapted_model,
        image_paths=args.test_images,
        vocab=vocab,
        device=device
    )
    
    transcription_time = time.time() - start_time
    print(f"\nTranscription time: {transcription_time:.2f} seconds")
    print(f"Time per image: {transcription_time/len(args.test_images):.2f} seconds")
    
    # === STEP 3: Save results ===
    results = []
    for img_path, transcription in zip(args.test_images, transcriptions):
        result = {
            'image_path': str(img_path),
            'transcription': transcription
        }
        results.append(result)
        
        # Print to console
        print(f"\n{Path(img_path).name}:")
        print(f"  {transcription}")
    
    # Save to JSON
    results_path = output_dir / 'transcriptions.json'
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n{'='*60}")
    print(f"Results saved to: {results_path}")
    print(f"{'='*60}")
    
    # Save summary
    summary = {
        'num_adaptation_images': len(args.adapt_images),
        'num_test_images': len(args.test_images),
        'adaptation_steps': args.num_adapt_steps,
        'adaptation_time_seconds': adaptation_time,
        'transcription_time_seconds': transcription_time,
        'time_per_image_seconds': transcription_time / len(args.test_images)
    }
    
    summary_path = output_dir / 'summary.json'
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)


if __name__ == '__main__':
    main()
