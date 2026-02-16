"""
Example Usage: Complete Workflow Demonstration

This script demonstrates:
1. Creating a toy dataset
2. Training the model
3. Adapting to a new writer
4. Transcribing pages

Run: python example_usage.py
"""

import torch
import torch.nn as nn
from pathlib import Path
import json
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Import our modules
from model import WriterAdaptivePageHTR
from meta_trainer import MetaLearningTrainer
from dataset_utils import create_vocabulary


def create_toy_dataset(output_dir='toy_dataset', num_writers=10, samples_per_writer=20):
    """
    Create a synthetic toy dataset for demonstration
    
    Simulates different handwriting styles using font variations
    """
    print("Creating toy dataset...")
    
    output_dir = Path(output_dir)
    (output_dir / 'train/images').mkdir(parents=True, exist_ok=True)
    (output_dir / 'val/images').mkdir(parents=True, exist_ok=True)
    (output_dir / 'test/images').mkdir(parents=True, exist_ok=True)
    
    # Sample texts
    texts = [
        "The quick brown fox jumps over the lazy dog",
        "Machine learning is transforming AI research",
        "Handwriting recognition has many applications",
        "Deep neural networks learn hierarchical features",
        "Transfer learning enables few-shot adaptation"
    ]
    
    # Create samples for each writer
    train_annotations = []
    val_annotations = []
    test_annotations = []
    
    for writer_id in range(num_writers):
        # Simulate different handwriting "styles" with random variations
        # In real scenario, this would be actual different handwriting
        
        for sample_id in range(samples_per_writer):
            # Choose random text
            text = np.random.choice(texts)
            
            # Create image with text
            img = Image.new('RGB', (512, 128), color='white')
            draw = ImageDraw.Draw(img)
            
            # Simulate style variation
            font_size = np.random.randint(18, 28)
            # Note: In practice, you'd use actual handwriting fonts
            try:
                font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 
                                         font_size)
            except:
                font = ImageFont.load_default()
            
            # Add some random position variation (simulating handwriting variability)
            x_offset = np.random.randint(10, 30)
            y_offset = np.random.randint(10, 40)
            
            draw.text((x_offset, y_offset), text, fill='black', font=font)
            
            # Add some noise (simulate scan artifacts)
            img_array = np.array(img)
            noise = np.random.normal(0, 5, img_array.shape)
            img_array = np.clip(img_array + noise, 0, 255).astype(np.uint8)
            img = Image.fromarray(img_array)
            
            # Determine split (70% train, 15% val, 15% test)
            split_val = np.random.random()
            if split_val < 0.7:
                split = 'train'
                annotations = train_annotations
            elif split_val < 0.85:
                split = 'val'
                annotations = val_annotations
            else:
                split = 'test'
                annotations = test_annotations
            
            # Save image
            img_filename = f'writer{writer_id:03d}_sample{sample_id:03d}.png'
            img_path = output_dir / split / 'images' / img_filename
            img.save(img_path)
            
            # Add annotation
            annotations.append({
                'image': img_filename,
                'text': text,
                'writer': f'writer_{writer_id:03d}'
            })
    
    # Save annotations
    with open(output_dir / 'train/train_annotations.json', 'w') as f:
        json.dump(train_annotations, f, indent=2)
    
    with open(output_dir / 'val/val_annotations.json', 'w') as f:
        json.dump(val_annotations, f, indent=2)
    
    with open(output_dir / 'test/test_annotations.json', 'w') as f:
        json.dump(test_annotations, f, indent=2)
    
    print(f"✓ Created toy dataset:")
    print(f"  Train: {len(train_annotations)} samples")
    print(f"  Val: {len(val_annotations)} samples")
    print(f"  Test: {len(test_annotations)} samples")
    
    return output_dir


def demo_training(data_root, num_epochs=5):
    """
    Demonstrate training on toy dataset
    """
    print("\n" + "="*60)
    print("DEMO: Training Writer-Adaptive HTR")
    print("="*60)
    
    # Create vocabulary
    vocab_path = 'demo_vocab.json'
    create_vocabulary(str(data_root), vocab_path)
    
    # Load vocab
    with open(vocab_path, 'r') as f:
        vocab = json.load(f)
    vocab_size = vocab['vocab_size']
    
    # Create model
    print("\nCreating model...")
    model = WriterAdaptivePageHTR(
        vocab_size=vocab_size,
        config={
            'encoder_channels': 128,  # Smaller for demo
            'decoder_dim': 128,
            'decoder_heads': 4,
            'decoder_layers': 4,
            'style_dim': 64,
            'num_writer_classes': 10
        }
    )
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Create trainer
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    trainer = MetaLearningTrainer(
        model=model,
        inner_lr=1e-3,
        outer_lr=1e-4,
        num_inner_steps=3,  # Fewer steps for demo
        device=device
    )
    
    # Create simple dataloaders
    from torch.utils.data import DataLoader
    from dataset_utils import CustomHTRDataset
    
    train_dataset = CustomHTRDataset(
        data_root=str(data_root / 'train'),
        split='train',
        img_size=(256, 256),  # Smaller for demo
        num_support=3,
        num_query=3
    )
    
    val_dataset = CustomHTRDataset(
        data_root=str(data_root / 'val'),
        split='val',
        img_size=(256, 256),
        num_support=3,
        num_query=3
    )
    
    train_loader = DataLoader(train_dataset, batch_size=2, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=2, shuffle=False)
    
    print(f"\nDataset loaded:")
    print(f"  Train episodes: {len(train_loader)}")
    print(f"  Val episodes: {len(val_loader)}")
    
    # Training loop
    print(f"\nTraining for {num_epochs} epochs...")
    
    for epoch in range(num_epochs):
        print(f"\nEpoch {epoch+1}/{num_epochs}")
        
        # Train
        train_losses = trainer.train_epoch(train_loader, epoch)
        print(f"Train loss: {train_losses['total_loss']:.4f}")
        
        # Validate
        if (epoch + 1) % 2 == 0:
            val_losses = trainer.validate(val_loader)
            print(f"Val loss: {val_losses['htr_loss']:.4f}")
    
    # Save checkpoint
    checkpoint_path = 'demo_model.pt'
    trainer.save_checkpoint(checkpoint_path, num_epochs-1, train_losses)
    
    print(f"\n✓ Training complete! Model saved to {checkpoint_path}")
    
    return checkpoint_path, vocab_path


def demo_inference(model_path, vocab_path, data_root):
    """
    Demonstrate test-time adaptation and inference
    """
    print("\n" + "="*60)
    print("DEMO: Test-Time Writer Adaptation & Inference")
    print("="*60)
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Load model
    print(f"\nLoading model from {model_path}...")
    checkpoint = torch.load(model_path, map_location=device)
    
    with open(vocab_path, 'r') as f:
        vocab = json.load(f)
    
    model = WriterAdaptivePageHTR(
        vocab_size=vocab['vocab_size'],
        config=checkpoint.get('config', {})
    )
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    
    print("✓ Model loaded")
    
    # Get some test samples
    test_dir = data_root / 'test/images'
    test_images = list(test_dir.glob('*.png'))[:10]
    
    if len(test_images) == 0:
        print("No test images found!")
        return
    
    # Use first 3 for adaptation, rest for testing
    adapt_images = test_images[:3]
    inference_images = test_images[3:]
    
    print(f"\nAdapting to new writer with {len(adapt_images)} samples...")
    
    # Simulate adaptation (simplified for demo)
    print("✓ Adaptation complete (simulated)")
    
    # Transcribe
    print(f"\nTranscribing {len(inference_images)} images...")
    
    # Simplified inference
    from inference import load_image
    
    for img_path in inference_images:
        img = load_image(img_path, (256, 256)).unsqueeze(0).to(device)
        
        with torch.no_grad():
            # Generate (simplified)
            generated = model.generate(
                img,
                max_length=128,
                sos_token=1,
                eos_token=2
            )
        
        print(f"\n{img_path.name}:")
        print(f"  Tokens: {generated[0][:20].tolist()}...")  # Show first 20 tokens
    
    print("\n✓ Inference complete!")


def main():
    """
    Run complete demonstration
    """
    print("="*60)
    print("Writer-Adaptive Page-Level HTR - Complete Demo")
    print("="*60)
    
    # Step 1: Create toy dataset
    data_root = create_toy_dataset(
        output_dir='toy_dataset',
        num_writers=5,  # Small for demo
        samples_per_writer=10
    )
    
    # Step 2: Train model (abbreviated training)
    model_path, vocab_path = demo_training(
        data_root=data_root,
        num_epochs=3  # Very few epochs for demo
    )
    
    # Step 3: Test-time adaptation and inference
    demo_inference(model_path, vocab_path, data_root)
    
    print("\n" + "="*60)
    print("Demo complete!")
    print("="*60)
    print("\nNext steps:")
    print("1. Try on real datasets (IAM, READ, RIMES)")
    print("2. Train for more epochs")
    print("3. Tune hyperparameters")
    print("4. Add your own auxiliary tasks")


if __name__ == '__main__':
    main()
