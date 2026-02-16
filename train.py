"""
Main training script for Writer-Adaptive Page-Level HTR

Usage:
    python train.py --config configs/default.yaml --data_root /path/to/data
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import argparse
import yaml
import os
from pathlib import Path
import wandb
from datetime import datetime

from model import WriterAdaptivePageHTR
from meta_trainer import MetaLearningTrainer, EpisodeDataset


def parse_args():
    parser = argparse.ArgumentParser(description='Train Writer-Adaptive Page-Level HTR')
    
    parser.add_argument('--config', type=str, default='configs/default.yaml',
                       help='Path to config file')
    parser.add_argument('--data_root', type=str, required=True,
                       help='Path to dataset root')
    parser.add_argument('--output_dir', type=str, default='checkpoints',
                       help='Output directory for checkpoints')
    parser.add_argument('--resume', type=str, default=None,
                       help='Path to checkpoint to resume from')
    parser.add_argument('--wandb', action='store_true',
                       help='Use Weights & Biases for logging')
    parser.add_argument('--device', type=str, default='cuda',
                       help='Device to use (cuda/cpu)')
    
    return parser.parse_args()


def load_config(config_path):
    """Load configuration from YAML file"""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def create_dataloaders(config, data_root):
    """Create training and validation dataloaders"""
    
    # Training dataset (episodic)
    train_dataset = EpisodeDataset(
        data_root=os.path.join(data_root, 'train'),
        num_support=config['data']['num_support'],
        num_query=config['data']['num_query'],
        mask_ratio=config['data']['mask_ratio'],
        img_size=tuple(config['data']['img_size'])
    )
    
    # Validation dataset
    val_dataset = EpisodeDataset(
        data_root=os.path.join(data_root, 'val'),
        num_support=config['data']['num_support'],
        num_query=config['data']['num_query'],
        mask_ratio=config['data']['mask_ratio'],
        img_size=tuple(config['data']['img_size'])
    )
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=True,
        num_workers=config['training']['num_workers'],
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=False,
        num_workers=config['training']['num_workers'],
        pin_memory=True
    )
    
    return train_loader, val_loader


def main():
    args = parse_args()
    
    # Load configuration
    config = load_config(args.config)
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Initialize wandb if requested
    if args.wandb:
        wandb.init(
            project='writer-adaptive-htr',
            config=config,
            name=f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        )
    
    # Set device
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create model
    print("Creating model...")
    model = WriterAdaptivePageHTR(
        vocab_size=config['model']['vocab_size'],
        config={
            'encoder_channels': config['model']['encoder_channels'],
            'decoder_dim': config['model']['decoder_dim'],
            'decoder_heads': config['model']['decoder_heads'],
            'decoder_layers': config['model']['decoder_layers'],
            'style_dim': config['model']['style_dim'],
            'num_writer_classes': config['model']['num_writer_classes']
        }
    )
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Create meta-learning trainer
    print("Creating meta-learning trainer...")
    trainer = MetaLearningTrainer(
        model=model,
        inner_lr=config['training']['inner_lr'],
        outer_lr=config['training']['outer_lr'],
        num_inner_steps=config['training']['num_inner_steps'],
        device=device
    )
    
    # Resume from checkpoint if specified
    start_epoch = 0
    best_val_loss = float('inf')
    
    if args.resume:
        print(f"Resuming from checkpoint: {args.resume}")
        start_epoch, metrics = trainer.load_checkpoint(args.resume)
        best_val_loss = metrics.get('val_loss', float('inf'))
        start_epoch += 1
    
    # Create dataloaders
    print("Loading data...")
    train_loader, val_loader = create_dataloaders(config, args.data_root)
    print(f"Training episodes: {len(train_loader)}")
    print(f"Validation episodes: {len(val_loader)}")
    
    # Training loop
    print("\nStarting training...")
    num_epochs = config['training']['num_epochs']
    
    for epoch in range(start_epoch, num_epochs):
        print(f"\n{'='*60}")
        print(f"Epoch {epoch+1}/{num_epochs}")
        print(f"{'='*60}")
        
        # Train
        train_losses = trainer.train_epoch(train_loader, epoch)
        
        print(f"\nTraining losses:")
        for key, val in train_losses.items():
            print(f"  {key}: {val:.4f}")
        
        # Validate
        print("\nValidating...")
        val_losses = trainer.validate(val_loader)
        
        print(f"\nValidation losses:")
        for key, val in val_losses.items():
            print(f"  {key}: {val:.4f}")
        
        # Log to wandb
        if args.wandb:
            wandb.log({
                'epoch': epoch,
                **{f'train/{k}': v for k, v in train_losses.items()},
                **{f'val/{k}': v for k, v in val_losses.items()}
            })
        
        # Save checkpoint
        val_loss = val_losses['htr_loss']
        
        # Save latest
        checkpoint_path = output_dir / f'checkpoint_epoch_{epoch:03d}.pt'
        trainer.save_checkpoint(
            str(checkpoint_path),
            epoch,
            {**train_losses, **val_losses}
        )
        
        # Save best
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_path = output_dir / 'best_model.pt'
            trainer.save_checkpoint(
                str(best_path),
                epoch,
                {**train_losses, **val_losses}
            )
            print(f"✓ New best model saved! Val loss: {val_loss:.4f}")
        
        # Clean up old checkpoints (keep only last 3)
        checkpoints = sorted(output_dir.glob('checkpoint_epoch_*.pt'))
        if len(checkpoints) > 3:
            for ckpt in checkpoints[:-3]:
                ckpt.unlink()
    
    print("\n" + "="*60)
    print("Training completed!")
    print(f"Best validation loss: {best_val_loss:.4f}")
    print(f"Checkpoints saved to: {output_dir}")
    print("="*60)
    
    if args.wandb:
        wandb.finish()


if __name__ == '__main__':
    main()
