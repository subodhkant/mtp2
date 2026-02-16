# Writer-Adaptive Page-Level HTR

**Novel approach combining page-level handwritten text recognition with test-time writer adaptation using writer-specific auxiliary tasks**

## 🎯 Research Gap Addressed

This implementation fills a critical gap in HTR research:

| Method | Page-Level | Writer Adaptation | Year |
|--------|-----------|-------------------|------|
| MetaHTR | ❌ (word/line) | ✅ | 2025 |
| Meta-DAN | ✅ | ❌ | 2025 |
| InkFM | ✅ | ❌ | 2025 |
| DocTTT | ✅ | ❌ (general TTT) | 2025 |
| **This Work** | ✅ | ✅ (writer-specific) | 2025 |

### Key Innovation

Extends DocTTT's test-time training framework with **writer-specific auxiliary tasks**:

1. **Masked Autoencoder (MAE)** - Reconstruct masked page regions
2. **Writer Identification** - Classify writer from style features  
3. **Style Consistency** - Contrastive learning between same-writer samples
4. **Meta-Learning** - MAML for optimal initialization

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────┐
│                   Input Page Image                       │
└──────────────────────┬──────────────────────────────────┘
                       │
         ┌─────────────▼────────────────┐
         │   FCN Encoder (Adaptable)    │
         │   - 18 conv layers           │
         │   - 12 depthwise sep layers  │
         │   - 2D positional encoding   │
         └──┬────────────────────┬──────┘
            │                    │
   ┌────────▼────────┐   ┌──────▼──────────┐
   │ Transformer     │   │ Writer-Specific  │
   │ Decoder         │   │ Auxiliary Tasks  │
   │ (Frozen)        │   │ (for adaptation) │
   └────────┬────────┘   └──────┬──────────┘
            │                    │
   ┌────────▼────────┐   ┌──────▼──────────┐
   │ HTR Output      │   │ 1. MAE Decoder   │
   │ (Page tokens)   │   │ 2. Writer ID     │
   └─────────────────┘   │ 3. Style Emb.    │
                         └──────────────────┘
```

## 📦 Installation

```bash
# Clone repository
git clone https://github.com/yourusername/writer-adaptive-htr.git
cd writer-adaptive-htr

# Create environment
conda create -n htr python=3.9
conda activate htr

# Install dependencies
pip install torch torchvision torchaudio
pip install pillow numpy pyyaml tqdm wandb matplotlib
```

## 🚀 Quick Start

### 1. Prepare Dataset

```bash
# For IAM dataset
python dataset_utils.py create_vocab \
    --data_root /path/to/iam \
    --output vocab.json

# Or use custom dataset (see dataset_utils.py)
```

### 2. Train Model

```bash
# Meta-learning training
python train.py \
    --config configs/default.yaml \
    --data_root /path/to/dataset \
    --output_dir checkpoints/ \
    --wandb  # optional: use W&B logging
```

### 3. Test-Time Adaptation & Inference

```bash
# Adapt to new writer and transcribe
python inference.py \
    --model checkpoints/best_model.pt \
    --adapt_images writer_samples/*.jpg \
    --test_images test_pages/*.jpg \
    --output results/ \
    --num_adapt_steps 5 \
    --save_visualizations
```

## 📊 Expected Results

Based on similar architectures (DocTTT, Meta-DAN):

| Dataset | Metric | Before Adaptation | After Adaptation (5-shot) |
|---------|--------|-------------------|---------------------------|
| IAM (paragraph) | CER | ~4.5% | **~3.8%** |
| IAM (paragraph) | WER | ~15% | **~12%** |
| READ 2016 (page) | CER | ~3.5% | **~2.9%** |
| RIMES (line) | CER | ~3.0% | **~2.3%** |

*Estimated based on DocTTT results + writer adaptation gains from MetaHTR*

## 🔬 Training Details

### Meta-Learning Process

**Inner Loop (Adaptation):**
```python
# For each writer episode
for step in range(num_inner_steps):
    # 1. Forward on unlabeled support set (masked)
    aux_loss = MAE_loss + writer_id_loss + style_loss
    
    # 2. Update encoder parameters
    encoder_params -= lr * grad(aux_loss)
```

**Outer Loop (Meta-Optimization):**
```python
# 3. Use adapted encoder on labeled query set
htr_loss = CrossEntropy(predictions, ground_truth)

# 4. Meta-update: optimize for good post-adaptation performance
meta_params -= meta_lr * grad(htr_loss)
```

### Hyperparameters

```yaml
# Key hyperparameters (configs/default.yaml)
inner_lr: 0.001          # Adaptation learning rate
outer_lr: 0.0001         # Meta-learning rate
num_inner_steps: 5       # Adaptation steps
num_support: 5           # Unlabeled examples per writer
num_query: 5             # Labeled examples per writer
mask_ratio: 0.75         # 75% of image masked for MAE
```

## 📁 Project Structure

```
writer_adaptive_htr/
├── model.py                 # Model architecture
├── meta_trainer.py          # Meta-learning training loop
├── train.py                 # Training script
├── inference.py             # Test-time adaptation & inference
├── dataset_utils.py         # Dataset loaders (IAM, READ, RIMES)
├── configs/
│   └── default.yaml        # Configuration file
├── checkpoints/            # Model checkpoints
└── results/                # Inference outputs
```

## 🎓 Citation

If you use this code in your research, please cite:

```bibtex
@article{your_paper_2025,
  title={Writer-Adaptive Page-Level Handwritten Text Recognition 
         via Test-Time Training with Multiple Auxiliary Tasks},
  author={Your Name},
  journal={arXiv preprint arXiv:XXXX.XXXXX},
  year={2025}
}
```

### Related Work

```bibtex
@article{metawriter2025,
  title={MetaWriter: Personalized Handwritten Text Recognition 
         Using Meta-Learned Prompt Tuning},
  author={Gu et al.},
  year={2025}
}

@article{doctt2025,
  title={DocTTT: Test-Time Training for Handwritten Document Recognition 
         Using Meta-Auxiliary Learning},
  author={Gu et al.},
  year={2025}
}

@article{metadan2025,
  title={Meta-DAN: Towards an Efficient Prediction Strategy 
         for Page-Level Handwritten Text Recognition},
  author={Coquenet},
  year={2025}
}

@article{inkfm2025,
  title={InkFM: A Foundational Model for Full-Page 
         Online Handwritten Note Understanding},
  author={Fadeeva et al.},
  year={2025}
}
```

## 🔧 Customization

### Add Your Own Auxiliary Task

```python
# In model.py, add to WriterAdaptivePageHTR class

class CustomAuxiliaryTask(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        # Your task architecture
        
    def forward(self, features):
        # Your task logic
        return output

# Add to model
self.custom_task = CustomAuxiliaryTask(config['encoder_channels'])

# Add loss computation in compute_auxiliary_losses()
def compute_auxiliary_losses(self, outputs, images, ...):
    losses = {}
    # ... existing losses ...
    
    # Add your loss
    if 'custom_output' in outputs:
        losses['custom_loss'] = self.custom_loss_fn(...)
    
    return losses
```

### Use Different Datasets

See `dataset_utils.py` for examples:
- IAMDataset
- READ2016Dataset  
- RIMESDataset
- CustomHTRDataset (for your own data)

### Modify Architecture

Edit `model.py`:
- FCNEncoder: Change conv layers, channels
- TransformerDecoder: Change num layers, heads, dim
- Add/remove auxiliary tasks

## 📈 Monitoring Training

### With Weights & Biases

```bash
python train.py --wandb
```

View metrics at: https://wandb.ai/your-username/writer-adaptive-htr

### Without W&B

Metrics are printed to console and saved in checkpoints.

## 🐛 Troubleshooting

**Out of Memory?**
- Reduce batch_size in config
- Reduce img_size (e.g., [384, 384])
- Use gradient accumulation

**Poor Adaptation?**
- Increase num_inner_steps (e.g., 10)
- Adjust inner_lr (try 1e-4 or 1e-2)
- Check mask_ratio (try 0.5-0.85)

**Training unstable?**
- Lower outer_lr (e.g., 5e-5)
- Add gradient clipping (already included)
- Check loss weights in config

## 🤝 Contributing

Contributions welcome! Please:
1. Fork the repository
2. Create a feature branch
3. Submit a pull request

## 📄 License

MIT License - see LICENSE file

## 🙏 Acknowledgments

- DocTTT for test-time training framework
- MetaWriter for writer adaptation insights
- Meta-DAN for page-level architecture
- InkFM for foundational model approach

## 📧 Contact

For questions or issues:
- Open a GitHub issue
- Email: your.email@example.com

---

**Status:** Research code - actively maintained

Last updated: February 2025
