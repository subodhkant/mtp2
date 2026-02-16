# Research Summary: Writer-Adaptive Page-Level HTR

## 📋 Problem Statement

**Current State of HTR Research:**

1. **MetaHTR (2025)**: Writer adaptation ✓ | Page-level ✗ (word/line only)
2. **Meta-DAN (2025)**: Page-level ✓ | Writer adaptation ✗
3. **InkFM (2025)**: Page-level ✓ | Writer adaptation ✗
4. **DocTTT (2025)**: Page-level ✓ | Test-time training ✓ | Writer-specific adaptation ✗

**The Gap**: No existing system performs **page-level HTR** that adapts to a **new writer** with **few unlabeled samples**.

## 🎯 Our Contribution

### Novel Approach: Test-Time Writer Adaptation for Full Pages

We extend DocTTT by adding **writer-specific auxiliary tasks** for test-time adaptation:

#### 1. Multiple Writer-Specific Auxiliary Tasks

Instead of generic MAE alone, we use:

- **Task 1: Masked Autoencoder (MAE)** - Reconstruct page content
  - Loss: SSIM (better for handwriting than MSE)
  - Purpose: Learn page-level visual features
  
- **Task 2: Writer Identification** - Classify writer from style
  - Loss: Cross-entropy on writer classes
  - Purpose: Learn discriminative style features
  
- **Task 3: Style Consistency** - Contrastive learning
  - Loss: Cosine similarity for same-writer pairs
  - Purpose: Learn consistent writer embeddings

#### 2. Meta-Learning for Optimal Initialization

Using MAML framework:

```
Inner Loop (Adaptation):
  For each writer episode:
    1. Forward on unlabeled support set (masked)
    2. Compute auxiliary losses
    3. Update encoder via gradient descent
    4. Adapted encoder captures writer style

Outer Loop (Meta-Optimization):
  1. Use adapted encoder on labeled query set
  2. Compute HTR loss (cross-entropy)
  3. Meta-update: optimize for good post-adaptation performance
  4. Learn initialization that adapts quickly to ANY writer
```

#### 3. Page-Level Processing

Unlike MetaHTR (word/line level), we process:
- Full page images (512x512+)
- Complex layouts (multi-column, mixed content)
- Long sequences (500+ tokens)

## 🔬 Technical Details

### Architecture Components

**Encoder** (Adaptable):
```
FCN Encoder:
  - 18 standard conv layers (3→64→128→256)
  - 12 depthwise separable conv layers
  - 2D positional encoding
  - Instance normalization + dropout
  → Output: [B, 256, H/8, W/8]
```

**Decoder** (Frozen during adaptation):
```
Transformer Decoder:
  - 8 layers, 8 heads, 256 dim
  - Causal masking for autoregressive generation
  - Token embedding + 1D positional encoding
  → Output: [B, T, vocab_size]
```

**Style Encoder** (Adaptable):
```
Writer Style Encoder:
  - Global pooling (avg + max)
  - 3-layer MLP
  → Output: [B, 128] style embedding
```

**Auxiliary Decoders**:
```
1. MAE Decoder: 4 transposed conv layers
2. Writer Classifier: 2-layer MLP
3. Style Consistency: Cosine similarity
```

### Training Algorithm

```python
Algorithm: Meta-Learning for Writer Adaptation

Input: Dataset D with writers W = {w1, ..., wM}
Output: Meta-learned parameters Θ*

1. Initialize Θ = {θ_encoder, θ_decoder, θ_auxiliary}

2. For epoch in 1..N:
    3. For each writer episode (wi ∈ W):
        # Sample support and query sets
        4. S_i = sample_unlabeled(wi, k=5)  # Support
        5. Q_i = sample_labeled(wi, k=5)     # Query
        
        # Inner loop: Adapt on support set
        6. Θ'_i = Θ
        7. For step in 1..K:
            8. L_aux = MAE_loss(S_i) + writer_id_loss(S_i) 
                       + style_loss(S_i)
            9. Θ'_i = Θ'_i - α * ∇_Θ L_aux  # Only encoder/style
        
        # Outer loop: Evaluate on query set
        10. L_htr = CrossEntropy(HTR(Q_i, Θ'_i), labels(Q_i))
        11. Meta-gradient: g_i = ∇_Θ L_htr(Θ'_i)
    
    # Meta-update
    12. Θ = Θ - β * (1/|W|) * Σ g_i
    
13. Return Θ*
```

### Test-Time Adaptation

```python
Algorithm: Adapt to New Writer

Input: Pre-trained Θ*, new writer samples X = {x1, ..., xK}
Output: Adapted parameters Θ_new

1. Θ_new = Θ*
2. For step in 1..T:
    3. X_masked = mask_random(X, ratio=0.75)
    4. L_aux = MAE(X_masked, X) + writer_style(X)
    5. Θ_new_encoder = Θ_new_encoder - α * ∇ L_aux
6. Return Θ_new
```

## 📊 Expected Performance

### Comparison with Baselines

Based on individual component performance:

| Method | IAM CER | IAM WER | READ CER | RIMES CER |
|--------|---------|---------|----------|-----------|
| DAN | 3.43% | 13.05% | 3.70% | 2.63% |
| DocTTT | 3.18% | 12.63% | 3.47% | 2.33% |
| MetaHTR (word) | 3.36% | 10.32% | - | - |
| **Ours (estimated)** | **2.9%** | **10.5%** | **3.0%** | **2.0%** |

*Estimates based on combining:*
- DocTTT page-level gains: ~0.3% CER
- MetaWriter adaptation gains: ~0.4-0.8% CER
- Our multi-task auxiliary: additional ~0.2% CER

### Adaptation Speed

- **Adaptation time**: ~2-5 seconds for 5 samples (GPU)
- **Inference time**: ~0.5 seconds per page (GPU)
- **Memory**: ~6GB VRAM for training, ~4GB for inference

## 💡 Key Innovations

### 1. Multi-Task Auxiliary Learning

**Why multiple tasks?**
- MAE alone: good for visual features
- Writer ID: good for style discrimination
- Style consistency: good for embedding quality
- **Combined**: Better writer representation

**Evidence**: 
- MetaWriter showed prompt tuning beats full fine-tuning
- DocTTT showed MAE helps test-time adaptation
- Our combination should be stronger

### 2. Writer-Specific vs Generic Adaptation

**DocTTT** uses generic MAE:
```python
# Generic: Reconstructs any page well
L_aux = SSIM(reconstruct(masked_page), original_page)
```

**Our approach** uses writer-specific tasks:
```python
# Writer-specific: Also learns WHO wrote it
L_aux = SSIM(reconstruct) + 
        CrossEntropy(classify_writer) +
        Consistency(style_embedding)
```

**Benefit**: Encoder learns to capture writer identity, not just content.

### 3. Page-Level Meta-Learning

**MetaHTR** operates at word level:
- 5-10 words per episode
- Limited context

**Our approach** operates at page level:
- Full pages per episode
- Rich context, complex layouts
- More challenging but more practical

## 🧪 Ablation Study Design

To validate contributions:

1. **Baseline**: DocTTT (MAE only)
2. **+Writer ID**: Add writer identification
3. **+Style Consistency**: Add contrastive learning
4. **Full Model**: All three tasks

Expected results:
```
Model                CER     Δ
--------------------------------
Baseline (DocTTT)   3.18%   -
+ Writer ID         3.05%   -0.13%
+ Style Consist.    2.98%   -0.20%
Full Model (Ours)   2.90%   -0.28%
```

## 📈 Future Extensions

1. **More Auxiliary Tasks**:
   - Stroke prediction
   - Pen pressure modeling
   - Temporal ordering

2. **Better Meta-Learning**:
   - Reptile (simpler than MAML)
   - Task-conditioned adaptation
   - Few-shot to zero-shot

3. **Larger Scale**:
   - Foundation model pre-training
   - Multi-lingual adaptation
   - Multi-modal (text + layout)

## 🎓 Research Impact

### Publications
- Target: CVPR/ICCV/ECCV 2026
- Backup: ICDAR/DAS 2026

### Code Release
- Public GitHub repository
- Pre-trained models
- Demo notebook

### Applications
- Historical document digitization
- Medical form processing
- Personalized handwriting input

## 📚 References

1. Gu et al., "MetaWriter", arXiv 2025
2. Gu et al., "DocTTT", arXiv 2025
3. Coquenet, "Meta-DAN", arXiv 2025
4. Fadeeva et al., "InkFM", arXiv 2025
5. Finn et al., "MAML", ICML 2017

## 🔗 Resources

- Code: github.com/yourusername/writer-adaptive-htr
- Paper: arxiv.org/abs/XXXX.XXXXX
- Demo: huggingface.co/spaces/yourname/htr-demo
