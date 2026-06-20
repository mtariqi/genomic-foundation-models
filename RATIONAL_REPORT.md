# Rational Report: GenomicFoundation — Deep Learning for Genomics

### A Complete Technical & Conceptual Explanation of Three PyTorch Projects

**Author:** Md Tariqul Islam &nbsp;·&nbsp; [github.com/mtariqi](https://github.com/mtariqi) &nbsp;·&nbsp; [mtariqi.github.io](https://mtariqi.github.io)  
**Purpose:** Self-study rational report — understanding every component of the GenomicFoundation portfolio  
**Audience:** Intermediate Python/PyTorch developer with bioinformatics background

---

## Table of Contents

1. [Why These Three Projects?](#1-why-these-three-projects)
2. [Foundational Concepts You Must Understand First](#2-foundational-concepts-you-must-understand-first)
3. [Project 1 — DNA Foundation Model (DNABERT-style)](#3-project-1--dna-foundation-model-dnabert-style)
4. [Project 2 — Single-Cell RNA-seq Cell Type Classifier](#4-project-2--single-cell-rna-seq-cell-type-classifier)
5. [Project 3 — Genomic Variant Effect Predictor](#5-project-3--genomic-variant-effect-predictor)
6. [How the Three Projects Connect](#6-how-the-three-projects-connect)
7. [Training Strategy Across All Projects](#7-training-strategy-across-all-projects)
8. [How to Explain This to an Interviewer](#8-how-to-explain-this-to-an-interviewer)
9. [Next Steps for Real Data Experiments](#9-next-steps-for-real-data-experiments)
10. [References](#10-references)

---

## 1. Why These Three Projects?

The job description calls for someone who can build **foundation models for biological sequences**, handle **single-cell genomics**, and demonstrate a track record of **building and scaling AI models from initial conception to production**. 

Most bioinformaticians can run existing tools. What this employer wants is someone who understands these models well enough to *build them from scratch*. These three projects deliberately cover the full stack of modern genomic AI:

| Project | What it proves to employers |
|---|---|
| DNA Foundation Model | You understand transformer architecture at the code level, can implement pre-training from scratch, and know how NLP foundations transfer to genomics |
| scRNA-seq Classifier | You can handle high-dimensional, sparse, noisy biological data; you know the scRNA-seq analysis ecosystem (Scanpy, AnnData); you can build hybrid architectures |
| Variant Effect Predictor | You can build sequence-to-function models (the frontier of genomic AI); you understand regulatory biology; you can implement interpretability tools |

Together they demonstrate coverage of DNA sequences, RNA expression, and genomic variants — the three core data modalities in computational genomics.

---

## 2. Foundational Concepts You Must Understand First

Before reading the code explanations, make sure you understand these six ideas. If any is unclear, the rest of the report will fill in the gaps.

### 2.1 What is a Neural Network? (Quick recap)

A neural network is a function that maps inputs to outputs through layers of learnable linear transformations followed by non-linear activation functions. The parameters (weights) of these transformations are learned by computing a loss (a measure of how wrong the output is) and updating weights using gradient descent via backpropagation.

In PyTorch:
```python
# A simple 2-layer neural network
model = nn.Sequential(
    nn.Linear(in_features=100, out_features=64),  # learnable weight matrix
    nn.ReLU(),                                     # non-linearity
    nn.Linear(64, 10),                             # output layer
)
output = model(input_tensor)   # forward pass
loss   = criterion(output, labels)
loss.backward()                # compute gradients
optimizer.step()               # update weights
```

### 2.2 What is a Transformer? (The key architecture)

The Transformer (Vaswani et al., 2017) is the architecture underlying GPT, BERT, and all modern large language models. Its core innovation is **self-attention**: every position in a sequence can directly attend to every other position, regardless of distance. This is fundamentally different from RNNs, which process sequences step by step.

The core self-attention computation is:

```
Attention(Q, K, V) = softmax(QK^T / √d_k) · V
```

Where:
- **Q** (Query): "What am I looking for?"
- **K** (Key): "What do I contain?"
- **V** (Value): "What information do I carry?"
- **d_k**: scaling factor to prevent vanishing gradients

The **softmax(QK^T / √d_k)** term produces an *attention weight matrix* — a distribution over the sequence showing how much each position should attend to each other position. Multiplying by **V** then mixes the information according to these weights.

**Why does this matter for genomics?** Transcription factors bind specific DNA motifs (short sequences), then interact with other transcription factors and enhancers that may be thousands of base pairs away. Self-attention can model these long-range dependencies in a single layer, whereas a CNN would need many stacked layers to achieve the same effective receptive field.

### 2.3 What is BERT and Masked Language Modeling?

BERT (Bidirectional Encoder Representations from Transformers) is a transformer trained with a self-supervised objective called **Masked Language Modeling (MLM)**:

1. Take a sentence: "The cat sat on the mat"
2. Randomly mask 15% of words: "The [MASK] sat on the [MASK]"
3. Train the model to predict the masked words from context
4. The model must understand bidirectional context to do this well

This is called *self-supervised* because no human labels are needed — the training signal comes from the data itself. After pre-training on massive text corpora, BERT learns rich contextual representations that transfer to many downstream tasks via **fine-tuning** (adding a task-specific head and training on labeled data).

DNABERT applies this exact idea to DNA: pre-train on the human genome with masked k-mer prediction, then fine-tune for promoter detection, splice site prediction, etc.

### 2.4 What is a k-mer?

A k-mer is a subsequence of length k extracted from a biological sequence. For k=6 (hexamers):

```
DNA:    A T C G A T C G A T
6-mers: ATCGAT
         TCGATC
          CGATCG
           GATCGA
            ATCGAT ...
```

This sliding window produces overlapping 6-mers. With 4 possible bases (A, T, C, G), there are 4^6 = 4,096 possible 6-mers — a manageable vocabulary size. K-mers are biologically meaningful because:
- 6-mers cover most transcription factor binding motifs (typically 6–10bp)
- They preserve local sequence context that single-nucleotide encoding loses
- They reduce sequence length by a factor of ~6, making transformer processing cheaper

### 2.5 What is scRNA-seq?

Single-cell RNA sequencing (scRNA-seq) measures the gene expression profile of individual cells. The output is a matrix of shape (n_cells × n_genes) where each entry is the number of RNA transcripts detected for that gene in that cell. Key challenges:

- **High dimensionality**: 20,000+ genes per cell
- **Sparsity**: 80–95% of values are zero (dropout)
- **Batch effects**: technical variation between experiments masks biological signal
- **Class imbalance**: rare cell types (e.g., dendritic cells) are vastly outnumbered by common types (e.g., T cells)

Standard analysis uses the Scanpy Python library and focuses on 2,000–5,000 **Highly Variable Genes (HVGs)** — genes whose expression varies most across cells and therefore carry the most discriminative information.

### 2.6 What is Variant Effect Prediction?

A genomic variant is a position in the genome where one individual's DNA differs from a reference sequence. The most common type is a **Single Nucleotide Polymorphism (SNP)** — a single base change. The fundamental question is: does this variant affect the function of nearby genes?

Variants in:
- **Coding regions** may change amino acids (missense) or introduce stop codons (nonsense)
- **Regulatory regions** (promoters, enhancers) may affect transcription factor binding and gene expression
- **Splice sites** may disrupt mRNA splicing

Deep learning models predict variant effects by:
1. Encoding the reference sequence (normal) as a fixed-length vector
2. Encoding the alternate sequence (with variant) as another vector
3. The *difference* between predictions = the predicted effect of the variant

---

## 3. Project 1 — DNA Foundation Model (DNABERT-style)

### 3.1 The Big Idea

We train a transformer model on raw DNA sequences using masked language modeling — no labels needed. The model learns the "grammar" of DNA: which k-mers appear together, what patterns characterize promoters, how exons differ from introns. This pre-trained model can then be fine-tuned on small labeled datasets for specific tasks, achieving much better performance than training from scratch on limited labeled data.

This is exactly what GPT and BERT do for English text, but applied to the language of DNA.

### 3.2 Component-by-Component Explanation

#### DNAFoundationConfig

```python
@dataclass
class DNAFoundationConfig:
    vocab_size:   int = 4096    # 4^6 possible 6-mers
    hidden_size:  int = 256     # embedding dimension — size of each token's vector
    num_layers:   int = 6       # how many transformer blocks to stack
    num_heads:    int = 8       # how many parallel attention heads
    ff_dim:       int = 1024    # size of feed-forward hidden layer
    max_seq_len:  int = 512     # maximum number of tokens per sequence
    mask_prob:    float = 0.15  # fraction of tokens to mask during pre-training
```

**Why hidden_size=256?** This is the dimensionality of every token's embedding vector. Larger = more expressive but slower. BERT-base uses 768; our smaller model uses 256 for efficient demonstration.

**Why num_heads=8?** Multi-head attention runs self-attention in parallel 8 times, each with a different learned projection. Each head can specialize in a different type of relationship (e.g., one head learns GC-content patterns, another learns distance to transcription start sites). The outputs are concatenated: 8 heads × 32 dimensions = 256 total.

#### KmerTokenizer

The tokenizer converts a raw DNA string into a list of integer token IDs.

```python
# Input:  "ATCGATCG" with k=6
# Step 1: Extract overlapping 6-mers
# kmers = ["ATCGAT", "TCGATC", "CGATCG"]

# Step 2: Look up each kmer in vocabulary dictionary
# "ATCGAT" → 847
# "TCGATC" → 1203
# "CGATCG" → 512

# Step 3: Prepend [CLS] (ID=2), append [SEP] (ID=3), pad to max_len
# final tokens = [2, 847, 1203, 512, 3, 0, 0, 0, ..., 0]
#                 CLS  tok1  tok2  tok3  SEP  PAD...
```

The **[CLS] token** is critical: after passing through the transformer, the [CLS] position accumulates a global representation of the entire sequence, which is used for classification tasks.

**BERT-style masking strategy:**
- 80% of selected tokens → replaced with [MASK]
- 10% of selected tokens → replaced with a random token (adds noise, prevents the model from just memorizing [MASK] positions)
- 10% of selected tokens → kept unchanged (forces the model to maintain representations even when not masked)

This asymmetric masking was an important design decision in the original BERT paper and is preserved here.

#### SinusoidalPositionalEncoding

Transformers have no inherent notion of order — self-attention treats the input as a *set*, not a *sequence*. Positional encoding injects information about token positions.

The sinusoidal formula is:

```
PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
```

Each position gets a unique vector of sines and cosines at different frequencies. The key property is that `PE(pos + k)` can be expressed as a linear function of `PE(pos)` for any constant offset k — meaning the model can learn relative positions without explicit supervision.

**Why not learned positional embeddings?** Learned embeddings work well but can struggle to generalize to sequence lengths not seen during training. Sinusoidal encoding generalizes to arbitrary lengths by design.

#### DNATransformerBlock

```python
class DNATransformerBlock(nn.Module):
    def forward(self, x, key_padding_mask=None):
        # Pre-LayerNorm self-attention
        normed = self.norm1(x)
        attn_out, _ = self.attn(normed, normed, normed, ...)
        x = x + attn_out       # residual connection

        # Pre-LayerNorm feed-forward
        x = x + self.ff(self.norm2(x))   # residual connection
        return x
```

Two important design choices here:

**Pre-LayerNorm vs Post-LayerNorm:** Original BERT used Post-LN (normalization after residual addition). Research has shown Pre-LN (normalization before attention) is more stable during training, especially for deeper networks. We use Pre-LN.

**Residual connections** (`x = x + attn_out`): These allow gradients to flow directly through many layers without vanishing. Without them, 6-layer transformers would be very difficult to train. This is the same idea as ResNet skip connections.

**GELU activation:** The Gaussian Error Linear Unit outperforms ReLU in language models. Mathematically: `GELU(x) = x · Φ(x)` where Φ is the standard normal CDF. This gives a smooth, probabilistic gating effect.

#### DNAFoundationModel

The model has two forward methods:

**`forward_mlm`** (pre-training):
```
input_ids (with masks) → encode() → mlm_head → logits over vocabulary
loss = cross_entropy(logits, original_tokens, ignore_index=-100)
```
The `-100` value in labels tells PyTorch to ignore unmasked positions in the loss — we only penalize predictions on the masked tokens.

**`forward_classify`** (fine-tuning):
```
input_ids → encode() → hidden[:, 0, :] (CLS token) → cls_head → 2 logits
```
Only the [CLS] token representation is used for classification. This works because during pre-training, the model learned to compress sequence-level information into the [CLS] position.

### 3.3 Training Procedure

**Pre-training:** AdamW optimizer with weight decay (L2 regularization on weights, excluding biases and LayerNorm parameters). OneCycleLR scheduler: learning rate increases from 0 during 10% warmup, then follows a cosine decay. This warmup prevents early instability when model weights are randomly initialized.

**Fine-tuning:** Only the classification head parameters are updated initially, with a much lower learning rate (5e-5 vs 1e-4). This is called *linear probing* and is standard practice: the pre-trained encoder is frozen to preserve the learned representations while the task head adapts.

### 3.4 Connection to Published Work

This model directly implements the core ideas of:
- **DNABERT** (Ji et al., 2021): k-mer tokenization + BERT pre-training on the human genome
- **Nucleotide Transformer** (Dalla-Torre et al., 2023): scaled-up version using multi-species genomes
- **GROVER** (Zhou et al., 2023): applying masked modeling to regulatory sequences

---

## 4. Project 2 — Single-Cell RNA-seq Cell Type Classifier

### 4.1 The Big Idea

Given a cell's gene expression profile (a vector of 2,000 numbers representing how much each gene is expressed), classify what type of cell it is. This is fundamentally a high-dimensional classification problem, but with several unique challenges:
- The input is extremely sparse (mostly zeros — genes that aren't expressed)
- Adjacent genes in the chromosomal order often form co-expression clusters
- Long-range regulatory relationships exist across the entire genome
- Technical batch effects confound biological signals

We solve this with a hybrid CNN (for local co-expression) + Transformer (for global gene interactions) + batch correction.

### 4.2 Component-by-Component Explanation

#### ScRNAPreprocessor

Raw scRNA-seq data is count data — integer read counts that are heavily influenced by sequencing depth (how many total reads a cell gets). Two cells with identical biology may have very different raw counts if one was sequenced more deeply. Preprocessing removes this technical variation:

**Step 1 — Library size normalization:**
```python
normalized = counts / total_counts_per_cell * 10,000
```
This rescales every cell to have the same total count (10,000 by convention), making cells comparable regardless of sequencing depth.

**Step 2 — log1p transform:**
```python
log_normalized = log(normalized + 1)
```
Raw RNA-seq data follows a negative binomial distribution — highly skewed with some genes expressed at very high levels. The log transform compresses this dynamic range, making the data approximately normally distributed and easier for neural networks to process. The `+1` prevents log(0) errors.

**Step 3 — Highly Variable Gene (HVG) selection:**
Instead of using all 20,000+ genes, we select the 2,000 genes that vary most across cells. These carry the most discriminative information for cell type classification. Less variable genes are mostly noise.

**Step 4 — Expression binning:**
Continuous log-normalized values are discretized into bins. This is analogous to how BERT tokenizes continuous word embeddings — it creates a cleaner input representation for the neural network.

#### GeneExpressionCNN

```python
class GeneExpressionCNN(nn.Module):
    # Treats gene expression as a 1D signal ordered by chromosomal position
    # CNN kernel slides along the gene axis, detecting local co-expression patterns
```

The key conceptual innovation here: we reorder genes by their chromosomal position before feeding them to the CNN. Why? Because genes that are physically close on a chromosome are often co-regulated — they share enhancers, are in the same topologically associating domain (TAD), or are part of the same gene cluster (e.g., the HOX gene clusters).

```
Chromosome 1: [Gene1, Gene2, Gene3, Gene4, Gene5, ...]
                  ↓ treat as 1D sequence
CNN kernel=5: detects patterns like [high, low, high, high, low]
              which may correspond to a co-expression module
```

The three CNN layers have progressively larger effective receptive fields:
- Layer 1 (kernel=5): detects local 5-gene co-expression patterns
- Layer 2 (kernel=3): detects patterns of patterns (modules)
- Layer 3 (kernel=3): detects higher-order regulatory blocks

#### GeneAttentionLayer

After the CNN extracts local features, the transformer attention layer allows the model to capture **long-range gene regulatory interactions**:

```
Gene TP53 (chromosome 17) attends to → Gene MDM2 (chromosome 12)
Gene BRCA1 (chromosome 17) attends to → Gene RAD51 (chromosome 15)
```

These are transcription factor → target gene relationships that span different chromosomes and would be invisible to a CNN. The attention mechanism allows the model to dynamically learn which gene-gene relationships matter for each cell type classification decision.

#### ScRNACellTypeClassifier

The full forward pass:

```
Raw counts (2000 genes)
    ↓ library normalization + log1p
    ↓ Input projection (Linear + BatchNorm + GELU)
    ↓ Reshape to (B, 1, 2000)
    ↓ CNN → (B, 2000, 256) local gene features
    ↓ Add batch correction embedding (optional)
    ↓ Transformer attention × 3 layers
    ↓ Global average pooling: mean over 2000 gene dimension → (B, 256) cell vector
    ↓ Classifier head → 10 cell type logits
```

**Why global average pooling over the gene dimension?** Unlike sequence tasks where only the [CLS] token is used, here every gene contributes to the cell's identity. Averaging over all gene representations gives a holistic cell-level embedding that captures contributions from all genes.

#### FocalLoss

Standard cross-entropy loss treats all misclassifications equally. But in scRNA-seq datasets, some cell types (e.g., mast cells, plasmacytoid dendritic cells) may constitute less than 1% of cells. The model will naturally ignore these rare types to minimize average loss.

Focal loss reweights the training by focusing more on hard, misclassified examples:

```
FL(p_t) = -α_t · (1 - p_t)^γ · log(p_t)

Where:
  p_t = predicted probability for the correct class
  (1 - p_t)^γ = down-weights easy examples (high p_t)
  γ = 2.0 focuses on hard examples (low p_t)
  α_t = class frequency correction
```

When γ=2, examples the model already predicts correctly with 90% confidence contribute almost nothing to the loss. All the gradient signal comes from the rare cell types the model struggles with.

### 4.3 Batch Effect Correction

Batch effects are technical artifacts arising from different labs, protocols, or sequencing runs that obscure biological signal. Two cells of identical type from different batches may look more different than cells of different types from the same batch.

Our model adds a learned batch embedding:
```python
self.batch_emb = nn.Embedding(20, config.embed_dim)  # up to 20 batches

# During forward pass:
x = x + batch_emb(batch_ids).unsqueeze(1)
```

This is a simple but effective approach: the model learns a per-batch correction vector that shifts the expression representations into a shared space. More sophisticated approaches (Harmony, scVI) use variational autoencoders or adversarial training for the same purpose.

### 4.4 Connection to Published Work

- **scBERT** (Yang et al., 2022): Pure transformer on scRNA-seq, trained with gene expression masking
- **scDeepCluster** (Tian et al., 2019): Autoencoder for scRNA-seq clustering
- **ACTINN** (Ma & Pellegrini, 2020): Simple feed-forward network for cell type annotation
- **Geneformer** (Theodoris et al., 2023): Pre-trained transformer on millions of single-cell profiles

Our model is closest to scBERT but uses the CNN + attention hybrid, which is more parameter-efficient for the 2,000 HVG setting.

---

## 5. Project 3 — Genomic Variant Effect Predictor

### 5.1 The Big Idea

We want to predict whether a genomic variant (a single DNA base change) will affect the function of nearby regulatory elements. This requires the model to:
1. Understand the regulatory grammar encoded in DNA sequences (transcription factor binding motifs, splice signals, promoter elements)
2. Detect changes to this grammar caused by variants
3. Predict downstream functional consequences across multiple assays simultaneously

The approach: center a 1,000 bp window around the variant, encode it as a one-hot matrix, run it through a CNN + transformer, predict multiple chromatin features simultaneously (multi-task learning), then compare predictions for reference vs. alternate allele.

### 5.2 Component-by-Component Explanation

#### One-Hot Encoding

Unlike natural language where words have semantic similarity (king ≈ queen), DNA bases have no inherent numerical relationship. We therefore represent each base as a binary indicator vector:

```
A → [1, 0, 0, 0]
T → [0, 1, 0, 0]
C → [0, 0, 1, 0]
G → [0, 0, 0, 1]
N → [0, 0, 0, 0]  # ambiguous base
```

A sequence of 1,000 bases becomes a (4 × 1,000) matrix, where each column is a one-hot vector. This is passed as a batch tensor of shape (B, 4, 1,000) where B is the batch size.

One-hot encoding is the standard approach for DNA sequences because:
- It makes no assumptions about base similarity
- It works with convolutional filters that slide along the sequence axis
- The model learns base relationships from data, not from encoding assumptions

#### GenomicCNNTower

```python
# Layer 1: Conv1d(4 → 320, kernel=8) + Pool(4)
# Layer 2: Conv1d(320 → 480, kernel=8) + Pool(4)
# Layer 3: Conv1d(480 → 960, kernel=8) + Pool(4)
```

Each convolutional filter of size 8 scans along the sequence and detects a specific pattern. After training, these filters learn to recognize:
- **Layer 1 filters**: transcription factor binding motifs (TATAAA for TATA box, CCAAT for CAAT box, GC-rich regions for SP1)
- **Layer 2 filters**: composite regulatory elements (combinations of TF motifs)
- **Layer 3 filters**: higher-order regulatory modules

MaxPooling(4) after each layer:
- Reduces sequence length by 4× (1000 → 250 → 63 → 16)
- Provides translation invariance (a TATA box shifted 2bp still activates the same filter)
- Dramatically reduces computation for the subsequent transformer

After three pool layers: 1,000bp input → 16 feature vectors of dimension 960, representing the compressed regulatory landscape of the input sequence.

**Receptive field calculation:**
- After Layer 1 (kernel=8, pool=4): each output position sees 8bp
- After Layer 2 (kernel=8, pool=4): each position sees 8 + (8-1)×4 = 36bp
- After Layer 3 (kernel=8, pool=4): each position sees 36 + (8-1)×16 = 148bp

The transformer then captures interactions between these 148bp windows across the full sequence, giving an effective receptive field of ~1,000bp.

#### RelativePositionBias

Standard transformers use absolute positional encodings — they know that position 5 is "the 5th token." But in genomics, what often matters is the *relative* distance between elements: "this enhancer is 500bp upstream of that promoter."

T5-style relative position bias adds a learnable bias to the attention scores based on the relative distance between positions:

```python
# Compute relative positions
rel_pos = pos_i - pos_j  # for all pairs (i, j)
# Clamp to [-max_dist, max_dist] to handle very distant pairs
# Look up learned bias for each distance
bias = bias_table[rel_pos + max_dist]  # shape: (n_heads, L, L)
# Add to attention scores before softmax
scores = QK^T / √d + bias
```

This allows the model to learn that:
- Positions 10bp apart interact very strongly (neighboring regulatory elements)
- Positions 100bp apart interact moderately (same regulatory domain)
- Positions 500bp apart interact weakly (different regulatory regions)

These distance relationships are fundamentally different from how words relate in text, making genomics-specific position encoding an important architectural decision.

#### Multi-Task Prediction Heads

The model predicts three different outputs simultaneously:

**1. Chromatin accessibility head** (1 output):
Predicts whether the sequence corresponds to an open chromatin region (ATAC-seq peak). Open chromatin = accessible regulatory DNA = likely functional. Output: probability between 0 and 1 via sigmoid activation.

**2. TF binding head** (50 outputs):
Predicts the binding probability for 50 different transcription factors simultaneously. This captures whether a variant disrupts a specific TF's binding site. Output: 50 probabilities between 0 and 1.

**3. Pathogenicity head** (1 output):
Combines all signals into a single pathogenicity score estimating the likelihood that this variant causes disease. Output: probability between 0 and 1.

**Why multi-task learning?** The three tasks share the same underlying sequence representations. Jointly training on all three:
- Forces the model to learn more general sequence features that support all tasks
- Provides more gradient signal during training (3× more loss signal)
- Improves generalization (regularization through task diversity)
- Mirrors how real regulatory variants affect multiple biological processes simultaneously

#### ModelEMA (Exponential Moving Average)

```python
class ModelEMA:
    # shadow weights = decay * shadow + (1 - decay) * current_weights
    decay = 0.999  # 99.9% old weights, 0.1% new weights
```

EMA maintains a slow-moving average of the model's weights. The intuition: training is noisy — gradient updates can be high-variance and cause the model to oscillate. The EMA weights represent the model's "average behavior" over recent history, which is typically more stable and generalizes better than the most recent checkpoint.

This technique is used in Enformer, DiffusionModel training, and many production genomics models.

#### In-Silico Mutagenesis (ISM)

ISM is the key interpretability tool:

```python
def in_silico_mutagenesis(self, sequence, center, window=20):
    # For every position in the window:
    #   For every possible base (A, T, C, G):
    #     Mutate that position
    #     Measure change in pathogenicity prediction
    #     Record the effect score
```

This produces a (4 × window_size) matrix of effect scores — a saliency map showing exactly which positions and which base changes the model predicts would be most functionally impactful. 

Biologically, this corresponds to **deep mutational scanning** — the experimental technique where researchers synthesize thousands of sequence variants and measure their effects in a cell assay. Our ISM provides a computational prediction of the same information at zero experimental cost.

#### Variant Effect Scoring

```python
def predict_variant_effect(self, ref_seq, alt_seq):
    ref_out = model(ref_seq)    # predictions for reference
    alt_out = model(alt_seq)    # predictions for alternate

    delta_pathogenicity = |alt_pathogenicity - ref_pathogenicity|
```

The delta score quantifies how much the variant changes the model's predictions. A large delta indicates the variant substantially disrupts (or creates) a functional element. This is directly analogous to how ClinVar pathogenicity scores are computed computationally.

### 5.3 Connection to Published Work

- **DeepSEA** (Zhou & Troyanskaya, 2015): First major deep learning model for variant effect prediction; pure CNN, 919 chromatin features
- **Basset** (Kelley et al., 2016): CNN predicting chromatin accessibility from sequence
- **Enformer** (Avsec et al., 2021): CNN + transformer predicting gene expression from 196kb windows; the current state-of-the-art
- **Sei** (Chen et al., 2022): 40 million parameter model trained on ENCODE data
- **AlphaFold for regulatory sequences**: The next frontier

Our model is positioned between DeepSEA (CNN-only) and Enformer (full CNN + transformer at scale).

---

## 6. How the Three Projects Connect

These three projects form a coherent research program covering the central dogma of molecular biology:

```
DNA SEQUENCE          →        RNA EXPRESSION         →       VARIANT EFFECTS
(Project 1)                    (Project 2)                    (Project 3)

Foundation model learns    scRNA-seq model learns        VEP model predicts
the language of DNA        which genes define             which variants disrupt
(k-mer grammar,            cell identity                  regulatory function
regulatory syntax)         (co-expression patterns,       (TF binding, chromatin,
                           TF→target networks)            pathogenicity)
```

They also demonstrate three different deep learning paradigms:

| Paradigm | Project | Example |
|---|---|---|
| Self-supervised pre-training | DNA Foundation Model | Learn from unlabeled genome sequence |
| Supervised multi-class classification | scRNA-seq Classifier | Learn from labeled cell type annotations |
| Multi-task regression/classification | Variant Effect Predictor | Learn from multiple experimental assays simultaneously |

---

## 7. Training Strategy Across All Projects

### 7.1 Optimizer: AdamW

All three projects use AdamW (Adam with decoupled weight decay). Adam maintains per-parameter adaptive learning rates (fast convergence), while weight decay regularizes by shrinking weights toward zero, preventing overfitting.

```python
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=1e-4,
    weight_decay=0.01,   # L2 regularization
    betas=(0.9, 0.999),  # momentum for gradient and gradient² EWA
    eps=1e-8,            # numerical stability
)
```

### 7.2 Learning Rate Scheduling

**Project 1 (OneCycleLR):** Learning rate increases linearly from 0 to max_lr during warmup (first 10% of training), then follows a cosine decay. The warmup prevents large gradient updates when random weights are initialized, which would destabilize early training.

**Project 2 (CosineAnnealingLR):** Smoothly decays learning rate following a cosine curve. Avoids the sharp drop of step decay, which can cause instability.

**Project 3 (ReduceLROnPlateau):** Halves the learning rate when validation loss stops improving. Adaptive to the actual training dynamics.

### 7.3 Gradient Clipping

```python
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
```

Clips the global gradient norm to 1.0 before each optimizer step. This prevents **exploding gradients** — a failure mode where very large gradients cause parameter updates so large the model diverges. Critical for transformer training, where attention weights can occasionally produce very large gradients.

### 7.4 Dropout

All three models use dropout during training (10-20%). Dropout randomly zeroes a fraction of activations at each layer, forcing the network to learn redundant representations. At inference time, dropout is disabled (by calling `model.eval()`). This is the most universal regularization technique in deep learning.

### 7.5 Mixed Precision Training

Project 1 supports automatic mixed precision (AMP):
```python
with torch.cuda.amp.autocast():
    loss = model.forward_mlm(...)
scaler.scale(loss).backward()
```

AMP uses 16-bit floating point for most operations (faster, less memory) and 32-bit only where numerical precision is critical. This allows larger batch sizes and faster training on modern GPUs with tensor cores.

---

## 8. How to Explain This to an Interviewer

### "Walk me through Project 1"

*"I built a BERT-style foundation model for DNA sequences from scratch in PyTorch. The core idea is: instead of treating DNA as just A, T, C, G characters, I tokenize it into overlapping 6-mers — there are 4,096 possible 6-mers, which gives a vocabulary comparable to BERT's 30,000 word tokens. I pre-train with masked language modeling: randomly mask 15% of k-mers and train the model to predict them from context. This forces the model to learn the statistical regularities of DNA — what patterns co-occur, what distinguishes promoters from intergenic regions. After pre-training on the full genome, I fine-tune the model for promoter classification by adding a linear head on the [CLS] token. This two-stage approach is much more data-efficient than training from scratch on labeled data.*

*The key architectural choices were Pre-LayerNorm for training stability, sinusoidal positional encoding for length generalization, and AdamW with learning rate warmup. This is directly inspired by DNABERT and Nucleotide Transformer, but I built it from scratch to demonstrate full architectural understanding."*

### "Why a CNN for scRNA-seq? That seems unusual."

*"The insight is that genes are not exchangeable — they're physically located on chromosomes, and genes that are spatially proximate on a chromosome are often co-regulated. They share enhancers, they're in the same topologically associating domain, they may be part of gene clusters like HOX. So if we order the gene expression vector by chromosomal position, adjacent values in that vector are biologically related — exactly the structure that 1D convolution is designed to exploit. The CNN detects local co-expression patterns, and then the transformer attention captures long-range regulatory relationships between different chromosomal regions. It's a hybrid architecture motivated by the specific biology of gene regulation."*

### "What's novel about your variant effect predictor?"

*"Three things. First, the relative position bias: standard transformers use absolute position encoding, but for genomics what matters is relative distance — an enhancer 200bp upstream of a TSS interacts differently than one 20kb upstream. I implemented T5-style learnable relative position biases that let the model learn genomic distance relationships from data. Second, multi-task learning across three different assays — chromatin accessibility, TF binding, and pathogenicity — which regularizes the shared sequence encoder and improves generalization. Third, in-silico mutagenesis: I can systematically mutate every position in a sequence window and measure the model's sensitivity, generating a saliency map that shows which bases are functionally critical. This bridges the model predictions to experimental deep mutational scanning results."*

---

## 9. Next Steps for Real Data Experiments

To convert these demonstration scripts into publication-quality experiments, here is the precise path:

### Project 1: Real data training

```bash
# Download human genome chr1 (start small)
wget https://ftp.ncbi.nlm.nih.gov/genomes/all/GCA/000/001/405/\
GCA_000001405.15_GRCh38/GCA_000001405.15_GRCh38_assembly_structure/\
Primary_Assembly/assembled_chromosomes/FASTA/chr1.fna.gz

# Download ENCODE promoter annotations for fine-tuning
# Use EPDnew: https://epd.expasy.org/epd/
```

Expected results after training on chr1 for 24 hours (A100 GPU):
- MLM perplexity < 5.0 (random = 4,096)
- Promoter classification AUROC > 0.90

### Project 2: PBMC 3k benchmark

```python
import scanpy as sc
adata = sc.datasets.pbmc3k()
sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata)
sc.pp.highly_variable_genes(adata, n_top_genes=2000)
# Expected accuracy: > 92% with 5-fold cross-validation
```

### Project 3: ClinVar benchmark

```bash
# Download ClinVar VCF with pathogenicity labels
wget https://ftp.ncbi.nlm.nih.gov/pub/clinvar/vcf_GRCh38/clinvar.vcf.gz

# Download ENCODE ATAC-seq peaks for chromatin labels
# Use hg38 ENCODE files from: https://www.encodeproject.org/

# Expected AUROC on held-out ClinVar variants: > 0.85
```

---

## 10. References

1. **Vaswani, A., et al.** (2017). Attention Is All You Need. *NeurIPS 30*. — The original Transformer paper; the foundation of all three models.

2. **Devlin, J., et al.** (2018). BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding. *NAACL*. — The MLM pre-training paradigm used in Project 1.

3. **Ji, Y., et al.** (2021). DNABERT: pre-trained Bidirectional Encoder Representations from Transformers model for DNA-language in genome. *Bioinformatics*, 37(15). — Direct inspiration for Project 1.

4. **Dalla-Torre, H., et al.** (2023). The Nucleotide Transformer: Building and Evaluating Robust Foundation Models for Human Genomics. *bioRxiv*. — Large-scale version of Project 1's approach.

5. **Yang, F., et al.** (2022). scBERT as a large-scale pretrained deep language model for cell type annotation of single-cell RNA-seq data. *Nature Machine Intelligence*, 4, 852–866. — Direct inspiration for Project 2.

6. **Theodoris, C.V., et al.** (2023). Transfer learning enables predictions in network biology. *Nature*, 618, 616–624. — Geneformer: pre-trained transformer for single-cell biology.

7. **Zhou, J., & Troyanskaya, O.G.** (2015). Predicting effects of noncoding variants with deep sequence-based neural networks. *Nature Methods*, 12, 931–934. — DeepSEA: foundation of Project 3.

8. **Avsec, Ž., et al.** (2021). Effective gene expression prediction from sequence by integrating long-range interactions. *Nature Methods*, 18, 1196–1203. — Enformer: state-of-the-art variant effect prediction; architectural inspiration for Project 3.

9. **Lin, T., et al.** (2017). Focal Loss for Dense Object Detection. *ICCV*. — Focal loss implementation in Project 2.

10. **Loshchilov, I., & Hutter, F.** (2017). Decoupled Weight Decay Regularization. *ICLR 2019*. — AdamW optimizer used across all three projects.

---

*Md Tariqul Islam · Northeastern University BINF6310 · [mtariqi.github.io](https://mtariqi.github.io) · [github.com/mtariqi](https://github.com/mtariqi)*
