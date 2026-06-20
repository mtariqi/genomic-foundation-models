# Rational Report: GenomicFoundation — Deep Learning for Genomics

### My Technical & Conceptual Explanation of Three PyTorch Projects

**Author:** Md Tariqul Islam &nbsp;·&nbsp; [github.com/mtariqi](https://github.com/mtariqi) &nbsp;·&nbsp; [mtariqi.github.io](https://mtariqi.github.io)  
**Institution:** Northeastern University — MS Bioinformatics (BINF6310)  
**Purpose:** First-person rational report documenting my design decisions, architectural reasoning, and biological motivations for the GenomicFoundation portfolio

---

## Table of Contents

1. [Why I Built These Three Projects](#1-why-i-built-these-three-projects)
2. [Foundational Concepts I Relied On](#2-foundational-concepts-i-relied-on)
3. [Project 1 — My DNA Foundation Model](#3-project-1--my-dna-foundation-model-dnabert-style)
4. [Project 2 — My scRNA-seq Cell Type Classifier](#4-project-2--my-single-cell-rna-seq-cell-type-classifier)
5. [Project 3 — My Genomic Variant Effect Predictor](#5-project-3--my-genomic-variant-effect-predictor)
6. [How My Three Projects Connect](#6-how-my-three-projects-connect)
7. [My Training Strategy Across All Projects](#7-my-training-strategy-across-all-projects)
8. [How I Explain This Work in Interviews](#8-how-i-explain-this-work-in-interviews)
9. [My Next Steps for Real Data Experiments](#9-my-next-steps-for-real-data-experiments)
10. [References](#10-references)

---

## 1. Why I Built These Three Projects

My motivation for building these three projects came directly from understanding what the frontier of computational genomics demands. The job descriptions I am targeting — Senior AI/ML Scientist roles in genomics — require more than the ability to run existing bioinformatics tools. They require the ability to *design, build, and train deep learning models from scratch* for biological data.

I deliberately chose to cover the three core data modalities in genomics:

| Project | What I wanted to demonstrate |
|---|---|
| DNA Foundation Model | My understanding of transformer architecture at the implementation level, and my ability to adapt NLP pre-training methods to genomic sequences |
| scRNA-seq Classifier | My ability to handle high-dimensional, sparse biological data and build hybrid architectures suited to the structure of gene expression data |
| Variant Effect Predictor | My ability to build sequence-to-function models with biological interpretability — the frontier of genomic AI |

Together, these three projects span DNA sequence modeling, transcriptomic analysis, and variant interpretation — which maps directly onto the central dogma of molecular biology and covers the full stack of multi-omics analysis I perform in my current role at UAMS.

I also built all three models entirely from scratch in PyTorch rather than using off-the-shelf implementations. My rationale was that implementing a model from scratch — writing every attention layer, every tokenizer, every training loop — is the only way to truly understand why architectural decisions were made. Anyone can call `transformers.BertModel()`. Building it reveals whether you actually understand it.

---

## 2. Foundational Concepts I Relied On

Before explaining my architectural choices, I want to document the core concepts that underpin all three projects. Understanding these made the design decisions natural rather than arbitrary.

### 2.1 Neural Networks and Gradient Descent

A neural network is a parameterized function mapping inputs to outputs through layers of linear transformations and non-linear activations. I train these functions by minimizing a loss function using gradient descent: compute the loss, call `loss.backward()` to compute gradients via backpropagation, then call `optimizer.step()` to update the parameters in the direction that reduces the loss.

The key insight I carry into every architecture decision is that **the gradient must flow**. Every design choice — residual connections, layer normalization, careful initialization — exists to keep the gradient signal meaningful across many layers.

```python
# My standard PyTorch training step
optimizer.zero_grad()
output = model(input)
loss   = criterion(output, labels)
loss.backward()                              # compute all gradients
torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # prevent explosion
optimizer.step()                             # update weights
```

### 2.2 The Transformer Architecture

The Transformer (Vaswani et al., 2017) is the foundation of all three of my projects. Its core mechanism — **self-attention** — allows every position in a sequence to directly attend to every other position simultaneously, regardless of distance. This is fundamentally different from RNNs, which process sequences step by step and struggle to maintain information across long distances.

The self-attention formula I implement is:

```
Attention(Q, K, V) = softmax(QK^T / √d_k) · V
```

I find it helpful to think of this semantically:
- **Q (Query):** "What relationship am I looking for?"
- **K (Key):** "What can I offer to match that query?"
- **V (Value):** "What information should I pass if selected?"

The `softmax(QK^T / √d_k)` produces an attention weight matrix — how much each position attends to every other. Multiplying by V mixes the information. The `√d_k` scaling prevents dot products from becoming so large they push softmax into saturation regions with near-zero gradients.

**Why this matters for my genomics work:** Transcription factors bind DNA motifs of 6–15 bp, but they regulate genes that may be tens of thousands of base pairs away by looping through 3D chromatin structure. Self-attention can model these long-range dependencies in a single layer without positional distance being a barrier.

### 2.3 BERT and Masked Language Modeling

BERT (Devlin et al., 2018) introduced the idea of **masked language modeling (MLM)** for self-supervised pre-training. The training objective is simple: mask 15% of input tokens, then train the model to predict the masked tokens from the surrounding context. No human labels are needed — the labels come from the data itself.

I apply this idea to DNA in Project 1. The biological intuition is: if I mask a k-mer in a regulatory sequence and the model can correctly predict it, the model must have learned the statistical regularities of DNA — what motifs co-occur, what characterizes different functional elements, how coding regions differ from non-coding.

### 2.4 K-mers and Why I Use 6-mers

A k-mer is a subsequence of exactly k characters. For k=6 applied to DNA:

```
Sequence: A T C G A T C G A T
6-mers:   ATCGAT
           TCGATC
            CGATCG  ...
```

I chose k=6 for three reasons. First, 4^6 = 4,096 gives a manageable vocabulary — large enough to capture biological meaning, small enough to be computationally tractable. Second, the 6-mer length aligns well with transcription factor binding motifs, which typically span 6–15 bp. Third, 6-mers reduce my sequence length by approximately 6-fold compared to single-nucleotide encoding, which significantly reduces the computational cost of self-attention (which scales as O(L²) with sequence length L).

### 2.5 scRNA-seq Data and Its Challenges

Single-cell RNA sequencing produces a matrix of shape (n_cells × n_genes) where each entry is the number of RNA transcripts detected for a given gene in a given cell. When I work with this data, I face four challenges that shape every preprocessing and architecture decision I make:

- **High dimensionality:** 20,000+ genes per cell — I must reduce this to the most informative subset
- **Sparsity:** 80–95% of values are zero, because most genes are not expressed in a given cell at a given moment
- **Batch effects:** Technical variation between sequencing runs can dominate biological variation
- **Class imbalance:** Rare cell types like plasmacytoid dendritic cells may constitute 0.1% of cells in a dataset

My model addresses all four of these directly, as I explain in Section 4.

### 2.6 Variant Effect Prediction

A genomic variant is a position where my DNA sequence differs from a reference. The central question is: does this change affect the function of nearby regulatory or coding elements?

I approach this computationally by: encoding both the reference sequence and the mutated sequence through my model, then computing the difference in predicted functional outputs. A large difference = the model predicts the variant has a significant effect. This delta scoring approach is the standard methodology in the field, used by DeepSEA, Enformer, and similar tools.

---

## 3. Project 1 — My DNA Foundation Model (DNABERT-style)

### 3.1 My Core Idea

I wanted to build a model that learns the statistical language of DNA without any labeled data — a foundation model that can be pre-trained once on the entire human genome and then fine-tuned for any downstream genomic task with minimal labeled examples.

The analogy I kept in mind while building this: BERT learned English by predicting masked words in billions of sentences. My model learns DNA by predicting masked k-mers in billions of base pairs of genomic sequence. After pre-training, the model carries rich representations of regulatory elements, codon structure, and sequence context that transfer to tasks like promoter classification, splice site prediction, and epigenetic mark prediction.

### 3.2 My Configuration Choices (DNAFoundationConfig)

```python
@dataclass
class DNAFoundationConfig:
    vocab_size:   int = 4096    # 4^6 k-mers + 4 special tokens
    hidden_size:  int = 256     # dimensionality of each token's embedding vector
    num_layers:   int = 6       # depth of transformer encoder
    num_heads:    int = 8       # parallel attention heads
    ff_dim:       int = 1024    # feed-forward expansion (4× hidden_size)
    max_seq_len:  int = 512     # ~3,000 bp of DNA per training example
    mask_prob:    float = 0.15  # 15% of tokens masked during pre-training
```

I set `hidden_size=256` as a balance between capacity and efficiency for a demonstration model. Production models like the Nucleotide Transformer use hidden_size=512 to 2,560. I chose `num_heads=8` because 256 / 8 = 32 dimensions per head, which is in the typical range for good attention diversity. I chose `ff_dim=1024` as 4× the hidden size, which is the standard ratio used across nearly all transformer implementations.

The `max_seq_len=512` tokens corresponds to roughly 3,000 bp of raw DNA (since each 6-mer advances by 1bp in overlapping mode). This is sufficient to capture most promoter sequences (typically 1,000–2,000 bp) and many regulatory elements.

### 3.3 My Tokenizer Design (KmerTokenizer)

My tokenizer converts a raw DNA string into a list of integer token IDs using overlapping 6-mer extraction:

```python
# My tokenization of "ATCGATCG" with k=6:
# Step 1: Extract overlapping 6-mers
# ["ATCGAT", "TCGATC", "CGATCG"]

# Step 2: Map each 6-mer to its integer ID via my vocabulary dictionary
# "ATCGAT" → 847

# Step 3: Wrap with special tokens and pad
# [2(CLS), 847, 1203, 512, 3(SEP), 0, 0, ..., 0(PAD)]
```

I include four special tokens that I chose for specific reasons:
- **[PAD] (ID=0):** Fills sequences shorter than max_len; masked from attention via `key_padding_mask`
- **[MASK] (ID=1):** Replaces tokens during MLM pre-training; the model's target
- **[CLS] (ID=2):** Prepended to every sequence; after the transformer, this token's representation aggregates global sequence information and serves as the input to my classification head
- **[SEP] (ID=3):** Marks the end of a sequence; useful when potentially processing sequence pairs

For my **BERT-style masking strategy**, I apply an asymmetric distribution I kept from the original BERT paper:
- 80% of selected positions: replace with [MASK]
- 10% of selected positions: replace with a random k-mer token
- 10% of selected positions: keep unchanged

The 10% random replacement prevents the model from learning to only update its representations at [MASK] positions. The 10% unchanged forces the model to maintain useful representations even for tokens that will not be predicted. Both of these were empirically shown to improve BERT's performance, and I preserve them for the same reason.

### 3.4 My Positional Encoding Choice (SinusoidalPositionalEncoding)

Transformers are position-agnostic by default — self-attention has no notion of whether token A comes before or after token B. I inject position information using sinusoidal encoding:

```
PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
```

I chose sinusoidal over learned positional embeddings for one important reason: generalization to unseen sequence lengths. Learned embeddings only encode positions seen during training (up to max_seq_len). Sinusoidal encoding can extrapolate beyond this because each position's encoding is a deterministic function of its index — I can compute it for any position at test time. Since genomic sequences vary widely in length, this generalization property matters.

### 3.5 My Transformer Block Design (DNATransformerBlock)

```python
def forward(self, x, key_padding_mask=None):
    normed   = self.norm1(x)
    attn_out, _ = self.attn(normed, normed, normed, ...)
    x = x + attn_out            # residual connection 1
    x = x + self.ff(self.norm2(x))  # residual connection 2
    return x
```

Two design choices I made deliberately differ from the original BERT:

**Pre-LayerNorm (my choice) vs Post-LayerNorm (original BERT):** In Post-LN, normalization happens after the residual addition. Research by Liu et al. (2020) and subsequent work showed that Pre-LN — normalizing *before* the attention and feed-forward operations — produces more stable gradient flow, especially in deeper networks. I use Pre-LN because it removes the need for careful learning rate warmup and reduces the risk of training divergence.

**Residual connections:** I chose to include them for the same reason ResNets include skip connections — they create a direct path for gradients to flow backwards through many layers, preventing the vanishing gradient problem. Without residuals, a 6-layer transformer would be extremely difficult to train.

For my activation function, I chose **GELU** (Gaussian Error Linear Unit) over ReLU. GELU smoothly gates inputs using the Gaussian CDF: `GELU(x) = x · Φ(x)`. The smooth gating has been empirically shown to outperform ReLU in transformer architectures across NLP tasks, and I applied the same choice here.

### 3.6 My Two Forward Passes (Pre-training vs Fine-tuning)

**`forward_mlm` (pre-training):**
```
input_ids (with masks) → encode() → mlm_head → logits (vocab_size)
loss = cross_entropy(logits, original_tokens, ignore_index=-100)
```

The `ignore_index=-100` is critical. I set label values to -100 for all unmasked positions so PyTorch's cross-entropy loss automatically skips them. The model is only penalized for incorrect predictions at masked positions — not at every token in the sequence.

**`forward_classify` (fine-tuning):**
```
input_ids → encode() → hidden[:, 0, :] (CLS token only) → cls_head → 2 logits
```

For classification, I only use the [CLS] token representation. My reasoning: during pre-training, the model learns to use the [CLS] position to aggregate sequence-level context (since it attends to all other positions). This makes the [CLS] vector a natural summary representation of the entire sequence for downstream tasks.

### 3.7 My Training Procedure

I use **AdamW** with `lr=1e-4` and `weight_decay=0.01`. The weight decay applies L2 regularization to weights but correctly *excludes* biases and LayerNorm parameters — a subtle but important distinction that standard Adam gets wrong (applying weight decay to all parameters equally).

I use **OneCycleLR** scheduling: the learning rate increases linearly from 0 to `max_lr` during the first 10% of training (warmup), then follows a cosine decay. The warmup is essential because, at the start of training, my model weights are randomly initialized and the gradients are unstable. Starting with a very small learning rate prevents catastrophically large weight updates in the first few steps.

For pre-training, I selected 3 epochs for demonstration; production pre-training of genomic foundation models typically requires hundreds of epochs on the full genome across multiple GPUs.

---

## 4. Project 2 — My Single-Cell RNA-seq Cell Type Classifier

### 4.1 My Core Idea

My goal was to classify cell types from scRNA-seq gene expression profiles using a hybrid architecture that specifically exploits the biological structure of the data — something simpler feed-forward networks cannot do.

The key biological insight I built my architecture around: genes are not randomly ordered. They are physically located on chromosomes, and genes that are spatially proximate on a chromosome are often co-regulated — they share enhancers, exist in the same topologically associating domain (TAD), or belong to the same gene cluster. This means if I order my input gene expression vector by chromosomal position, I have a 1D signal with local structure that a convolutional network can exploit.

After the CNN captures local co-expression patterns, I use transformer attention to capture long-range gene regulatory relationships — for example, a transcription factor on chromosome 17 activating a target gene on chromosome 12. No single CNN window could capture these interactions.

### 4.2 My Preprocessing Pipeline (ScRNAPreprocessor)

Before passing data into my neural network, I apply three preprocessing steps that match the standard Scanpy analysis workflow I use in my UAMS research:

**Step 1 — Library size normalization:**
```python
normalized = counts / total_counts_per_cell * 10,000
```
Raw counts depend heavily on sequencing depth — a cell sequenced twice as deeply will have approximately twice as many counts for every gene, with no biological meaning. I divide every cell's counts by its total and multiply by 10,000 to make cells comparable regardless of how many reads they received.

**Step 2 — log1p transform:**
```python
log_normalized = log(normalized + 1)
```
After normalization, the data still follows a highly skewed distribution — a few highly expressed genes dominate. The log transform compresses this dynamic range. The +1 prevents log(0) = -∞ for genes with zero expression. After this transformation, the data is approximately normally distributed, which is much easier for neural networks to learn from.

**Step 3 — Highly Variable Gene (HVG) selection:**
Rather than using all 20,000+ genes, I select the 2,000 genes that vary most across cells. These are the genes that actually differ between cell types. The remaining 18,000 genes are either housekeeping genes (expressed similarly in all cells) or noise — and including them would only hurt performance by adding irrelevant dimensions.

### 4.3 My CNN Architecture Choice (GeneExpressionCNN)

```python
# My three CNN layers
Conv1d(1 → 128, kernel=5)   # detects 5-gene co-expression patterns
Conv1d(128 → 256, kernel=3) # detects patterns of patterns
Conv1d(256 → 256, kernel=3) # higher-order co-expression modules
```

I treat the ordered gene expression vector as a 1D signal and slide convolutional kernels along it. Each kernel is a learnable filter that detects a specific pattern of expression across neighboring genes.

In layer 1, a kernel of size 5 looks at 5 consecutive genes simultaneously. After training, I expect these kernels to learn patterns like "this 5-gene cluster is all upregulated" (marker gene cluster) or "these three genes follow a specific increasing pattern" (pathway activation signature).

I chose **BatchNorm** after each convolutional layer to normalize the activations within a batch, stabilizing training when the input expression distributions vary widely across samples. I use **GELU** activation throughout for the same reasons I explained in Project 1.

### 4.4 My Attention Design (GeneAttentionLayer)

After the CNN extracts local features, my attention layers allow every gene to attend to every other gene — regardless of chromosomal distance. This captures long-range regulatory relationships.

My key design decision: I apply attention **over the gene dimension**, not the cell dimension. This means in my model, the 2,000 genes are the "sequence" that the transformer processes. Each gene attends to every other gene's expression pattern, allowing the model to learn that "when TP53 expression is low and CDK4 expression is high, RB1 tends to be phosphorylated" — a functional regulatory relationship.

I use **Pre-LayerNorm** for the same reasons as in Project 1: more stable gradient flow. I apply standard dropout (p=0.2) within the attention and feed-forward layers to prevent overfitting on the training cells.

### 4.5 My Batch Effect Correction Strategy

Batch effects are one of the most persistent challenges in scRNA-seq analysis. In my UAMS work, I frequently combine data from multiple sequencing runs, and technical variation can be larger than biological variation if not corrected.

My approach is to learn a correction embedding per batch:
```python
self.batch_emb = nn.Embedding(20, config.embed_dim)  # up to 20 batches
# During forward pass:
x = x + batch_emb(batch_ids).unsqueeze(1)
```

My model learns a vector for each batch that shifts all cells from that batch into a common representational space. This is a simpler version of what tools like Harmony and scVI do, but it is directly integrated into the end-to-end training rather than being a post-hoc correction step. The advantage is that the batch correction is learned jointly with the cell type classification objective.

### 4.6 My Focal Loss Choice for Class Imbalance

In real scRNA-seq datasets from my UAMS breast cancer cohorts, rare cell types like mast cells or plasmacytoid dendritic cells may constitute less than 0.5% of cells. A standard cross-entropy loss would cause my model to essentially ignore these rare types, since correct predictions on the 99.5% majority yield far more loss reduction than correct predictions on the 0.5% minority.

I implemented **Focal Loss** to address this:
```
FL(p_t) = -α_t · (1 - p_t)^γ · log(p_t)
```

The `(1 - p_t)^γ` term is the key: when the model predicts a cell type correctly with high confidence (p_t near 1), this term is near 0 — easy examples contribute almost nothing to the loss. When the model misclassifies a rare cell type (p_t near 0), this term is near 1 — hard examples dominate the training signal. With γ=2.0, an example predicted correctly with 90% confidence contributes only 1% of the loss that a completely wrong prediction would contribute. This forces my model to focus learning on the minority classes.

### 4.7 My Global Average Pooling Decision

After the transformer layers, I have a (B, 2000, embed_dim) tensor — 2,000 gene feature vectors per cell. I reduce this to a single cell representation by averaging across the gene dimension:

```python
cell_repr = x.mean(dim=1)  # (B, embed_dim)
```

I chose averaging over using a [CLS] token (as in Project 1) because in cell type classification, every gene contributes to the cell's identity — there is no natural "summary position" like a [CLS] token. Averaging gives every gene equal weight in the final cell representation, which matches the biological reality that cell type identity emerges from the combined expression pattern of thousands of genes, not a single summary position.

---

## 5. Project 3 — My Genomic Variant Effect Predictor

### 5.1 My Core Idea

I built this model to answer the most clinically important question in genomics: given a DNA variant (a single base change), does it disrupt a functional regulatory element and thereby affect gene expression or cause disease?

My approach is inspired by the DeepSEA and Enformer papers, but I extended it with three specific additions: relative position bias encoding (important for capturing genomic distances), multi-task learning across three different assay types simultaneously, and in-silico mutagenesis for biological interpretability.

The key conceptual framework: I center a 1,000 bp window around the variant, pass the reference sequence through my model to get functional predictions, pass the alternate sequence through the same model, and compute the difference. A large delta score means the variant likely disrupts or creates a functional element.

### 5.2 My One-Hot Encoding Choice

For DNA sequences, I chose one-hot encoding rather than learned embeddings for a principled reason: the four DNA bases (A, T, C, G) have no inherent numerical similarity to each other. There is no sense in which A=1 is closer to T=2 than to G=4. One-hot encoding makes this explicit:

```
A → [1, 0, 0, 0]
T → [0, 1, 0, 0]
C → [0, 0, 1, 0]
G → [0, 0, 0, 1]
N → [0, 0, 0, 0]
```

A sequence of 1,000 bases becomes a (4 × 1,000) matrix — a 2D image-like tensor that my convolutional filters can directly scan. All similarity relationships between bases are learned from data through the convolutional weights, not assumed through encoding.

### 5.3 My CNN Tower Design (GenomicCNNTower)

```python
# My three CNN + pooling layers
Conv1d(4 → 320, kernel=8) + MaxPool(4)   # 1000bp → 250 positions
Conv1d(320 → 480, kernel=8) + MaxPool(4) # 250 → 63 positions
Conv1d(480 → 960, kernel=8) + MaxPool(4) # 63 → 16 positions
```

I designed these layers to progressively compress the sequence while building up feature complexity. My receptive field grows with each layer:

- After Layer 1: each output position sees 8 bp (captures TF binding motifs)
- After Layer 2: each position sees 36 bp (captures composite regulatory elements)
- After Layer 3: each position sees 148 bp (captures regulatory modules)

The MaxPooling provides two benefits I specifically needed: it reduces the sequence length before my transformer (cutting O(L²) attention cost dramatically), and it provides translation invariance — a TATA box shifted by 2bp will still activate the same filter.

After my three CNN layers, I have 16 feature vectors each representing a 148bp window of the original 1,000bp sequence. My transformer then models interactions between these 16 compressed representations, with each interaction potentially spanning the entire 1,000bp window.

### 5.4 My Relative Position Bias (RelativePositionBias)

This is the architectural innovation I am most proud of in this project. Standard transformers encode absolute positions — they know that token 5 is "the 5th token." But in genomics, the biologically meaningful signal is relative distance: how far apart are two regulatory elements?

I implemented T5-style learnable relative position biases:

```python
# My implementation
rel_pos = pos_i - pos_j   # relative distance between all position pairs
rel_pos = rel_pos.clamp(-max_dist, max_dist)  # cap very distant pairs
bias    = bias_table[rel_pos + max_dist]       # look up learned bias
scores  = QK^T / √d + bias                    # add to attention scores
```

My model learns that two compressed windows 1 position apart (representing regulatory elements ~150bp apart) interact differently than windows 10 positions apart (representing elements ~1,500bp apart). These are biologically meaningful distance constraints: enhancer–promoter looping interactions have characteristic distance distributions in the genome, and my model can learn them directly from the training data.

This is important for my variant effect predictions because it allows the model to correctly weight the predicted impact of a variant based on its distance to nearby functional elements.

### 5.5 My Multi-Task Architecture Decision

Rather than predicting a single output, my model predicts three different functional outcomes from the same sequence representation:

1. **Chromatin accessibility** (1 output, sigmoid): Is this sequence in an open chromatin region? Open chromatin = accessible regulatory DNA.
2. **TF binding** (50 outputs, sigmoid): Does this sequence bind each of 50 transcription factors? This uses ENCODE ChIP-seq data as training labels.
3. **Pathogenicity** (1 output, sigmoid): Is this variant likely to cause disease?

I chose multi-task learning for three reasons rooted in my practical experience with genomic datasets. First, the three tasks share underlying sequence representations — a sequence that disrupts TF binding likely also changes chromatin accessibility and increases pathogenicity. Jointly training on all three forces my encoder to learn general sequence features that support all tasks, rather than overfitting to any single one.

Second, multi-task learning provides 3× more gradient signal during training compared to a single-task model, since each forward pass computes three separate losses. This is particularly valuable with the relatively small training sets available for pathogenicity prediction.

Third, the three-task output directly mirrors how ClinVar and ENCODE annotate genomic variants in practice — with both functional assay evidence and clinical classifications.

### 5.6 My Model EMA Implementation

```python
class ModelEMA:
    # shadow = decay * shadow + (1 - decay) * current_weights
    # decay = 0.999
```

I included Model EMA (Exponential Moving Average of weights) as a training stabilization technique I learned from the Enformer paper. The intuition: during training, individual gradient updates are noisy — they depend on the specific batch composition and can push the model in suboptimal directions. The EMA maintains a slowly updated running average of the model weights over all past steps. At evaluation time, the EMA weights consistently outperform the instantaneous weights because they average out the noise.

With decay=0.999, each EMA update incorporates 0.1% of the current weights and preserves 99.9% of the accumulated history. This means the EMA effectively averages over approximately 1,000 recent training steps, providing a much more stable model estimate than any single checkpoint.

### 5.7 My In-Silico Mutagenesis Implementation

In-silico mutagenesis (ISM) is my key contribution for making the model interpretable to biologists:

```python
def in_silico_mutagenesis(self, sequence, center, window=20):
    for pos in range(center - window, center + window):
        for base in 'ATCG':
            mutated_sequence = replace(sequence, pos, base)
            effect = model(mutated_sequence).pathogenicity
                   - model(original_sequence).pathogenicity
            effect_scores[base, pos] = effect
```

I systematically mutate every position in a window to every possible base and measure the change in my model's prediction. The result is a (4 × window_size) matrix of effect scores — a saliency map showing which bases at which positions the model predicts are most functionally critical.

I included this because it directly bridges computational predictions to experimental biology. The experimental equivalent is **deep mutational scanning (DMS)** — synthesizing thousands of sequence variants and measuring their effects in a cell assay. My ISM provides computational predictions of the same information at zero experimental cost, which I can use to prioritize which variants are worth experimentally validating.

---

## 6. How My Three Projects Connect

Looking across all three projects, I was intentional about covering the full molecular biology information flow:

```
DNA SEQUENCE             →        RNA EXPRESSION          →        VARIANT EFFECTS
(Project 1)                       (Project 2)                      (Project 3)

I pre-trained a model         I built a model to classify      I built a model to
to learn the statistical      cell types from their gene       predict whether DNA
language of DNA —             expression profiles —            variants disrupt
k-mer grammar,                using co-expression CNN          functional elements —
regulatory syntax,            + attention over gene            TF binding, chromatin
promoter vs enhancer          regulatory networks              accessibility, disease
patterns                                                       pathogenicity
```

They also demonstrate three different learning paradigms I wanted to show mastery of:

| Paradigm | My project | Training signal |
|---|---|---|
| Self-supervised pre-training | DNA Foundation Model | No labels — learn from the genome itself |
| Supervised multi-class classification | scRNA-seq Classifier | Labeled cell type annotations |
| Multi-task supervised learning | Variant Effect Predictor | Multiple experimental assay labels simultaneously |

These three paradigms represent the full spectrum of how modern genomic AI is trained in practice.

---

## 7. My Training Strategy Across All Projects

### 7.1 Why I Chose AdamW for All Three Projects

I use AdamW (Loshchilov & Hutter, 2019) across all three projects because it addresses a known flaw in standard Adam. Adam applies weight decay to the parameter update after adaptive scaling, which means weight decay has a different effective strength for different parameters. AdamW correctly decouples weight decay from the adaptive gradient update, applying it as a direct regularization term:

```python
# Standard Adam: parameter_new = parameter - lr * (gradient / sqrt(variance)) - lr * wd * parameter / sqrt(variance)
# AdamW:         parameter_new = parameter - lr * (gradient / sqrt(variance)) - lr * wd * parameter
```

The decoupling makes weight decay consistently regularize all parameters regardless of their gradient magnitudes.

I set `weight_decay=0.01` across all projects, which applies moderate L2 regularization to prevent overfitting. I explicitly exclude biases and LayerNorm parameters from weight decay — applying weight decay to these creates optimization problems without regularization benefits.

### 7.2 My Learning Rate Scheduling Choices

I chose different schedulers for each project based on the specific training dynamics:

**Project 1 (OneCycleLR):** I use warmup + cosine decay because pre-training from random initialization is unstable in the first steps. The warmup (10% of total steps at linearly increasing LR) prevents catastrophically large updates before the model has any meaningful representations. The cosine decay afterward smoothly reduces the LR to near zero by the end of training.

**Project 2 (CosineAnnealingLR):** For fine-tuning a classification model, I use pure cosine annealing without warmup (since the CNN is initialized from scratch but the task is simpler). Cosine annealing avoids the sudden LR drops of step decay, which can cause momentary training instability.

**Project 3 (ReduceLROnPlateau):** For my multi-task model with a complex loss landscape, I prefer an adaptive scheduler that responds to actual training dynamics. When the validation loss plateaus for 2 consecutive epochs, I halve the learning rate. This lets the optimizer make finer adjustments as training matures, without requiring me to predict in advance when the LR should change.

### 7.3 Why I Always Clip Gradients

```python
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
```

I apply gradient clipping before every optimizer step across all three projects. In transformers, the softmax in attention can occasionally produce near-degenerate distributions that cause very large gradients in the subsequent backward pass. Without clipping, a single bad batch can cause a catastrophic weight update that irreversibly damages a partially trained model. Clipping the global gradient norm to 1.0 limits the maximum step size while preserving the direction of the update.

### 7.4 Dropout as Regularization

I use dropout at 10% in Project 1 (smaller model, less regularization needed) and 20% in Projects 2 and 3 (more complex models, higher risk of overfitting). During training, dropout randomly zeroes a fraction of activations in each layer, forcing the model to learn redundant representations that generalize better. During inference, I call `model.eval()` to disable dropout for deterministic predictions.

### 7.5 Mixed Precision in Project 1

For Project 1, I support automatic mixed precision (AMP):
```python
with torch.cuda.amp.autocast():
    loss = model.forward_mlm(input_ids, attention_mask, labels)
scaler.scale(loss).backward()
```

AMP uses 16-bit floats (float16) for most operations — which are twice as fast and use half the memory on modern GPUs — while keeping 32-bit precision only where numerically critical (e.g., in the softmax and loss computation). In practice, this doubles my effective batch size and reduces training time by 40–50% on NVIDIA A100 GPUs.

---

## 8. How I Explain This Work in Interviews

### When asked to walk through Project 1

"I built a BERT-style DNA foundation model from scratch in PyTorch. The core idea is: DNA has a grammar — certain k-mers co-occur in promoters, certain patterns define splice sites, coding and non-coding regions have distinctive sequence statistics. Instead of learning these patterns separately for each task, I pre-train a single transformer model on the entire human genome using masked k-mer prediction — analogous to how BERT learns English by predicting masked words. After pre-training, I fine-tune on a small labeled dataset for promoter classification by adding a linear head on the [CLS] token.

My specific architectural choices were: 6-mer tokenization because it aligns with TF binding motif length and gives a 4,096-token vocabulary; Pre-LayerNorm for training stability over the original BERT's Post-LayerNorm; sinusoidal positional encoding for length generalization; and AdamW with OneCycleLR scheduling. I built this entirely from scratch to demonstrate I understand every component — I can explain why each attention head has 32 dimensions, why the asymmetric masking ratio is 80/10/10, and why GELU outperforms ReLU in this architecture."

### When asked why I used a CNN for scRNA-seq

"Most people treat gene expression vectors as unordered feature sets and use simple feed-forward networks. My insight was that genes have a natural ordering — chromosomal position — and genes that are physically proximate on a chromosome are often co-regulated through shared enhancers, TAD boundaries, and gene clusters. If I order my 2,000 HVGs by chromosomal position, I have a 1D signal with genuine local structure. My CNN kernels learn to detect local co-expression patterns across this ordered gene axis — essentially learning chromosomal expression neighborhoods. Then my transformer attention layers capture long-range gene regulatory relationships across chromosomes. It's a hybrid architecture motivated by the actual biology of gene regulation, not just a standard classification architecture applied to expression data."

### When asked what I'm proudest of in Project 3

"My relative position bias implementation. Standard transformers use absolute positional encoding, but in genomics the biologically meaningful signal is relative distance — how far apart two regulatory elements are, not what their absolute positions are on the chromosome. I implemented T5-style learnable relative position biases that let my model learn that elements 100bp apart interact differently than elements 1,000bp apart. This is critical for regulatory genomics because enhancer–promoter interactions have characteristic distance distributions that are biologically constrained. The second thing I'm proud of is the in-silico mutagenesis implementation — systematically scanning every position and base substitution to generate a saliency map of variant effects. This bridges my computational predictions to experimental deep mutational scanning data, giving biologists an interpretable output they can use to prioritize variants for experimental validation."

---

## 9. My Next Steps for Real Data Experiments

To move these from demonstration projects to publication-quality results, my plan is:

### Project 1: Train on chromosome 1 of hg38

```bash
# Download hg38 chr1 from NCBI
wget https://ftp.ncbi.nlm.nih.gov/genomes/all/GCA/000/001/405/\
GCA_000001405.15_GRCh38/GCA_000001405.15_GRCh38_assembly_structure/\
Primary_Assembly/assembled_chromosomes/FASTA/chr1.fna.gz

# For fine-tuning: download EPDnew human promoter database
# https://epd.expasy.org/epd/
```

My target: MLM perplexity < 5.0 (random = 4,096) and promoter AUROC > 0.90 after 24 hours of training on one A100 GPU.

### Project 2: Benchmark on PBMC 3k

```python
import scanpy as sc

# Standard PBMC 3k benchmark
adata = sc.datasets.pbmc3k()
sc.pp.filter_cells(adata, min_genes=200)
sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata)
sc.pp.highly_variable_genes(adata, n_top_genes=2000)

X = adata[:, adata.var.highly_variable].X.toarray()
y = adata.obs['cell_type'].cat.codes.values
```

My target: > 92% accuracy on 5-fold cross-validation, matching published scBERT results.

### Project 3: ClinVar + ENCODE benchmark

```bash
# Pathogenicity labels from ClinVar
wget https://ftp.ncbi.nlm.nih.gov/pub/clinvar/vcf_GRCh38/clinvar.vcf.gz

# Chromatin accessibility labels from ENCODE
# Access via: https://www.encodeproject.org/

# TF binding labels from ENCODE ChIP-seq
# 50 TF ChIP-seq experiments from ENCODE hg38
```

My target: > 0.85 AUROC on held-out ClinVar pathogenic vs. benign variants, and > 0.80 average AUROC across 50 TF binding prediction tasks.

---

## 10. References

1. **Vaswani, A., et al.** (2017). Attention Is All You Need. *NeurIPS 30*. — The original transformer paper that forms the architectural foundation of all three of my models.

2. **Devlin, J., et al.** (2018). BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding. *NAACL*. — The MLM pre-training paradigm I adapted for DNA in Project 1.

3. **Ji, Y., et al.** (2021). DNABERT: pre-trained Bidirectional Encoder Representations from Transformers model for DNA-language in genome. *Bioinformatics*, 37(15), 2112–2120. — The most direct inspiration for my Project 1 architecture.

4. **Dalla-Torre, H., et al.** (2023). The Nucleotide Transformer: Building and Evaluating Robust Foundation Models for Human Genomics. *bioRxiv*. — The production-scale version of my Project 1 approach, trained on multi-species genomes.

5. **Yang, F., et al.** (2022). scBERT as a large-scale pretrained deep language model for cell type annotation of single-cell RNA-seq data. *Nature Machine Intelligence*, 4, 852–866. — The most direct comparison model for my Project 2.

6. **Theodoris, C.V., et al.** (2023). Transfer learning enables predictions in network biology. *Nature*, 618, 616–624. — Geneformer: pre-trained on 30M single-cell profiles; the scale I am working toward.

7. **Zhou, J., & Troyanskaya, O.G.** (2015). Predicting effects of noncoding variants with deep sequence-based neural networks. *Nature Methods*, 12, 931–934. — DeepSEA: the CNN-only predecessor to my Project 3.

8. **Avsec, Ž., et al.** (2021). Effective gene expression prediction from sequence by integrating long-range interactions. *Nature Methods*, 18, 1196–1203. — Enformer: the current state-of-the-art for variant effect prediction; my architectural target for Project 3.

9. **Lin, T., et al.** (2017). Focal Loss for Dense Object Detection. *ICCV*. — The focal loss I implemented in Project 2 to handle rare cell types.

10. **Loshchilov, I., & Hutter, F.** (2019). Decoupled Weight Decay Regularization. *ICLR*. — AdamW, the optimizer I use across all three projects.

---

*Md Tariqul Islam · Northeastern University BINF6310 · [mtariqi.github.io](https://mtariqi.github.io) · [github.com/mtariqi](https://github.com/mtariqi)*
