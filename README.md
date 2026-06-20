# GenomicFoundation — Deep Learning for Genomics Portfolio

**Author:** Md Tariqul Islam &nbsp;·&nbsp; [github.com/mtariqi](https://github.com/mtariqi) &nbsp;·&nbsp; [mtariqi.github.io](https://mtariqi.github.io)  
**Institution:** Northeastern University — BINF6310 + MS Bioinformatics  
**Purpose:** Research showcase for Senior AI/ML Scientist — Computational Biology roles

---

## Overview

Three production-quality deep learning projects built from scratch in PyTorch, covering the full stack of modern genomic AI: foundation model pre-training, single-cell classification, and variant effect prediction.

| Project | Architecture | Task | Dataset |
|---|---|---|---|
| 01 — DNA Foundation Model | BERT-style Transformer | Masked language modeling + promoter classification | Human genome (hg38) / ENCODE |
| 02 — scRNA-seq Classifier | CNN + Multi-head Attention | Cell type classification | PBMC 3k / Tabula Muris |
| 03 — Variant Effect Predictor | CNN tower + Transformer + ISM | Chromatin accessibility, TF binding, pathogenicity | ClinVar / ENCODE / gnomAD |

---

## Architecture Diagrams

### Project 1: DNA Foundation Model

```
DNA Sequence (raw string)
        ↓
K-mer Tokenizer (6-mer sliding window → 4096 vocab)
        ↓
Token Embeddings + Sinusoidal Positional Encoding
        ↓
┌─────────────────────────────┐
│  Transformer Encoder × 6    │
│  ┌───────────────────────┐  │
│  │ Pre-LN Self-Attention  │  │
│  │ Multi-head (8 heads)   │  │
│  └───────────────────────┘  │
│  ┌───────────────────────┐  │
│  │ Feed-Forward (GELU)    │  │
│  │ dim: 256 → 1024 → 256  │  │
│  └───────────────────────┘  │
└─────────────────────────────┘
        ↓
[CLS] token representation
        ↓
MLM Head (pre-training)    OR    Classification Head (fine-tuning)
        ↓                               ↓
Masked token prediction         Promoter / Non-promoter
```

**Key design decisions:**
- 6-mer tokenization captures codon-level structure
- Pre-LayerNorm for training stability on genomic data
- AdamW + OneCycleLR scheduler for fast convergence
- BERT masking: 80% [MASK], 10% random, 10% original

---

### Project 2: scRNA-seq Cell Type Classifier

```
Raw count matrix (n_cells × n_genes)
        ↓
Library size normalization → log1p → HVG selection (top 2000)
        ↓
Input projection (BatchNorm + GELU)
        ↓
┌───────────────────────────────┐
│  1D CNN over gene axis        │
│  Conv1d(1→128, k=5)           │
│  Conv1d(128→256, k=3)         │
│  Conv1d(256→256, k=3)         │
│  (captures gene co-expression │
│   patterns in chromosomal     │
│   neighbourhood)              │
└───────────────────────────────┘
        ↓
Batch correction embedding (optional)
        ↓
┌───────────────────────────────┐
│  Gene-level Self-Attention × 3│
│  (genes attend to each other, │
│   capturing TF→target gene    │
│   regulatory relationships)   │
└───────────────────────────────┘
        ↓
Global average pooling over gene dimension
        ↓
Cell type classifier (10 classes)
```

**Key design decisions:**
- CNN treats gene order as 1D signal (chromosomal position)
- Attention captures long-range gene regulatory networks
- Focal loss option for rare cell type handling
- Batch correction embedding for multi-sample integration

---

### Project 3: Variant Effect Predictor

```
DNA Sequence (1000 bp centered on variant)
        ↓
One-hot encoding (4 × 1000)
        ↓
┌─────────────────────────────────┐
│  CNN Tower (motif detection)    │
│  Conv1d(4→320, k=8) + Pool(4)  │
│  Conv1d(320→480, k=8) + Pool(4)│
│  Conv1d(480→960, k=8) + Pool(4)│
│  Output: (B, 16, 960)           │
│  (receptive field: ~512bp)      │
└─────────────────────────────────┘
        ↓
Linear projection → hidden_dim=256
        ↓
┌─────────────────────────────────┐
│  Transformer + Relative Pos.    │
│  Bias × 4 layers                │
│  (T5-style learned relative     │
│   position encoding — position  │
│   distance matters in genomics) │
└─────────────────────────────────┘
        ↓
Global average pool
        ↓
┌──────────┬──────────┬────────────┐
│Chromatin │TF binding│Pathogenicity│
│head (1)  │head (50) │head (1)     │
└──────────┴──────────┴────────────┘

Variant effect = forward(alt) - forward(ref)
In-silico mutagenesis = scan all single-base substitutions
```

**Key design decisions:**
- CNN receptive field covers full TF binding motif range (6–50bp)
- Relative position bias critical for genomic distances
- Multi-task learning shares representations across related tasks
- Model EMA (decay=0.999) for better generalization
- In-silico mutagenesis provides biological interpretability

---

## Installation

```bash
# Create conda environment
conda create -n genomic_ai python=3.10
conda activate genomic_ai

# Core dependencies
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install numpy pandas scikit-learn matplotlib seaborn

# Genomics tools
pip install scanpy anndata
pip install biopython

# Optional: for real data experiments
pip install datasets huggingface_hub   # HuggingFace genomics datasets
```

---

## Running the Projects

```bash
# Project 1: DNA Foundation Model
python 01_dna_foundation_model.py

# Project 2: scRNA-seq Classifier
python 02_scrna_classifier.py

# Project 3: Variant Effect Predictor
python 03_variant_effect_predictor.py
```

---

## Real Data Sources

### Project 1 — DNA Foundation Model
```bash
# Download human reference genome (hg38)
wget https://ftp.ncbi.nlm.nih.gov/genomes/all/GCA/000/001/405/GCA_000001405.15_GRCh38/GCA_000001405.15_GRCh38_assembly_structure/Primary_Assembly/assembled_chromosomes/FASTA/chr1.fna.gz

# ENCODE promoter annotations
wget https://www.encodeproject.org/files/ENCFF140XLU/@@download/ENCFF140XLU.bed.gz

# Load with Biopython
from Bio import SeqIO
for record in SeqIO.parse("chr1.fna.gz", "fasta"):
    sequence = str(record.seq)
```

### Project 2 — scRNA-seq Classifier
```python
import scanpy as sc

# PBMC 3k dataset (gold standard benchmark)
adata = sc.datasets.pbmc3k()

# Standard preprocessing pipeline
sc.pp.filter_cells(adata, min_genes=200)
sc.pp.filter_genes(adata, min_cells=3)
sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata)
sc.pp.highly_variable_genes(adata, n_top_genes=2000)

X = adata[:, adata.var.highly_variable].X.toarray()
y = adata.obs['cell_type'].cat.codes.values
```

### Project 3 — Variant Effect Predictor
```bash
# ClinVar pathogenic variants
wget https://ftp.ncbi.nlm.nih.gov/pub/clinvar/vcf_GRCh38/clinvar.vcf.gz

# ENCODE ATAC-seq peaks
wget https://www.encodeproject.org/files/ENCFF333TAT/@@download/ENCFF333TAT.bed.gz

# gnomAD benign variants
# https://gnomad.broadinstitute.org/downloads
```

---

## Model Performance Benchmarks

| Model | Task | Metric | Expected (real data) |
|---|---|---|---|
| DNA Foundation Model | MLM pre-training | Perplexity | < 5.0 |
| DNA Foundation Model | Promoter classification | AUROC | > 0.90 |
| scRNA-seq Classifier | Cell type (PBMC 3k) | Accuracy | > 0.92 |
| Variant Effect Predictor | Pathogenicity (ClinVar) | AUROC | > 0.85 |
| Variant Effect Predictor | TF binding | Avg AUROC | > 0.80 |

---

## Key Technical Contributions

### 1. K-mer Tokenization (Project 1)
Built a complete 6-mer vocabulary (4^6 = 4,096 tokens) from scratch with BERT-style masking. Unlike character-level tokenization, k-mers capture codon structure and transcription factor binding motif syntax.

### 2. Gene-as-Sequence Paradigm (Project 2)
Treats the gene expression vector as a 1D sequence ordered by chromosomal position, enabling CNN kernels to detect co-expressed gene clusters in chromosomal neighborhoods — a novel framing for expression data.

### 3. Relative Position Bias (Project 3)
Implements T5-style learned relative position encoding, allowing the transformer to learn that regulatory elements 100bp upstream of a TSS interact differently from those 10kb away — critical for accurate regulatory prediction.

### 4. In-Silico Mutagenesis (Project 3)
Systematically mutates every position in a sequence window to every possible base, quantifying the model's sensitivity to each mutation — providing mechanistic interpretability analogous to experimental deep mutational scanning (DMS).

### 5. Multi-Task Learning (Project 3)
Jointly predicts chromatin accessibility, TF binding, and pathogenicity from a shared sequence representation, improving generalization through task regularization (MTL).

---

## Connections to Published Work

| This project | Analogous published model | Key difference |
|---|---|---|
| DNA Foundation Model | DNABERT (Ji et al., 2021) | Built from scratch; demonstrates architectural understanding |
| DNA Foundation Model | Nucleotide Transformer (Dalla-Torre et al., 2023) | Smaller scale, focus on training dynamics |
| scRNA-seq Classifier | scBERT (Yang et al., 2022) | CNN + attention hybrid vs. pure transformer |
| Variant Effect Predictor | DeepSEA (Zhou & Troyanskaya, 2015) | Adds transformer + relative position bias |
| Variant Effect Predictor | Enformer (Avsec et al., 2021) | Simplified architecture, focus on interpretability |

---

## References

1. Ji, Y., et al. (2021). DNABERT: pre-trained Bidirectional Encoder Representations from Transformers model for DNA-language in genome. *Bioinformatics*, 37(15), 2112–2120.
2. Avsec, Ž., et al. (2021). Effective gene expression prediction from sequence by integrating long-range interactions. *Nature Methods*, 18, 1196–1203.
3. Zhou, J., & Troyanskaya, O.G. (2015). Predicting effects of noncoding variants with deep sequence-based neural networks. *Nature Methods*, 12, 931–934.
4. Yang, F., et al. (2022). scBERT as a large-scale pretrained deep language model for cell type annotation of single-cell RNA-seq data. *Nature Machine Intelligence*, 4, 852–866.
5. Dalla-Torre, H., et al. (2023). The Nucleotide Transformer: Building and Evaluating Robust Foundation Models for Human Genomics. *bioRxiv*.
6. Vaswani, A., et al. (2017). Attention Is All You Need. *NeurIPS*.
7. Devlin, J., et al. (2018). BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding. *NAACL*.

---

*Md Tariqul Islam · [mtariqi.github.io](https://mtariqi.github.io) · [github.com/mtariqi](https://github.com/mtariqi)*
