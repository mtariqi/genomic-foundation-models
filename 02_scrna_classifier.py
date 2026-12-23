# ==============================================================================
# Project     : genomic-foundation-models
# File        : 02_scrna_classifier.py
# Author      : Md Tariqul Islam | Northeastern University
# Affiliation : SCIRED | Ada Forsyth Institute | University of Western Florida |
#               University of Arkansas for Medical Sciences
# ==============================================================================

"""
Project 2: Single-Cell RNA-seq Deep Learning Cell Type Classifier
=================================================================
A hybrid CNN + Multi-head Attention model for classifying cell types
from scRNA-seq gene expression profiles.

Demonstrates:
  - Handling high-dimensional sparse biological data
  - 1D CNN for local gene co-expression pattern detection
  - Transformer attention for global gene interaction modeling
  - Batch normalization strategies for scRNA-seq data
  - Integration with Scanpy/AnnData ecosystem

Architecture:  Gene embedding → 1D CNN → Transformer → Classifier
Dataset:       10x Genomics PBMC 3k dataset (freely available)
               or Tabula Muris (Mouse Cell Atlas)
Task:          Multi-class cell type classification

Author: Md Tariqul Islam | github.com/mtariqi
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import numpy as np
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, field
import math


# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────

@dataclass
class ScRNAConfig:
    n_genes:         int   = 2000      # highly variable genes (HVGs)
    n_cell_types:    int   = 10        # number of cell type classes
    embed_dim:       int   = 128       # gene embedding dimension
    cnn_channels:    List  = field(default_factory=lambda: [128, 256, 256])
    cnn_kernels:     List  = field(default_factory=lambda: [5, 3, 3])
    n_attn_heads:    int   = 8
    n_attn_layers:   int   = 3
    ff_dim:          int   = 512
    dropout:         float = 0.2
    n_hvg_bins:      int   = 50        # expression value binning
    use_batch_corr:  bool  = True      # batch correction embedding


# ─────────────────────────────────────────────
# DATA PREPROCESSING UTILITIES
# ─────────────────────────────────────────────

class ScRNAPreprocessor:
    """
    Preprocessing pipeline for scRNA-seq count matrices.

    Steps match standard Scanpy preprocessing:
      1. Filter low-quality cells (min_genes, max_mito)
      2. Normalize total counts per cell (library size normalization)
      3. Log1p transform
      4. Highly variable gene selection
      5. Expression binning for neural network input

    For real data, use:
      import scanpy as sc
      adata = sc.read_10x_mtx('path/to/matrix/')
      sc.pp.filter_cells(adata, min_genes=200)
      sc.pp.normalize_total(adata, target_sum=1e4)
      sc.pp.log1p(adata)
      sc.pp.highly_variable_genes(adata, n_top_genes=2000)
    """
    def __init__(self, config: ScRNAConfig):
        self.config = config

    def normalize(self, counts: np.ndarray) -> np.ndarray:
        """Library size normalization + log1p transform."""
        total = counts.sum(axis=1, keepdims=True)
        total = np.where(total == 0, 1, total)
        normalized = counts / total * 1e4
        return np.log1p(normalized)

    def bin_expression(
        self, expr: np.ndarray, n_bins: int = 50
    ) -> np.ndarray:
        """
        Bin continuous expression values into discrete bins.
        This allows treating expression as a sequence of tokens,
        enabling more stable training and categorical cross-entropy.
        """
        binned = np.zeros_like(expr, dtype=np.int64)
        for i in range(expr.shape[1]):
            col = expr[:, i]
            bins = np.linspace(col.min(), col.max() + 1e-8, n_bins + 1)
            binned[:, i] = np.digitize(col, bins) - 1
        return np.clip(binned, 0, n_bins - 1)

    def select_hvgs(
        self, expr: np.ndarray, n_top: int = 2000
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Select highly variable genes by variance."""
        variances = expr.var(axis=0)
        top_idx   = np.argsort(variances)[-n_top:]
        return expr[:, top_idx], top_idx


# ─────────────────────────────────────────────
# GENE EXPRESSION ENCODER (CNN)
# ─────────────────────────────────────────────

class GeneExpressionCNN(nn.Module):
    """
    1D CNN over gene expression profiles.

    Treats the gene expression vector as a 1D "sequence" where
    adjacent genes (sorted by position on chromosome) capture
    co-expression patterns — analogous to how CNNs capture
    local motifs in text or audio.

    This is inspired by approaches in:
      - scDeepCluster (Tian et al., 2019)
      - ACTINN (Ma & Pellegrini, 2020)
    """
    def __init__(self, config: ScRNAConfig):
        super().__init__()
        in_ch = 1
        layers = []
        for out_ch, kernel in zip(config.cnn_channels, config.cnn_kernels):
            layers += [
                nn.Conv1d(in_ch, out_ch, kernel_size=kernel, padding=kernel // 2),
                nn.BatchNorm1d(out_ch),
                nn.GELU(),
                nn.Dropout(config.dropout / 2),
            ]
            in_ch = out_ch
        self.cnn         = nn.Sequential(*layers)
        self.out_channels = config.cnn_channels[-1]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, n_genes) raw expression values
        returns: (B, n_genes, cnn_out_channels) feature maps
        """
        x = x.unsqueeze(1)           # (B, 1, n_genes)
        x = self.cnn(x)              # (B, C, n_genes)
        return x.permute(0, 2, 1)    # (B, n_genes, C)


# ─────────────────────────────────────────────
# GENE ATTENTION MODULE
# ─────────────────────────────────────────────

class GeneAttentionLayer(nn.Module):
    """
    Multi-head self-attention over gene features.

    Allows the model to capture long-range gene-gene interactions
    (e.g., transcription factor → target gene relationships)
    that CNN local windows cannot capture.

    Key design decision: we apply attention over genes (not cells),
    so each gene attends to every other gene's expression pattern.
    """
    def __init__(self, config: ScRNAConfig, in_dim: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(in_dim)
        self.norm2 = nn.LayerNorm(in_dim)
        self.attn  = nn.MultiheadAttention(
            embed_dim   = in_dim,
            num_heads   = config.n_attn_heads,
            dropout     = config.dropout,
            batch_first = True,
        )
        self.ff = nn.Sequential(
            nn.Linear(in_dim, config.ff_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.ff_dim, in_dim),
            nn.Dropout(config.dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        normed     = self.norm1(x)
        attn_out, _ = self.attn(normed, normed, normed)
        x          = x + attn_out
        x          = x + self.ff(self.norm2(x))
        return x


# ─────────────────────────────────────────────
# FULL MODEL
# ─────────────────────────────────────────────

class ScRNACellTypeClassifier(nn.Module):
    """
    Full single-cell RNA-seq cell type classifier.

    Pipeline:
      Raw counts → Normalization → HVG selection
      → CNN feature extraction → Multi-head attention
      → Global average pooling → Classifier head

    Designed to handle:
      - Sparse high-dimensional data (2000+ genes)
      - Batch effects (via optional batch embedding)
      - Class imbalance (via focal loss option)
    """
    def __init__(self, config: ScRNAConfig):
        super().__init__()
        self.config = config

        # Input projection: map expression values to embedding space
        self.input_proj = nn.Sequential(
            nn.Linear(config.n_genes, config.n_genes),
            nn.BatchNorm1d(config.n_genes),
            nn.GELU(),
        )

        # CNN encoder for local gene co-expression patterns
        self.cnn_encoder = GeneExpressionCNN(config)
        cnn_dim          = config.cnn_channels[-1]

        # Projection to attention dimension if needed
        self.dim_proj = (
            nn.Linear(cnn_dim, config.embed_dim)
            if cnn_dim != config.embed_dim else nn.Identity()
        )

        # Transformer attention layers
        self.attn_layers = nn.ModuleList([
            GeneAttentionLayer(config, config.embed_dim)
            for _ in range(config.n_attn_layers)
        ])

        # Optional batch correction embedding
        self.batch_emb = (
            nn.Embedding(20, config.embed_dim)   # up to 20 batches
            if config.use_batch_corr else None
        )

        # Classifier head
        self.classifier = nn.Sequential(
            nn.Linear(config.embed_dim, config.embed_dim // 2),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.embed_dim // 2, config.n_cell_types),
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(
        self,
        expr:       torch.Tensor,           # (B, n_genes) normalized expression
        batch_ids:  Optional[torch.Tensor] = None,  # (B,) batch labels
        labels:     Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:

        # 1. Input projection
        x = self.input_proj(expr)           # (B, n_genes)

        # 2. CNN feature extraction
        x = self.cnn_encoder(x)             # (B, n_genes, cnn_dim)

        # 3. Project to attention dim
        x = self.dim_proj(x)                # (B, n_genes, embed_dim)

        # 4. Add batch correction embedding if provided
        if self.batch_emb is not None and batch_ids is not None:
            b_emb = self.batch_emb(batch_ids).unsqueeze(1)  # (B, 1, embed_dim)
            x     = x + b_emb

        # 5. Multi-head attention over genes
        for layer in self.attn_layers:
            x = layer(x)                    # (B, n_genes, embed_dim)

        # 6. Global average pooling over gene dimension
        cell_repr = x.mean(dim=1)           # (B, embed_dim)

        # 7. Classify
        logits = self.classifier(cell_repr) # (B, n_cell_types)

        out = {'logits': logits, 'cell_repr': cell_repr}
        if labels is not None:
            out['loss'] = F.cross_entropy(logits, labels)
        return out

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ─────────────────────────────────────────────
# FOCAL LOSS (for class imbalance)
# ─────────────────────────────────────────────

class FocalLoss(nn.Module):
    """
    Focal loss for handling class imbalance in cell type datasets.
    Common in scRNA-seq where rare cell types are underrepresented.
    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)
    """
    def __init__(self, gamma: float = 2.0, alpha: Optional[torch.Tensor] = None):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha

    def forward(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        ce_loss = F.cross_entropy(logits, labels, reduction='none', weight=self.alpha)
        pt      = torch.exp(-ce_loss)
        focal   = ((1 - pt) ** self.gamma) * ce_loss
        return focal.mean()


# ─────────────────────────────────────────────
# DATASET
# ─────────────────────────────────────────────

class ScRNADataset(Dataset):
    """
    PyTorch Dataset for scRNA-seq expression matrices.

    For real data loading:
      import scanpy as sc
      adata = sc.datasets.pbmc3k()
      sc.pp.normalize_total(adata, target_sum=1e4)
      sc.pp.log1p(adata)
      sc.pp.highly_variable_genes(adata, n_top_genes=2000)
      X = adata[:, adata.var.highly_variable].X.toarray()
      y = adata.obs['cell_type'].cat.codes.values
    """
    def __init__(
        self,
        expr:      np.ndarray,         # (n_cells, n_genes)
        labels:    np.ndarray,         # (n_cells,) integer class labels
        batch_ids: Optional[np.ndarray] = None,
    ):
        self.expr      = torch.tensor(expr,   dtype=torch.float32)
        self.labels    = torch.tensor(labels, dtype=torch.long)
        self.batch_ids = (
            torch.tensor(batch_ids, dtype=torch.long)
            if batch_ids is not None else None
        )

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        item = {
            'expr':   self.expr[idx],
            'labels': self.labels[idx],
        }
        if self.batch_ids is not None:
            item['batch_ids'] = self.batch_ids[idx]
        return item


def generate_synthetic_scrna(
    n_cells:     int = 1000,
    n_genes:     int = 2000,
    n_cell_types: int = 10,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate synthetic scRNA-seq data with cell-type-specific expression patterns.
    Each cell type has ~200 marker genes with elevated expression.
    """
    np.random.seed(42)
    expr   = np.random.negative_binomial(1, 0.5, (n_cells, n_genes)).astype(float)
    labels = np.random.randint(0, n_cell_types, n_cells)

    # Add cell-type-specific signal (marker genes)
    genes_per_type = n_genes // n_cell_types
    for ct in range(n_cell_types):
        mask       = labels == ct
        gene_start = ct * genes_per_type
        gene_end   = gene_start + genes_per_type
        expr[mask, gene_start:gene_end] += np.random.exponential(5, (mask.sum(), genes_per_type))

    # Normalize
    prep  = ScRNAPreprocessor(ScRNAConfig())
    expr  = prep.normalize(expr)
    return expr.astype(np.float32), labels


# ─────────────────────────────────────────────
# TRAINING UTILITIES
# ─────────────────────────────────────────────

def train_scrna_model(
    model:     ScRNACellTypeClassifier,
    loader:    DataLoader,
    optimizer: torch.optim.Optimizer,
    device:    str,
    use_focal: bool = False,
) -> float:
    model.train()
    criterion = FocalLoss() if use_focal else None
    total_loss = 0.0

    for batch in loader:
        expr      = batch['expr'].to(device)
        labels    = batch['labels'].to(device)
        batch_ids = batch.get('batch_ids', None)
        if batch_ids is not None:
            batch_ids = batch_ids.to(device)

        optimizer.zero_grad()
        out  = model(expr, batch_ids=batch_ids)

        if criterion:
            loss = criterion(out['logits'], labels)
        else:
            loss = F.cross_entropy(out['logits'], labels)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item()

    return total_loss / len(loader)


@torch.no_grad()
def evaluate_scrna(
    model:  ScRNACellTypeClassifier,
    loader: DataLoader,
    device: str,
    n_classes: int = 10,
) -> Dict[str, float]:
    model.eval()
    all_preds, all_labels = [], []

    for batch in loader:
        expr   = batch['expr'].to(device)
        labels = batch['labels'].to(device)
        out    = model(expr)
        preds  = out['logits'].argmax(dim=-1)
        all_preds.append(preds.cpu())
        all_labels.append(labels.cpu())

    preds  = torch.cat(all_preds)
    labels = torch.cat(all_labels)
    acc    = (preds == labels).float().mean().item()

    # Per-class accuracy
    per_class = {}
    for c in range(n_classes):
        mask = labels == c
        if mask.sum() > 0:
            per_class[c] = (preds[mask] == labels[mask]).float().mean().item()

    return {'accuracy': acc, 'per_class_accuracy': per_class}


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def main():
    print("=" * 60)
    print("scRNA-seq Cell Type Classifier — CNN + Transformer")
    print("=" * 60)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")

    config = ScRNAConfig(n_genes=2000, n_cell_types=10)

    # Generate synthetic data (replace with real PBMC/Tabula Muris data)
    print("\nGenerating synthetic scRNA-seq data...")
    expr, labels = generate_synthetic_scrna(
        n_cells=1000, n_genes=config.n_genes, n_cell_types=config.n_cell_types
    )
    print(f"Expression matrix: {expr.shape} | Cell types: {np.unique(labels)}")

    # Train/val split
    split     = int(0.8 * len(labels))
    train_ds  = ScRNADataset(expr[:split],  labels[:split])
    val_ds    = ScRNADataset(expr[split:],  labels[split:])
    train_ldr = DataLoader(train_ds, batch_size=32, shuffle=True)
    val_ldr   = DataLoader(val_ds,   batch_size=32, shuffle=False)

    model = ScRNACellTypeClassifier(config).to(device)
    print(f"Model parameters: {model.count_parameters():,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=10)

    print("\nTraining...")
    best_acc = 0.0
    for epoch in range(1, 11):
        train_loss = train_scrna_model(model, train_ldr, optimizer, device)
        metrics    = evaluate_scrna(model, val_ldr, device, config.n_cell_types)
        scheduler.step()

        print(f"Epoch {epoch:2d} | loss: {train_loss:.4f} | "
              f"val_acc: {metrics['accuracy']:.4f}")

        if metrics['accuracy'] > best_acc:
            best_acc = metrics['accuracy']
            torch.save(model.state_dict(), 'scrna_classifier_best.pt')

    print(f"\nBest validation accuracy: {best_acc:.4f}")
    print("\nFor real training, use:")
    print("  - PBMC 3k: sc.datasets.pbmc3k()")
    print("  - Tabula Muris: https://tabula-muris.ds.czbiohub.org/")
    print("  - CELLxGENE: https://cellxgene.cziscience.com/")


if __name__ == '__main__':
    main()
