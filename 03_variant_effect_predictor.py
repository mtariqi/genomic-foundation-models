# ==============================================================================
# Project     : genomic-foundation-models
# File        : 03_variant_effect_predictor.py
# Author      : Md Tariqul Islam | Northeastern University
# Affiliation : SCIRED | Ada Forsyth Institute | University of Western Florida |
#               University of Arkansas for Medical Sciences
# ==============================================================================

"""
Project 3: Genomic Variant Effect Predictor (VEP)
==================================================
A deep learning model that predicts the functional effect of genomic
variants (SNPs, indels) from local DNA sequence context.

Demonstrates:
  - CNN for sequence motif detection (regulatory grammar)
  - Transformer for long-range chromatin interaction modeling
  - Sequence-to-function prediction (Enformer-inspired architecture)
  - In-silico mutagenesis for variant interpretation
  - Attention visualization for biological interpretability

Architecture:  Sequence → CNN towers → Transformer → Multi-task head
Dataset:       DeepSEA / ENCODE ChIP-seq peaks or ClinVar variants
Tasks:         Predict chromatin accessibility (ATAC-seq peaks)
               + transcription factor binding
               + variant pathogenicity score

Inspired by: DeepSEA (Zhou & Troyanskaya, 2015),
             Enformer (Avsec et al., 2021),
             Sei (Chen et al., 2022)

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
class VEPConfig:
    seq_len:          int   = 1000     # input sequence length (bp)
    n_genomic_tasks:  int   = 919      # DeepSEA: 919 chromatin features
    n_tf_tasks:       int   = 50       # transcription factor binding tasks
    # CNN tower
    cnn_filters:      List  = field(default_factory=lambda: [320, 480, 960])
    cnn_kernels:      List  = field(default_factory=lambda: [8, 8, 8])
    pool_sizes:       List  = field(default_factory=lambda: [4, 4, 4])
    # Transformer
    hidden_dim:       int   = 256
    n_transformer_layers: int = 4
    n_heads:          int   = 8
    ff_dim:           int   = 1024
    dropout:          float = 0.2
    # One-hot encoding
    n_bases:          int   = 4       # A, T, C, G


# ─────────────────────────────────────────────
# ONE-HOT ENCODING
# ─────────────────────────────────────────────

def one_hot_encode(sequence: str, seq_len: int = 1000) -> torch.Tensor:
    """
    One-hot encode a DNA sequence.
    A=[1,0,0,0], T=[0,1,0,0], C=[0,0,1,0], G=[0,0,0,1], N=[0,0,0,0]

    Returns: (4, seq_len) tensor
    """
    mapping = {'A': 0, 'T': 1, 'C': 2, 'G': 3}
    seq     = sequence.upper()[:seq_len].ljust(seq_len, 'N')
    enc     = np.zeros((4, seq_len), dtype=np.float32)
    for i, base in enumerate(seq):
        if base in mapping:
            enc[mapping[base], i] = 1.0
    return torch.tensor(enc)


def mutate_sequence(
    sequence: str, pos: int, alt: str
) -> str:
    """Apply a point mutation at position pos."""
    return sequence[:pos] + alt + sequence[pos + 1:]


# ─────────────────────────────────────────────
# EXPONENTIAL MOVING AVERAGE (EMA) — for training stability
# ─────────────────────────────────────────────

class ModelEMA:
    """
    Exponential Moving Average of model weights.
    Used in Enformer and other genomic models for better generalization.
    """
    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.model  = model
        self.decay  = decay
        self.shadow = {
            k: v.clone() for k, v in model.named_parameters() if v.requires_grad
        }

    @torch.no_grad()
    def update(self):
        for k, param in self.model.named_parameters():
            if param.requires_grad and k in self.shadow:
                self.shadow[k] = (
                    self.decay * self.shadow[k] + (1 - self.decay) * param.data
                )

    def apply_shadow(self):
        for k, param in self.model.named_parameters():
            if k in self.shadow:
                param.data.copy_(self.shadow[k])


# ─────────────────────────────────────────────
# CNN TOWER (Sequence → Features)
# ─────────────────────────────────────────────

class GenomicCNNTower(nn.Module):
    """
    Multi-layer CNN that scans the input sequence for motifs.

    Each layer learns progressively larger receptive fields:
      Layer 1: kernel=8  → detects TF binding motifs (6-10bp)
      Layer 2: kernel=8  → detects composite elements
      Layer 3: kernel=8  → detects regulatory modules

    After pooling: (B, C, seq_len) → (B, C, seq_len/64)
    Compressed sequence is then processed by Transformer.

    Inspired by DeepSEA architecture.
    """
    def __init__(self, config: VEPConfig):
        super().__init__()
        in_ch  = config.n_bases
        layers = []
        for out_ch, kernel, pool in zip(
            config.cnn_filters, config.cnn_kernels, config.pool_sizes
        ):
            layers += [
                nn.Conv1d(
                    in_ch, out_ch, kernel_size=kernel,
                    padding=kernel // 2,
                ),
                nn.BatchNorm1d(out_ch),
                nn.GELU(),
                nn.Dropout(config.dropout / 2),
                nn.MaxPool1d(pool),
            ]
            in_ch = out_ch

        self.cnn      = nn.Sequential(*layers)
        self.out_dim  = config.cnn_filters[-1]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, 4, seq_len) one-hot encoded sequence
        returns: (B, seq_len/64, cnn_out_dim)
        """
        x = self.cnn(x)            # (B, C, L')
        return x.permute(0, 2, 1)  # (B, L', C)


# ─────────────────────────────────────────────
# TRANSFORMER WITH RELATIVE POSITION BIAS
# ─────────────────────────────────────────────

class RelativePositionBias(nn.Module):
    """
    Learned relative position bias for genomic sequences.
    Allows the model to learn that positions 100bp apart interact
    differently from positions 10bp apart — critical for regulatory
    element detection where distance to TSS matters.

    Based on T5 relative position encoding.
    """
    def __init__(self, n_heads: int, max_distance: int = 64):
        super().__init__()
        self.n_heads     = n_heads
        self.max_dist    = max_distance
        self.bias_table  = nn.Embedding(2 * max_distance + 1, n_heads)

    def forward(self, seq_len: int) -> torch.Tensor:
        """Returns (n_heads, seq_len, seq_len) bias matrix."""
        positions = torch.arange(seq_len, device=self.bias_table.weight.device)
        rel_pos   = positions.unsqueeze(0) - positions.unsqueeze(1)
        rel_pos   = rel_pos.clamp(-self.max_dist, self.max_dist) + self.max_dist
        bias      = self.bias_table(rel_pos)    # (L, L, n_heads)
        return bias.permute(2, 0, 1)            # (n_heads, L, L)


class GenomicTransformerBlock(nn.Module):
    """
    Transformer block with relative position bias.
    Processes compressed sequence from CNN tower to model
    long-range regulatory interactions.
    """
    def __init__(self, config: VEPConfig):
        super().__init__()
        self.norm1    = nn.LayerNorm(config.hidden_dim)
        self.norm2    = nn.LayerNorm(config.hidden_dim)
        self.rel_bias = RelativePositionBias(config.n_heads)
        self.q_proj   = nn.Linear(config.hidden_dim, config.hidden_dim)
        self.k_proj   = nn.Linear(config.hidden_dim, config.hidden_dim)
        self.v_proj   = nn.Linear(config.hidden_dim, config.hidden_dim)
        self.out_proj = nn.Linear(config.hidden_dim, config.hidden_dim)
        self.ff       = nn.Sequential(
            nn.Linear(config.hidden_dim, config.ff_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.ff_dim, config.hidden_dim),
            nn.Dropout(config.dropout),
        )
        self.n_heads  = config.n_heads
        self.head_dim = config.hidden_dim // config.n_heads
        self.scale    = self.head_dim ** -0.5
        self.dropout  = nn.Dropout(config.dropout)

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        return x.view(B, L, self.n_heads, self.head_dim).transpose(1, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, _ = x.shape
        normed   = self.norm1(x)
        Q = self._split_heads(self.q_proj(normed))
        K = self._split_heads(self.k_proj(normed))
        V = self._split_heads(self.v_proj(normed))

        scores = torch.matmul(Q, K.transpose(-2, -1)) * self.scale
        # Add relative position bias
        bias   = self.rel_bias(L)            # (n_heads, L, L)
        scores = scores + bias.unsqueeze(0)  # (B, n_heads, L, L)
        attn   = F.softmax(scores, dim=-1)
        attn   = self.dropout(attn)

        out = torch.matmul(attn, V)          # (B, n_heads, L, head_dim)
        out = out.transpose(1, 2).reshape(B, L, -1)
        out = self.out_proj(out)

        x = x + out
        x = x + self.ff(self.norm2(x))
        return x


# ─────────────────────────────────────────────
# VARIANT EFFECT PREDICTOR MODEL
# ─────────────────────────────────────────────

class VariantEffectPredictor(nn.Module):
    """
    Full variant effect prediction model.

    Input:  One-hot encoded DNA sequence centered on variant position
    Output: Multi-task predictions for:
            1. Chromatin accessibility (ATAC-seq peaks)
            2. TF binding probability
            3. Variant pathogenicity score

    The model is applied twice (ref + alt sequence) and the
    difference gives the variant effect score — analogous to
    Enformer's approach for eQTL prediction.
    """
    def __init__(self, config: VEPConfig):
        super().__init__()
        self.config = config

        # CNN tower for motif detection
        self.cnn_tower    = GenomicCNNTower(config)
        cnn_out_dim       = config.cnn_filters[-1]

        # Project to transformer dim
        self.cnn_to_transformer = nn.Linear(cnn_out_dim, config.hidden_dim)

        # Transformer encoder
        self.transformer  = nn.ModuleList([
            GenomicTransformerBlock(config)
            for _ in range(config.n_transformer_layers)
        ])
        self.final_norm   = nn.LayerNorm(config.hidden_dim)

        # Multi-task prediction heads
        self.chromatin_head = nn.Sequential(
            nn.Linear(config.hidden_dim, config.hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_dim // 2, 1),  # accessibility score
            nn.Sigmoid(),
        )
        self.tf_binding_head = nn.Sequential(
            nn.Linear(config.hidden_dim, config.hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_dim // 2, config.n_tf_tasks),
            nn.Sigmoid(),
        )
        self.pathogenicity_head = nn.Sequential(
            nn.Linear(config.hidden_dim, 64),
            nn.GELU(),
            nn.Linear(64, 1),
            nn.Sigmoid(),
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Conv1d)):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def encode_sequence(self, x: torch.Tensor) -> torch.Tensor:
        """
        Encode a one-hot DNA sequence to hidden representations.
        x: (B, 4, seq_len) → returns (B, L', hidden_dim)
        """
        x = self.cnn_tower(x)                   # (B, L', cnn_dim)
        x = self.cnn_to_transformer(x)          # (B, L', hidden_dim)
        for block in self.transformer:
            x = block(x)
        return self.final_norm(x)               # (B, L', hidden_dim)

    def forward(
        self,
        sequence:  torch.Tensor,               # (B, 4, seq_len)
        labels_chromatin:  Optional[torch.Tensor] = None,
        labels_tf:         Optional[torch.Tensor] = None,
        labels_pathogenic: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:

        hidden = self.encode_sequence(sequence)  # (B, L', hidden_dim)

        # Pool to single sequence representation
        seq_repr = hidden.mean(dim=1)            # (B, hidden_dim)

        # Multi-task predictions
        chromatin    = self.chromatin_head(seq_repr)      # (B, 1)
        tf_binding   = self.tf_binding_head(seq_repr)     # (B, n_tf)
        pathogenicity = self.pathogenicity_head(seq_repr) # (B, 1)

        out = {
            'chromatin':     chromatin,
            'tf_binding':    tf_binding,
            'pathogenicity': pathogenicity,
        }

        # Compute multi-task loss if labels provided
        total_loss = torch.tensor(0.0, device=sequence.device)
        if labels_chromatin is not None:
            total_loss += F.binary_cross_entropy(
                chromatin.squeeze(), labels_chromatin.float()
            )
        if labels_tf is not None:
            total_loss += F.binary_cross_entropy(tf_binding, labels_tf.float())
        if labels_pathogenic is not None:
            total_loss += F.binary_cross_entropy(
                pathogenicity.squeeze(), labels_pathogenic.float()
            )
        if total_loss.item() > 0:
            out['loss'] = total_loss

        return out

    def predict_variant_effect(
        self,
        ref_seq: torch.Tensor,   # (1, 4, seq_len) reference sequence
        alt_seq: torch.Tensor,   # (1, 4, seq_len) alternate sequence
    ) -> Dict[str, torch.Tensor]:
        """
        Predict the effect of a variant by comparing ref vs alt predictions.
        Delta score = |pred(alt) - pred(ref)| for each task.
        Higher delta → larger predicted functional effect.
        """
        with torch.no_grad():
            ref_out = self.forward(ref_seq)
            alt_out = self.forward(alt_seq)

        return {
            'delta_chromatin':     (alt_out['chromatin'] - ref_out['chromatin']).abs(),
            'delta_tf_binding':    (alt_out['tf_binding'] - ref_out['tf_binding']).abs(),
            'delta_pathogenicity': (alt_out['pathogenicity'] - ref_out['pathogenicity']).abs(),
            'ref_pathogenicity':   ref_out['pathogenicity'],
            'alt_pathogenicity':   alt_out['pathogenicity'],
        }

    @torch.no_grad()
    def in_silico_mutagenesis(
        self,
        sequence: str,
        center:   int,
        window:   int = 20,
        device:   str = 'cpu',
    ) -> Dict[str, np.ndarray]:
        """
        Perform in-silico mutagenesis: mutate every position in a window
        to every possible base and measure effect on predictions.

        This produces a saliency map showing which positions and bases
        most strongly affect the model's predictions — providing
        biological interpretability analogous to attention visualization.
        """
        bases  = 'ATCG'
        start  = max(0, center - window)
        end    = min(len(sequence), center + window)
        effect_scores = np.zeros((4, end - start))

        ref_enc = one_hot_encode(sequence, self.config.seq_len).unsqueeze(0).to(device)
        ref_out = self.forward(ref_enc)
        ref_score = ref_out['pathogenicity'].item()

        for i, pos in enumerate(range(start, end)):
            for j, base in enumerate(bases):
                if sequence[pos] == base:
                    continue
                mut_seq = mutate_sequence(sequence, pos, base)
                alt_enc = one_hot_encode(mut_seq, self.config.seq_len).unsqueeze(0).to(device)
                alt_out = self.forward(alt_enc)
                effect_scores[j, i] = alt_out['pathogenicity'].item() - ref_score

        return {
            'effect_scores': effect_scores,
            'positions':     np.arange(start, end),
            'bases':         list(bases),
        }

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ─────────────────────────────────────────────
# DATASET
# ─────────────────────────────────────────────

class VariantDataset(Dataset):
    """
    Dataset for variant effect prediction training.

    For real data:
      - ClinVar: clinically annotated variants
        https://ftp.ncbi.nlm.nih.gov/pub/clinvar/
      - ENCODE ChIP-seq peaks for TF binding labels
        https://www.encodeproject.org/
      - gnomAD for population frequency features
        https://gnomad.broadinstitute.org/
    """
    def __init__(
        self,
        sequences:   List[str],
        labels_chrom:     np.ndarray,      # chromatin accessibility
        labels_tf:        np.ndarray,      # TF binding (multi-label)
        labels_pathogenic: np.ndarray,     # pathogenicity (binary)
        config:      VEPConfig,
    ):
        self.sequences        = sequences
        self.labels_chrom     = torch.tensor(labels_chrom, dtype=torch.float32)
        self.labels_tf        = torch.tensor(labels_tf,    dtype=torch.float32)
        self.labels_path      = torch.tensor(labels_pathogenic, dtype=torch.float32)
        self.config           = config

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return {
            'sequence':          one_hot_encode(self.sequences[idx], self.config.seq_len),
            'labels_chromatin':  self.labels_chrom[idx],
            'labels_tf':         self.labels_tf[idx],
            'labels_pathogenic': self.labels_path[idx],
        }


def generate_synthetic_variants(
    n: int, seq_len: int = 1000, n_tf: int = 50
) -> Tuple[List[str], np.ndarray, np.ndarray, np.ndarray]:
    """Generate synthetic genomic sequences with random labels."""
    np.random.seed(42)
    bases = 'ATCG'
    seqs  = [
        ''.join(np.random.choice(list(bases), seq_len))
        for _ in range(n)
    ]
    labels_chrom  = np.random.randint(0, 2, n).astype(float)
    labels_tf     = np.random.randint(0, 2, (n, n_tf)).astype(float)
    labels_path   = np.random.randint(0, 2, n).astype(float)
    return seqs, labels_chrom, labels_tf, labels_path


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def main():
    print("=" * 60)
    print("Variant Effect Predictor — CNN + Transformer (Multi-task)")
    print("=" * 60)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")

    config = VEPConfig(
        seq_len=1000, n_tf_tasks=50,
        cnn_filters=[128, 256, 256],
        n_transformer_layers=3,
        hidden_dim=128,
    )

    # Synthetic data
    print("\nGenerating synthetic variant data...")
    seqs, lc, lt, lp = generate_synthetic_variants(400, config.seq_len, config.n_tf_tasks)
    split  = 320
    tr_ds  = VariantDataset(seqs[:split],  lc[:split],  lt[:split],  lp[:split],  config)
    va_ds  = VariantDataset(seqs[split:],  lc[split:],  lt[split:],  lp[split:],  config)
    tr_ldr = DataLoader(tr_ds, batch_size=8,  shuffle=True)
    va_ldr = DataLoader(va_ds, batch_size=8,  shuffle=False)

    model = VariantEffectPredictor(config).to(device)
    print(f"Model parameters: {model.count_parameters():,}")

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=5e-4, weight_decay=1e-4
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, patience=2, factor=0.5
    )
    ema = ModelEMA(model, decay=0.999)

    print("\nTraining (multi-task)...")
    for epoch in range(1, 6):
        model.train()
        total_loss = 0.0
        for batch in tr_ldr:
            seq = batch['sequence'].to(device)
            lc_ = batch['labels_chromatin'].to(device)
            lt_ = batch['labels_tf'].to(device)
            lp_ = batch['labels_pathogenic'].to(device)
            optimizer.zero_grad()
            out  = model(seq, lc_, lt_, lp_)
            loss = out['loss']
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            ema.update()
            total_loss += loss.item()

        val_loss = 0.0
        model.eval()
        with torch.no_grad():
            for batch in va_ldr:
                seq = batch['sequence'].to(device)
                lc_ = batch['labels_chromatin'].to(device)
                lt_ = batch['labels_tf'].to(device)
                lp_ = batch['labels_pathogenic'].to(device)
                out  = model(seq, lc_, lt_, lp_)
                val_loss += out['loss'].item()

        scheduler.step(val_loss)
        print(f"Epoch {epoch} | train_loss: {total_loss/len(tr_ldr):.4f} | "
              f"val_loss: {val_loss/len(va_ldr):.4f}")

    # Demo: in-silico mutagenesis
    print("\nRunning in-silico mutagenesis demo...")
    test_seq = ''.join(np.random.choice(list('ATCG'), config.seq_len))
    ism      = model.in_silico_mutagenesis(test_seq, center=500, window=10, device=device)
    print(f"ISM effect scores shape: {ism['effect_scores'].shape}")
    print(f"Top mutational effect: {np.abs(ism['effect_scores']).max():.4f}")

    # Demo: variant effect prediction
    print("\nVariant effect prediction demo...")
    ref_seq = ''.join(np.random.choice(list('ATCG'), config.seq_len))
    alt_seq = mutate_sequence(ref_seq, pos=500, alt='T')
    ref_enc = one_hot_encode(ref_seq, config.seq_len).unsqueeze(0).to(device)
    alt_enc = one_hot_encode(alt_seq, config.seq_len).unsqueeze(0).to(device)
    effect  = model.predict_variant_effect(ref_enc, alt_enc)
    print(f"Ref pathogenicity: {effect['ref_pathogenicity'].item():.4f}")
    print(f"Alt pathogenicity: {effect['alt_pathogenicity'].item():.4f}")
    print(f"Delta (effect):    {effect['delta_pathogenicity'].item():.4f}")

    torch.save(model.state_dict(), 'variant_effect_predictor.pt')
    print("\nModel saved to variant_effect_predictor.pt")
    print("\nFor real training, use:")
    print("  - ClinVar: https://ftp.ncbi.nlm.nih.gov/pub/clinvar/")
    print("  - ENCODE: https://www.encodeproject.org/")
    print("  - gnomAD: https://gnomad.broadinstitute.org/")


if __name__ == '__main__':
    main()
