# ==============================================================================
# Project     : genomic-foundation-models
# File        : 01_dna_foundation_model.py
# Author      : Md Tariqul Islam | Northeastern University
# Affiliation : SCIRED | Ada Forsyth Institute | University of Western Florida |
#               University of Arkansas for Medical Sciences
# ==============================================================================

"""
Project 1: DNA Sequence Foundation Model (DNABERT-style)
=========================================================
A BERT-style masked language model pre-trained on DNA k-mer sequences.
Demonstrates: Transformer architecture, tokenization for genomic sequences,
masked language modeling, positional encoding.

Architecture: Custom Transformer encoder with k-mer tokenization
Dataset:      Human genome chromosome fragments (NCBI) or synthetic
Task:         Masked nucleotide prediction (self-supervised pre-training)
              + fine-tuning for promoter region classification

Author: Md Tariqul Islam | github.com/mtariqi
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import numpy as np
import math
import random
from typing import List, Tuple, Dict, Optional
from dataclasses import dataclass

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────

@dataclass
class DNAFoundationConfig:
    vocab_size:      int   = 4096      # 4^6 possible 6-mers + special tokens
    hidden_size:     int   = 256       # embedding dimension
    num_layers:      int   = 6         # transformer encoder layers
    num_heads:       int   = 8         # attention heads
    ff_dim:          int   = 1024      # feed-forward intermediate dim
    max_seq_len:     int   = 512       # max token sequence length
    dropout:         float = 0.1
    kmer_size:       int   = 6         # k-mer stride tokenization
    mask_prob:       float = 0.15      # MLM masking probability
    # Special tokens
    pad_token_id:    int   = 0
    mask_token_id:   int   = 1
    cls_token_id:    int   = 2
    sep_token_id:    int   = 3


# ─────────────────────────────────────────────
# TOKENIZER: k-mer based DNA tokenizer
# ─────────────────────────────────────────────

class KmerTokenizer:
    """
    Converts DNA sequences into overlapping k-mer token IDs.
    e.g. "ATCGATCG" with k=3 -> ["ATC","TCG","CGA","GAT","ATC","TCG"]

    This approach captures local sequence context naturally and
    mirrors how models like DNABERT and Nucleotide Transformer work.
    """
    BASES = ['A', 'T', 'C', 'G', 'N']

    def __init__(self, config: DNAFoundationConfig):
        self.k = config.kmer_size
        self.pad_id   = config.pad_token_id
        self.mask_id  = config.mask_token_id
        self.cls_id   = config.cls_token_id
        self.sep_id   = config.sep_token_id
        self.max_len  = config.max_seq_len
        self._build_vocab()

    def _build_vocab(self):
        """Build k-mer vocabulary (4^k entries + special tokens)."""
        import itertools
        self.kmer2id = {
            '[PAD]':  0, '[MASK]': 1,
            '[CLS]':  2, '[SEP]':  3,
        }
        for kmer in itertools.product('ATCG', repeat=self.k):
            kmer_str = ''.join(kmer)
            if kmer_str not in self.kmer2id:
                self.kmer2id[kmer_str] = len(self.kmer2id)
        self.id2kmer = {v: k for k, v in self.kmer2id.items()}
        self.vocab_size = len(self.kmer2id)

    def tokenize(self, sequence: str) -> List[int]:
        """Convert sequence string to list of token IDs."""
        sequence = sequence.upper().replace('N', 'A')  # handle ambiguous bases
        tokens = [self.cls_id]
        for i in range(0, len(sequence) - self.k + 1):
            kmer = sequence[i:i + self.k]
            tokens.append(self.kmer2id.get(kmer, self.pad_id))
        tokens.append(self.sep_id)
        # Truncate or pad to max_len
        if len(tokens) > self.max_len:
            tokens = tokens[:self.max_len - 1] + [self.sep_id]
        else:
            tokens += [self.pad_id] * (self.max_len - len(tokens))
        return tokens

    def apply_mlm_mask(
        self, tokens: List[int], mask_prob: float = 0.15
    ) -> Tuple[List[int], List[int], List[int]]:
        """
        Apply BERT-style masking:
          80% replace with [MASK]
          10% replace with random token
          10% keep original
        Returns: (masked_tokens, labels, attention_mask)
        """
        masked   = tokens.copy()
        labels   = [-100] * len(tokens)   # -100 = ignore in loss
        special  = {self.pad_id, self.cls_id, self.sep_id}
        attn     = [1 if t != self.pad_id else 0 for t in tokens]

        for i, tok in enumerate(tokens):
            if tok in special:
                continue
            if random.random() < mask_prob:
                labels[i] = tok
                r = random.random()
                if r < 0.80:
                    masked[i] = self.mask_id
                elif r < 0.90:
                    masked[i] = random.randint(4, self.vocab_size - 1)
                # else keep original
        return masked, labels, attn


# ─────────────────────────────────────────────
# POSITIONAL ENCODING
# ─────────────────────────────────────────────

class SinusoidalPositionalEncoding(nn.Module):
    """
    Classic sinusoidal positional encoding from 'Attention is All You Need'.
    Preserves relative position information across sequence lengths.
    """
    def __init__(self, d_model: int, max_len: int = 512, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(1).float()
        div = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer('pe', pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(x + self.pe[:, :x.size(1)])


# ─────────────────────────────────────────────
# TRANSFORMER ENCODER BLOCK
# ─────────────────────────────────────────────

class DNATransformerBlock(nn.Module):
    """
    Standard Pre-LN Transformer block with multi-head self-attention.
    Pre-LayerNorm is more stable during training on genomic sequences.
    """
    def __init__(self, config: DNAFoundationConfig):
        super().__init__()
        self.norm1 = nn.LayerNorm(config.hidden_size)
        self.norm2 = nn.LayerNorm(config.hidden_size)
        self.attn  = nn.MultiheadAttention(
            embed_dim    = config.hidden_size,
            num_heads    = config.num_heads,
            dropout      = config.dropout,
            batch_first  = True,
        )
        self.ff = nn.Sequential(
            nn.Linear(config.hidden_size, config.ff_dim),
            nn.GELU(),                               # GELU outperforms ReLU in LMs
            nn.Dropout(config.dropout),
            nn.Linear(config.ff_dim, config.hidden_size),
            nn.Dropout(config.dropout),
        )

    def forward(
        self,
        x:            torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # Pre-LN self-attention with residual
        normed = self.norm1(x)
        attn_out, _ = self.attn(
            normed, normed, normed,
            key_padding_mask=key_padding_mask,
        )
        x = x + attn_out
        # Pre-LN feed-forward with residual
        x = x + self.ff(self.norm2(x))
        return x


# ─────────────────────────────────────────────
# FOUNDATION MODEL
# ─────────────────────────────────────────────

class DNAFoundationModel(nn.Module):
    """
    BERT-style DNA foundation model.

    Pre-training task: Masked Language Modeling (MLM) on k-mer tokens.
    The learned representations transfer to downstream tasks like:
      - Promoter classification
      - Splice site prediction
      - Regulatory element annotation
      - Variant effect prediction

    Architecture mirrors DNABERT (Ji et al., 2021) but built from scratch
    to demonstrate full understanding of the components.
    """
    def __init__(self, config: DNAFoundationConfig):
        super().__init__()
        self.config = config

        # Token + positional embeddings
        self.token_emb = nn.Embedding(
            config.vocab_size, config.hidden_size,
            padding_idx=config.pad_token_id,
        )
        self.pos_enc   = SinusoidalPositionalEncoding(
            config.hidden_size, config.max_seq_len, config.dropout,
        )
        self.emb_norm  = nn.LayerNorm(config.hidden_size)
        self.emb_drop  = nn.Dropout(config.dropout)

        # Transformer encoder stack
        self.encoder   = nn.ModuleList([
            DNATransformerBlock(config) for _ in range(config.num_layers)
        ])

        # MLM prediction head
        self.mlm_head  = nn.Sequential(
            nn.Linear(config.hidden_size, config.hidden_size),
            nn.GELU(),
            nn.LayerNorm(config.hidden_size),
            nn.Linear(config.hidden_size, config.vocab_size),
        )

        # Classification head (for fine-tuning)
        self.cls_head  = nn.Sequential(
            nn.Linear(config.hidden_size, config.hidden_size // 2),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_size // 2, 2),   # binary: promoter / non-promoter
        )

        self._init_weights()

    def _init_weights(self):
        """Xavier/Kaiming initialization for stable training."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0, std=0.02)

    def encode(
        self,
        input_ids:        torch.Tensor,
        attention_mask:   Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Forward pass through embedding + transformer stack.
        Returns: hidden states (B, L, H)
        """
        # key_padding_mask: True = ignore (inverted from attention_mask)
        pad_mask = None
        if attention_mask is not None:
            pad_mask = (attention_mask == 0)

        x = self.token_emb(input_ids)          # (B, L, H)
        x = self.pos_enc(x)
        x = self.emb_norm(x)
        x = self.emb_drop(x)

        for block in self.encoder:
            x = block(x, key_padding_mask=pad_mask)

        return x                               # (B, L, H)

    def forward_mlm(
        self,
        input_ids:       torch.Tensor,
        attention_mask:  torch.Tensor,
        labels:          torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Pre-training forward pass: masked language modeling."""
        hidden = self.encode(input_ids, attention_mask)   # (B, L, H)
        logits = self.mlm_head(hidden)                    # (B, L, V)
        loss   = F.cross_entropy(
            logits.view(-1, self.config.vocab_size),
            labels.view(-1),
            ignore_index=-100,
        )
        return {'loss': loss, 'logits': logits}

    def forward_classify(
        self,
        input_ids:       torch.Tensor,
        attention_mask:  torch.Tensor,
        labels:          Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Fine-tuning forward pass: sequence classification using [CLS] token."""
        hidden  = self.encode(input_ids, attention_mask)  # (B, L, H)
        cls_rep = hidden[:, 0, :]                         # (B, H) — [CLS] token
        logits  = self.cls_head(cls_rep)                  # (B, 2)
        out     = {'logits': logits}
        if labels is not None:
            out['loss'] = F.cross_entropy(logits, labels)
        return out

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ─────────────────────────────────────────────
# DATASET
# ─────────────────────────────────────────────

class DNASequenceDataset(Dataset):
    """
    Dataset for DNA foundation model pre-training.
    Loads sequences from FASTA format or generates synthetic data.

    For real training use:
      - Human reference genome (hg38) from NCBI
      - ENCODE regulatory element sequences
      - Splice site datasets from GENCODE
    """
    def __init__(
        self,
        sequences: List[str],
        tokenizer: KmerTokenizer,
        config:    DNAFoundationConfig,
        mode:      str = 'pretrain',   # 'pretrain' or 'classify'
        labels:    Optional[List[int]] = None,
    ):
        self.sequences = sequences
        self.tokenizer = tokenizer
        self.config    = config
        self.mode      = mode
        self.labels    = labels

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        seq    = self.sequences[idx]
        tokens = self.tokenizer.tokenize(seq)

        if self.mode == 'pretrain':
            masked, labels, attn = self.tokenizer.apply_mlm_mask(
                tokens, self.config.mask_prob
            )
            return {
                'input_ids':      torch.tensor(masked,  dtype=torch.long),
                'attention_mask': torch.tensor(attn,    dtype=torch.long),
                'labels':         torch.tensor(labels,  dtype=torch.long),
            }
        else:
            attn = [1 if t != self.config.pad_token_id else 0 for t in tokens]
            item = {
                'input_ids':      torch.tensor(tokens, dtype=torch.long),
                'attention_mask': torch.tensor(attn,   dtype=torch.long),
            }
            if self.labels is not None:
                item['labels'] = torch.tensor(self.labels[idx], dtype=torch.long)
            return item


def generate_synthetic_sequences(
    n: int = 1000, min_len: int = 200, max_len: int = 400
) -> List[str]:
    """Generate random DNA sequences for testing / demonstration."""
    bases = 'ATCG'
    return [
        ''.join(random.choice(bases) for _ in range(random.randint(min_len, max_len)))
        for _ in range(n)
    ]


# ─────────────────────────────────────────────
# TRAINER
# ─────────────────────────────────────────────

class DNAFoundationTrainer:
    """
    Training loop for the DNA foundation model.
    Includes: learning rate warmup, gradient clipping, mixed precision,
    checkpointing, and perplexity tracking.
    """
    def __init__(
        self,
        model:      DNAFoundationModel,
        config:     DNAFoundationConfig,
        device:     str = 'cuda' if torch.cuda.is_available() else 'cpu',
    ):
        self.model   = model.to(device)
        self.config  = config
        self.device  = device
        self.scaler  = torch.cuda.amp.GradScaler() if device == 'cuda' else None

    def train_epoch(
        self,
        loader:     DataLoader,
        optimizer:  torch.optim.Optimizer,
        scheduler:  Optional[object] = None,
        max_grad_norm: float = 1.0,
    ) -> float:
        self.model.train()
        total_loss = 0.0

        for step, batch in enumerate(loader):
            input_ids      = batch['input_ids'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)
            labels         = batch['labels'].to(self.device)

            optimizer.zero_grad()

            if self.scaler:
                with torch.cuda.amp.autocast():
                    out  = self.model.forward_mlm(input_ids, attention_mask, labels)
                    loss = out['loss']
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_grad_norm)
                self.scaler.step(optimizer)
                self.scaler.update()
            else:
                out  = self.model.forward_mlm(input_ids, attention_mask, labels)
                loss = out['loss']
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_grad_norm)
                optimizer.step()

            if scheduler:
                scheduler.step()

            total_loss += loss.item()

            if step % 50 == 0:
                print(f'  Step {step:4d} | loss: {loss.item():.4f} | '
                      f'ppl: {math.exp(min(loss.item(), 10)):.2f}')

        return total_loss / len(loader)

    @torch.no_grad()
    def evaluate(self, loader: DataLoader) -> Dict[str, float]:
        self.model.eval()
        total_loss, correct, total = 0.0, 0, 0

        for batch in loader:
            input_ids      = batch['input_ids'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)

            if 'labels' in batch and batch['labels'].min() >= 0:
                labels = batch['labels'].to(self.device)
                out    = self.model.forward_classify(input_ids, attention_mask, labels)
                total_loss += out['loss'].item()
                preds       = out['logits'].argmax(dim=-1)
                correct    += (preds == labels).sum().item()
                total      += labels.size(0)

        metrics = {'loss': total_loss / max(len(loader), 1)}
        if total > 0:
            metrics['accuracy'] = correct / total
        return metrics


# ─────────────────────────────────────────────
# MAIN: PRE-TRAINING + FINE-TUNING DEMO
# ─────────────────────────────────────────────

def main():
    print("=" * 60)
    print("DNA Foundation Model — Pre-training + Fine-tuning Demo")
    print("=" * 60)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")

    config    = DNAFoundationConfig()
    tokenizer = KmerTokenizer(config)
    config.vocab_size = tokenizer.vocab_size
    print(f"Vocabulary size (6-mers): {config.vocab_size:,}")

    # Generate synthetic data (replace with real genome data for full training)
    print("\nGenerating synthetic sequences...")
    train_seqs = generate_synthetic_sequences(n=800)
    val_seqs   = generate_synthetic_sequences(n=200)

    train_ds = DNASequenceDataset(train_seqs, tokenizer, config, mode='pretrain')
    val_ds   = DNASequenceDataset(val_seqs,   tokenizer, config, mode='pretrain')

    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True,  num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=16, shuffle=False, num_workers=0)

    # Build model
    model = DNAFoundationModel(config)
    print(f"Model parameters: {model.count_parameters():,}")

    # Optimizer with weight decay (AdamW is standard for Transformers)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=1e-4, weight_decay=0.01,
        betas=(0.9, 0.999), eps=1e-8,
    )
    # Linear warmup + cosine decay
    total_steps  = len(train_loader) * 3   # 3 epochs demo
    warmup_steps = total_steps // 10
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=1e-4, total_steps=total_steps,
        pct_start=0.1, anneal_strategy='cos',
    )

    trainer = DNAFoundationTrainer(model, config, device)

    print("\n--- Pre-training (MLM) ---")
    for epoch in range(1, 4):
        print(f"\nEpoch {epoch}/3")
        train_loss = trainer.train_epoch(train_loader, optimizer, scheduler)
        print(f"Train loss: {train_loss:.4f} | PPL: {math.exp(min(train_loss,10)):.2f}")

    # Fine-tuning demo: binary promoter classification
    print("\n--- Fine-tuning: Promoter Classification ---")
    ft_seqs   = generate_synthetic_sequences(n=500)
    ft_labels = [random.randint(0, 1) for _ in ft_seqs]   # synthetic labels
    ft_ds     = DNASequenceDataset(ft_seqs, tokenizer, config, mode='classify', labels=ft_labels)
    ft_loader = DataLoader(ft_ds, batch_size=16, shuffle=True)

    ft_optimizer = torch.optim.AdamW(
        model.cls_head.parameters(), lr=5e-5, weight_decay=0.01
    )
    for epoch in range(1, 4):
        model.train()
        for batch in ft_loader:
            ft_optimizer.zero_grad()
            out  = model.forward_classify(
                batch['input_ids'].to(device),
                batch['attention_mask'].to(device),
                batch['labels'].to(device),
            )
            out['loss'].backward()
            ft_optimizer.step()
        metrics = trainer.evaluate(ft_loader)
        print(f"Fine-tune epoch {epoch} | loss: {metrics['loss']:.4f} | "
              f"acc: {metrics.get('accuracy', 0):.4f}")

    # Save model
    torch.save({
        'model_state_dict': model.state_dict(),
        'config':           config,
        'tokenizer_vocab':  tokenizer.kmer2id,
    }, 'dna_foundation_model.pt')
    print("\nModel saved to dna_foundation_model.pt")
    print("\nFor real training, replace synthetic sequences with:")
    print("  - hg38 genome from: https://ftp.ncbi.nlm.nih.gov/genomes/all/GCA/000/001/405/")
    print("  - ENCODE promoter annotations: https://www.encodeproject.org/")


if __name__ == '__main__':
    main()
