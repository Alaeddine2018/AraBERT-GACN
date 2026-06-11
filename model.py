"""
AraBERT-GACN: Gloss-Aware Cross-attention Network for Arabic Word Sense Disambiguation
======================================================================================

Author: Mohammed Alaeddine Abderrahim
Affiliation: LTALA, Tlemcen University, Algeria

This module implements the proposed AraBERT-GACN architecture described in the paper.
The model takes a context sentence, a target ambiguous word, and a set of candidate
sense glosses, and predicts the most likely sense.

Tested on: Windows 11 + Python 3.10 + PyTorch 2.1 + CUDA 12.1 + RTX 3090 Ti
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer
from typing import List, Optional, Tuple


# -----------------------------------------------------------------------------
# Multi-scale CNN block
# -----------------------------------------------------------------------------
class MultiScaleCNN(nn.Module):
    """Multi-scale 1D CNN with max-pooling across three window sizes."""

    def __init__(self, input_dim: int = 768, num_filters: int = 128,
                 kernel_sizes: Tuple[int, ...] = (2, 3, 5), dropout: float = 0.1):
        super().__init__()
        self.convs = nn.ModuleList([
            nn.Conv1d(in_channels=input_dim,
                      out_channels=num_filters,
                      kernel_size=k,
                      padding=k // 2)
            for k in kernel_sizes
        ])
        self.dropout = nn.Dropout(dropout)
        self.output_dim = num_filters * len(kernel_sizes)

    def forward(self, x: torch.Tensor,
                mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        # x: (B, T, D) -> (B, D, T)
        x = x.transpose(1, 2)
        pooled = []
        for conv in self.convs:
            c = F.relu(conv(x))                      # (B, F, T')
            if mask is not None:
                # Pad masked positions with -inf before max-pooling
                m = mask.unsqueeze(1).float()
                m = F.interpolate(m, size=c.size(-1), mode='nearest')
                c = c.masked_fill(m == 0, float('-inf'))
            p, _ = c.max(dim=2)                      # (B, F)
            # Handle all-masked rows that become -inf
            p = torch.where(torch.isinf(p), torch.zeros_like(p), p)
            pooled.append(p)
        out = torch.cat(pooled, dim=1)               # (B, F * K)
        return self.dropout(out)


# -----------------------------------------------------------------------------
# BiLSTM block
# -----------------------------------------------------------------------------
class BiLSTMBlock(nn.Module):
    """Bidirectional LSTM with masked max-pooling."""

    def __init__(self, input_dim: int = 768, hidden_dim: int = 256,
                 num_layers: int = 1, dropout: float = 0.1):
        super().__init__()
        self.lstm = nn.LSTM(input_size=input_dim,
                            hidden_size=hidden_dim,
                            num_layers=num_layers,
                            batch_first=True,
                            bidirectional=True,
                            dropout=dropout if num_layers > 1 else 0.0)
        self.dropout = nn.Dropout(dropout)
        self.output_dim = 2 * hidden_dim

    def forward(self, x: torch.Tensor,
                mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        out, _ = self.lstm(x)                        # (B, T, 2H)
        if mask is not None:
            m = mask.unsqueeze(-1).float()
            out = out.masked_fill(m == 0, float('-inf'))
        pooled, _ = out.max(dim=1)                   # (B, 2H)
        pooled = torch.where(torch.isinf(pooled), torch.zeros_like(pooled), pooled)
        return self.dropout(pooled)


# -----------------------------------------------------------------------------
# Gloss-aware cross-attention block
# -----------------------------------------------------------------------------
class GlossAwareCrossAttention(nn.Module):
    """
    Multi-head cross-attention where context tokens (queries) attend over
    gloss tokens (keys and values), followed by residual + LayerNorm.
    """

    def __init__(self, hidden_dim: int = 768, num_heads: int = 8,
                 dropout: float = 0.1):
        super().__init__()
        assert hidden_dim % num_heads == 0
        self.attn = nn.MultiheadAttention(embed_dim=hidden_dim,
                                          num_heads=num_heads,
                                          dropout=dropout,
                                          batch_first=True)
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, ctx: torch.Tensor, gloss: torch.Tensor,
                gloss_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        # PyTorch convention: key_padding_mask is True where positions MUST be ignored
        key_padding_mask = (gloss_mask == 0) if gloss_mask is not None else None
        attended, _ = self.attn(query=ctx, key=gloss, value=gloss,
                                key_padding_mask=key_padding_mask,
                                need_weights=False)
        out = self.norm(ctx + self.dropout(attended))
        return out


# -----------------------------------------------------------------------------
# Main model: AraBERT-GACN
# -----------------------------------------------------------------------------
class AraBERTGACN(nn.Module):
    """
    Complete AraBERT-GACN model.

    Args:
        model_name:        Hugging Face checkpoint for the AraBERT backbone.
        num_senses:        Total number of distinct senses in the dataset
                           (size of the classification space).
        cnn_filters:       Number of filters per CNN window.
        cnn_kernels:       Tuple of CNN window sizes.
        lstm_hidden:       Hidden size of each LSTM direction.
        attn_heads:        Number of cross-attention heads.
        dropout:           Dropout probability.
        freeze_bert:       Whether to freeze the AraBERT encoder parameters.
    """

    def __init__(self,
                 model_name: str = "aubmindlab/bert-base-arabertv02",
                 num_senses: int = 100,
                 cnn_filters: int = 128,
                 cnn_kernels: Tuple[int, ...] = (2, 3, 5),
                 lstm_hidden: int = 256,
                 attn_heads: int = 8,
                 dropout: float = 0.1,
                 freeze_bert: bool = False):
        super().__init__()

        # Shared AraBERT backbone (weights shared between context and gloss)
        self.bert = AutoModel.from_pretrained(model_name)
        self.hidden_dim = self.bert.config.hidden_size

        if freeze_bert:
            for p in self.bert.parameters():
                p.requires_grad = False

        # Cross-attention layer
        self.cross_attn = GlossAwareCrossAttention(
            hidden_dim=self.hidden_dim,
            num_heads=attn_heads,
            dropout=dropout,
        )

        # Feature extractors
        self.cnn = MultiScaleCNN(
            input_dim=self.hidden_dim,
            num_filters=cnn_filters,
            kernel_sizes=cnn_kernels,
            dropout=dropout,
        )
        self.lstm = BiLSTMBlock(
            input_dim=self.hidden_dim,
            hidden_dim=lstm_hidden,
            dropout=dropout,
        )

        # Fused dimension = CNN + BiLSTM + [CLS] of context
        fused_dim = self.cnn.output_dim + self.lstm.output_dim + self.hidden_dim

        # Scoring head (produces one compatibility score per candidate)
        self.scorer = nn.Sequential(
            nn.Linear(fused_dim, fused_dim // 2),
            nn.Tanh(),
            nn.Dropout(dropout),
            nn.Linear(fused_dim // 2, 1),
        )

        # Auxiliary classification head (for cross-entropy over the whole sense inventory)
        self.classifier = nn.Linear(fused_dim, num_senses)

        # Projection head used for the contrastive loss
        self.projection = nn.Sequential(
            nn.Linear(fused_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
        )

    # -----------------------------------------------------------------
    def encode(self, input_ids: torch.Tensor,
               attention_mask: torch.Tensor) -> torch.Tensor:
        """Encode a batch of sequences with AraBERT, returning last_hidden_state."""
        outputs = self.bert(input_ids=input_ids,
                            attention_mask=attention_mask)
        return outputs.last_hidden_state

    # -----------------------------------------------------------------
    def forward(self,
                ctx_input_ids: torch.Tensor,           # (B, Tc)
                ctx_attention_mask: torch.Tensor,      # (B, Tc)
                gloss_input_ids: torch.Tensor,         # (B, K, Tg)
                gloss_attention_mask: torch.Tensor     # (B, K, Tg)
                ) -> dict:
        """
        Forward pass.

        Returns a dictionary with:
            - logits:     (B, K) compatibility scores for each candidate sense
            - projection: (B, K, 128) projected embeddings (for contrastive loss)
            - cls_logits: (B, K, num_senses) auxiliary classification over all senses
        """
        B, K, Tg = gloss_input_ids.shape

        # Encode context once
        ctx_hidden = self.encode(ctx_input_ids, ctx_attention_mask)     # (B, Tc, D)
        ctx_cls = ctx_hidden[:, 0, :]                                   # (B, D)

        # Encode all glosses for each candidate. We flatten to (B*K, Tg).
        gloss_ids_flat = gloss_input_ids.view(B * K, Tg)
        gloss_mask_flat = gloss_attention_mask.view(B * K, Tg)
        gloss_hidden = self.encode(gloss_ids_flat, gloss_mask_flat)     # (B*K, Tg, D)

        # Expand context to match K candidates: (B*K, Tc, D)
        Tc = ctx_hidden.size(1)
        ctx_expanded = ctx_hidden.unsqueeze(1).expand(-1, K, -1, -1).reshape(B * K, Tc, -1)
        ctx_mask_expanded = ctx_attention_mask.unsqueeze(1).expand(-1, K, -1).reshape(B * K, Tc)
        ctx_cls_expanded = ctx_cls.unsqueeze(1).expand(-1, K, -1).reshape(B * K, -1)

        # Gloss-aware cross-attention: context attends over gloss
        attended = self.cross_attn(ctx_expanded, gloss_hidden, gloss_mask_flat)  # (B*K, Tc, D)

        # Feature extraction
        u_cnn = self.cnn(attended, ctx_mask_expanded)                # (B*K, 3F)
        u_lstm = self.lstm(attended, ctx_mask_expanded)              # (B*K, 2H)

        # Fuse features
        u = torch.cat([u_cnn, u_lstm, ctx_cls_expanded], dim=1)      # (B*K, fused)

        # Scoring (per candidate)
        scores = self.scorer(u).view(B, K)                           # (B, K)

        # Projection for contrastive loss
        proj = F.normalize(self.projection(u), dim=-1).view(B, K, -1)

        # Auxiliary classification (over full sense inventory)
        cls_logits = self.classifier(u).view(B, K, -1)

        return {
            "logits": scores,
            "projection": proj,
            "cls_logits": cls_logits,
            "fused": u.view(B, K, -1),
        }


# -----------------------------------------------------------------------------
# Supervised Contrastive Loss
# -----------------------------------------------------------------------------
class SupervisedContrastiveLoss(nn.Module):
    """
    Supervised Contrastive Loss as defined in Khosla et al. (2020).

    Positive pairs are examples sharing the same sense label within a mini-batch.
    """

    def __init__(self, temperature: float = 0.1):
        super().__init__()
        self.temperature = temperature

    def forward(self, embeddings: torch.Tensor,
                labels: torch.Tensor) -> torch.Tensor:
        """
        embeddings: (N, D) — normalised vectors, one per anchor
        labels:     (N,)   — integer sense labels
        """
        N = embeddings.size(0)
        if N < 2:
            return torch.tensor(0.0, device=embeddings.device, requires_grad=True)

        # Similarity matrix
        sim = torch.matmul(embeddings, embeddings.T) / self.temperature  # (N, N)

        # Mask out self-similarities
        diag_mask = torch.eye(N, dtype=torch.bool, device=embeddings.device)
        sim.masked_fill_(diag_mask, float('-inf'))

        # Positive-pair mask (same label, excluding diagonal)
        labels = labels.view(-1, 1)
        pos_mask = (labels == labels.T) & (~diag_mask)

        # If no positive pairs exist for any anchor, return 0
        if pos_mask.sum() == 0:
            return torch.tensor(0.0, device=embeddings.device, requires_grad=True)

        # log-softmax over all non-self columns
        log_prob = F.log_softmax(sim, dim=1)

        # Mean log-prob over positive pairs per anchor (anchors with no positives are skipped)
        pos_count = pos_mask.sum(dim=1).clamp(min=1).float()
        mean_log_prob_pos = (log_prob * pos_mask.float()).sum(dim=1) / pos_count

        # Only average over anchors that actually had positives
        has_pos = pos_mask.sum(dim=1) > 0
        loss = -mean_log_prob_pos[has_pos].mean()
        return loss


# -----------------------------------------------------------------------------
# Quick sanity test when the module is run directly
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    print("Loading AraBERT-GACN model for a dry-run forward pass...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    tokenizer = AutoTokenizer.from_pretrained("aubmindlab/bert-base-arabertv02")
    model = AraBERTGACN(num_senses=50).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
    print(f"Trainable parameters: {n_params:.1f} M")

    # Dummy input: 1 sentence, 3 candidate senses
    B, K, Tc, Tg = 2, 3, 32, 24
    ctx_ids = torch.randint(0, 1000, (B, Tc)).to(device)
    ctx_mask = torch.ones(B, Tc, dtype=torch.long).to(device)
    gloss_ids = torch.randint(0, 1000, (B, K, Tg)).to(device)
    gloss_mask = torch.ones(B, K, Tg, dtype=torch.long).to(device)

    with torch.no_grad():
        out = model(ctx_ids, ctx_mask, gloss_ids, gloss_mask)

    print(f"logits shape: {out['logits'].shape}        (expected {(B, K)})")
    print(f"projection shape: {out['projection'].shape}   (expected {(B, K, 128)})")
    print(f"cls_logits shape: {out['cls_logits'].shape} (expected {(B, K, 50)})")
    print("Forward pass OK.")
