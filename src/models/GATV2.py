from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATv2Conv

print("TA-GAT (single-axis). Fully-connected GATv2 over channel*patch nodes.")

# This file will include the main model of the research paper "TA-GAT: Temporal Adaptive Graph Attention Network
# It will contain: Adaptive Patching, GAT layers, Binary classification head, and the training of the model

"""
    - paper: "Rethinking Irregular Time Series Forecasting: A Simple yet Effective Baseline" (arXiv:2505.11250)
    - paper link: https://arxiv.org/abs/2505.11250
    - code adapted from: https://github.com/decisionintelligence/APN/blob/main/models/APN.py
"""

class TimeEncoding(nn.Module):
    def __init__(self, te_dim: int):
        super().__init__()
        assert te_dim % 2 == 0, "te_dim must be even"
        self.te_dim = te_dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        t = t.unsqueeze(-1)
        div_term = torch.exp(
            torch.arange(0, self.te_dim, 2, device=t.device, dtype=t.dtype)
            * (-math.log(10000.0) / self.te_dim)
        )
        pe = torch.zeros(*t.shape[:-1], self.te_dim, device=t.device, dtype=t.dtype)
        pe[..., 0::2] = torch.sin(t * div_term)
        pe[..., 1::2] = torch.cos(t * div_term)
        return pe


class AttentionPatchAggregation(nn.Module):
    def __init__(self, N, P, S, te_dim, hid_dim, history, dropout_rate=0.1):
        super().__init__()
        self.N = N
        self.P = P
        self.S = max(history / P, 1e-6) if S is None else S
        self.history = history
        self.hid_dim = hid_dim
        self.te_dim = te_dim
        self.feature_dim = 1 + te_dim
        self.delta_left_params = nn.Parameter(torch.zeros(N, P))
        self.raw_log_width_params = nn.Parameter(torch.full((N, P), math.log(self.S)))
        self.tau_params = nn.Parameter(torch.zeros(N))
        self.projection_layer = nn.Linear(self.feature_dim, self.hid_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hid_dim, hid_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hid_dim * 2, hid_dim)
        )
        self.norm = nn.LayerNorm(hid_dim)

    def forward(self, t_stacked, x_with_te, mask_stacked):
        current_device = t_stacked.device
        B_N, L_obs_pad, _ = t_stacked.shape
        B = B_N // self.N
        patch_centers = torch.linspace(self.S / 2, self.history - self.S / 2, self.P, device=current_device)

        base_left_boundaries = (patch_centers - self.S / 2).unsqueeze(0)
        t_left_n_p  = base_left_boundaries + self.delta_left_params
        width_learned_n_p = torch.exp(self.raw_log_width_params) + 1e-6
        t_right_n_p = t_left_n_p + width_learned_n_p

        current_variable_taus = F.softplus(self.tau_params).unsqueeze(-1) + 1e-6
        t_left_b_n  = t_left_n_p.unsqueeze(0).expand(B, -1, -1).reshape(B_N, self.P).unsqueeze(-1)
        t_right_b_n = t_right_n_p.unsqueeze(0).expand(B, -1, -1).reshape(B_N, self.P).unsqueeze(-1)
        taus_b_n    = current_variable_taus.unsqueeze(0).expand(B, -1, -1).reshape(B_N, 1).unsqueeze(-1)

        t_raw_b_n  = t_stacked.transpose(-1, -2)
        weights_raw = (
            torch.sigmoid((t_right_b_n - t_raw_b_n) / taus_b_n) *
            torch.sigmoid((t_raw_b_n  - t_left_b_n) / taus_b_n)
        )

        mask_b_n = mask_stacked.transpose(-1, -2)
        temporal_weights = weights_raw * mask_b_n
        sum_weights = temporal_weights.sum(dim=-1, keepdim=True) + 1e-9
        weighted_features_sum = torch.bmm(temporal_weights, x_with_te)
        h_patches_avg = weighted_features_sum / sum_weights
        h_patches_proj = self.projection_layer(h_patches_avg)
        h_patches = self.norm(h_patches_proj + self.ffn(h_patches_proj))

        patch_centers = (t_left_n_p + t_right_n_p) / 2
        return h_patches, patch_centers

"""
    - From this point onward, the code is no longer adapted from the above stated credits.
"""


class FixedPatchAggregation(nn.Module):
    def __init__(self, N: int, P: int, te_dim: int, hid_dim: int, history: float,
                 dropout_rate: float = 0.1, **_kwargs):
        super().__init__()
        self.N = N
        self.P = P
        self.history = history
        self.te_dim = te_dim
        self.feature_dim = 1 + te_dim

        edges = torch.linspace(0.0, history, P + 1)
        self.register_buffer("bin_left", edges[:-1])
        self.register_buffer("bin_right", edges[1:])

        self.projection_layer = nn.Linear(self.feature_dim, hid_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hid_dim, hid_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hid_dim * 2, hid_dim),
        )
        self.norm = nn.LayerNorm(hid_dim)

    def forward(self, t_stacked, x_with_te, mask_stacked):
        B_N, L, _ = t_stacked.shape

        t = t_stacked.squeeze(-1).unsqueeze(1)
        mask = mask_stacked.squeeze(-1).unsqueeze(1)

        left = self.bin_left.view(1, self.P, 1)
        right = self.bin_right.view(1, self.P, 1)

        in_bin = (t >= left) & (t < right)
        in_bin[:, -1] = in_bin[:, -1] | (t[:, 0] == right[0, -1, 0])
        membership = in_bin.float() * mask

        sum_weights = membership.sum(dim=-1, keepdim=True).clamp(min=1e-9)

        weighted_features = torch.bmm(membership, x_with_te)
        h_avg = weighted_features / sum_weights

        h_proj = self.projection_layer(h_avg)
        h_patches = self.norm(h_proj + self.ffn(h_proj))

        centers = ((self.bin_left + self.bin_right) / 2)
        patch_centers = centers.unsqueeze(0).expand(self.N, -1)
        return h_patches, patch_centers



class GATv2Layer(nn.Module):
    def __init__(self, hid_dim: int, te_dim: int, n_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.n_heads = n_heads
        self.conv = GATv2Conv(
            in_channels=hid_dim,
            out_channels=hid_dim,
            heads=n_heads,
            concat=False,
            dropout=dropout,
            edge_dim=te_dim,
            add_self_loops=False,
        )
        self.norm = nn.LayerNorm(hid_dim)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        return self.norm(self.conv(x, edge_index, edge_attr=edge_attr) + x)


class TAGAT(nn.Module):
    """Single-axis variant: one fully-connected graph of N*P nodes per window.

    Every (channel, patch) node attends to every other (channel, patch) node.
    Edge attribute = sinusoidal encoding of (t_target_center - t_source_center).
    No separate temporal-attention axis.
    """

    def __init__(
        self,
        n_channels: int,
        n_patches: int,
        te_dim: int,
        hid_dim: int,
        n_gat_heads: int,
        n_gat_layers: int,
        history: float,
        dropout: float = 0.1,
        patch_stride: Optional[float] = None,
        patch_mode: str = "adaptive",
    ):
        super().__init__()
        self.n_channels = n_channels
        self.n_patches = n_patches
        self.patch_mode = patch_mode

        self.time_encoder = TimeEncoding(te_dim)

        if patch_mode == "fixed":
            self.patch_agg = FixedPatchAggregation(
                N=n_channels,
                P=n_patches,
                te_dim=te_dim,
                hid_dim=hid_dim,
                history=history,
                dropout_rate=dropout,
            )
        elif patch_mode == "adaptive":
            self.patch_agg = AttentionPatchAggregation(
                N=n_channels,
                P=n_patches,
                S=patch_stride,
                te_dim=te_dim,
                hid_dim=hid_dim,
                history=history,
                dropout_rate=dropout,
            )
        else:
            raise ValueError(f"Unknown patch_mode: {patch_mode!r}. Use 'adaptive' or 'fixed'.")

        self.gat_layers = nn.ModuleList(
            [GATv2Layer(hid_dim=hid_dim, te_dim=te_dim, n_heads=n_gat_heads, dropout=dropout)
             for _ in range(n_gat_layers)]
        )

        # One fully-connected graph over N*P nodes (channel*patch).
        n_nodes = n_channels * n_patches
        idx = torch.arange(n_nodes)
        self.register_buffer(
            '_edge_src',
            idx.repeat_interleave(n_nodes),
        )
        self.register_buffer(
            '_edge_dst',
            idx.repeat(n_nodes),
        )

        self.classifier = nn.Sequential(
            nn.Linear(hid_dim, hid_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hid_dim // 2, 1),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor, t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, N, L = x.shape
        P = self.n_patches
        n_nodes = N * P

        te = self.time_encoder(t)
        x_with_te = torch.cat([x.unsqueeze(-1), te], dim=-1)

        t_stacked    = t.reshape(B * N, L, 1)
        x_te_stacked = x_with_te.reshape(B * N, L, 1 + self.time_encoder.te_dim)
        mask_stacked = mask.reshape(B * N, L, 1)

        # Patch aggregation: (B*N, P, hid_dim), patch_centers: (N, P)
        h, patch_centers = self.patch_agg(t_stacked, x_te_stacked, mask_stacked)

        # Reshape to one node list per batch: (B, N*P, hid_dim).
        # Node index n*P + p corresponds to (channel n, patch p).
        h = h.reshape(B, N, P, -1).reshape(B, n_nodes, -1)

        # Build batched edge_index across B graphs of n_nodes each.
        offsets = torch.arange(B, device=h.device) * n_nodes        # (B,)
        src = self._edge_src.unsqueeze(0) + offsets.unsqueeze(1)    # (B, E_per_graph)
        dst = self._edge_dst.unsqueeze(0) + offsets.unsqueeze(1)    # (B, E_per_graph)
        edge_index = torch.stack([src.reshape(-1), dst.reshape(-1)], dim=0)

        # Edge attribute = time encoding of (t_dst - t_src) between patch centers.
        node_times = patch_centers.reshape(n_nodes)                 # (N*P,)
        time_diff = node_times[self._edge_dst] - node_times[self._edge_src]
        time_diff_te = self.time_encoder(time_diff)                  # (E_per_graph, te_dim)
        edge_attr = time_diff_te.unsqueeze(0).expand(B, -1, -1).reshape(-1, time_diff_te.shape[-1])

        # GAT pass(es) over the unified channel*patch graph.
        h_flat = h.reshape(B * n_nodes, -1)
        for gat in self.gat_layers:
            h_flat = gat(h_flat, edge_index, edge_attr)

        # Pool: mean over channels, then per-patch logits.
        h = h_flat.reshape(B, N, P, -1)
        h_patch = h.mean(dim=1)                                     # (B, P, hid_dim)
        patch_logits = self.classifier(h_patch).squeeze(-1)          # (B, P)
        window_logit = patch_logits.amax(dim=-1)                     # (B,)

        return window_logit, patch_logits
