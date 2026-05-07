from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATv2Conv

print("TA-GAT. A Temporal Adaptive Graph Attention Network.")

# This file will include the main model of the research paper "TA-GAT: Temporal Adaptive Graph Attention Network
# It will contain: Adaptive Patching, GAT layers, Binary classification head, and the training of the model

"""
    - paper: "Rethinking Irregular Time Series Forecasting: A Simple yet Effective Baseline" (arXiv:2505.11250)
    - paper link: https://arxiv.org/abs/2505.11250
    - code adapted from: https://github.com/decisionintelligence/APN/blob/main/models/APN.py
"""

class TimeEncoding(nn.Module):
    """Continuous sinusoidal time encoding for scalar timestamps of any magnitude."""

    def __init__(self, te_dim: int):
        super().__init__()
        assert te_dim % 2 == 0, "te_dim must be even"
        self.te_dim = te_dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """
        Args:
            t: (...) float tensor of scalar timestamps, any shape.
        Returns:
            (..., te_dim) sinusoidal encoding with the same leading dimensions.
        """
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
    """
    Converts an irregularly-sampled channel sequence into P fixed patch embeddings
    using learned, per-channel soft temporal windows.

    For each of the N channels and P patches, a sigmoid gate assigns a soft
    membership weight to every observation based on how close its timestamp is to
    the learned patch boundary [t_left, t_right].  Missing observations (mask = 0)
    are excluded.  The resulting weighted average is projected to hid_dim and
    refined by a residual FFN.

    Learnable parameters per channel × patch:
        delta_left_params     — lateral shift of the patch's left boundary.
        raw_log_width_params  — log of the patch width (exponentiated to stay > 0).
    Learnable parameter per channel:
        tau_params            — boundary sharpness (softplus-activated).

    Args:
        N:            Number of physiological channels.
        P:            Number of temporal patches to produce.
        S:            Initial patch stride / width.  ``None`` → history / P.
        te_dim:       Sinusoidal time-encoding dimension fed alongside the value.
        hid_dim:      Output embedding dimension for each patch.
        history:      Window length in the same time units as the timestamps.
        dropout_rate: Dropout inside the residual FFN.
    """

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
        # Input: weighted mean of [value, te] + weighted energy of value only.
        # The energy (E[x²]) captures amplitude changes in oscillatory signals
        # (e.g. respiratory amplitude drops during apnea).
        self.projection_layer = nn.Linear(self.feature_dim + 1, self.hid_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hid_dim, hid_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hid_dim * 2, hid_dim)
        )
        self.norm = nn.LayerNorm(hid_dim)

    def forward(self, t_stacked, x_with_te, mask_stacked):
        """
        Args:
            t_stacked:    (B*N, L, 1)          timestamps for every channel.
            x_with_te:    (B*N, L, 1+te_dim)   channel value concatenated with its
                                                sinusoidal time encoding.
            mask_stacked: (B*N, L, 1)          1 = observed sample, 0 = missing.
        Returns:
            h_patches:    (B*N, P, hid_dim)    patch embeddings, one per channel.
            patch_centers:(N, P)               learned temporal centre of each patch,
                                                averaged across the batch dimension.
        """
        current_device = t_stacked.device
        B_N, L_obs_pad, _ = t_stacked.shape
        B = B_N // self.N

        # Evenly-spaced initial patch centres in [S/2, history - S/2].
        patch_centers = torch.linspace(
            self.S / 2, self.history - self.S / 2, self.P, device=current_device
        )                                                         

        # Each channel × patch pair learns an independent left-boundary shift
        # (delta) and log-width so patches can slide and stretch to fit the data.
        base_left_boundaries = (patch_centers - self.S / 2).unsqueeze(0) 
        t_left_n_p  = base_left_boundaries + self.delta_left_params        
        width_learned_n_p = torch.exp(self.raw_log_width_params) + 1e-6   
        t_right_n_p = t_left_n_p + width_learned_n_p                      

        # tau controls the sharpness of the soft patch boundary (sigmoid gate).
        # softplus keeps it strictly positive; a small floor avoids division issues.
        current_variable_taus = F.softplus(self.tau_params).unsqueeze(-1) + 1e-6  

        # Expand boundaries and taus from (N, P) → (B*N, P, 1) so they broadcast
        # against the observation dimension L.
        t_left_b_n  = t_left_n_p.unsqueeze(0).expand(B, -1, -1).reshape(B_N, self.P).unsqueeze(-1)
        t_right_b_n = t_right_n_p.unsqueeze(0).expand(B, -1, -1).reshape(B_N, self.P).unsqueeze(-1)
        taus_b_n    = current_variable_taus.unsqueeze(0).expand(B, -1, -1).reshape(B_N, 1).unsqueeze(-1)

        # Raw attention weight for observation l in patch p:
        #   w_{l,p} = σ((t_right_p - t_l) / τ) · σ((t_l - t_left_p) / τ)
        # This is ~1 when t_l is inside [t_left_p, t_right_p] and ~0 outside.
        t_raw_b_n  = t_stacked.transpose(-1, -2)                   
        weights_raw = (
            torch.sigmoid((t_right_b_n - t_raw_b_n) / taus_b_n) *
            torch.sigmoid((t_raw_b_n  - t_left_b_n) / taus_b_n)
        )                                                           

        # Zero out weights for missing observations so they do not pollute the patch.
        mask_b_n       = mask_stacked.transpose(-1, -2)            
        temporal_weights = weights_raw * mask_b_n                  

        # Normalised weighted average of features across the L observations.
        sum_weights          = temporal_weights.sum(dim=-1, keepdim=True) + 1e-9
        weighted_features_sum = torch.bmm(temporal_weights, x_with_te)   
        h_patches_avg        = weighted_features_sum / sum_weights         

        # Weighted energy of the signal VALUE only (first component of x_with_te).
        # E[x²] captures amplitude: oscillatory channels have mean ≈ 0 regardless
        # of amplitude, but E[x²] ≈ variance ∝ amplitude².  During apnea the
        # respiratory amplitude drops, so E[x²] drops from ~1 to ~0.
        value_only   = x_with_te[..., :1]                                
        weighted_energy = torch.bmm(temporal_weights, value_only ** 2)  
        h_energy     = weighted_energy / sum_weights                      

        # Concatenate [mean_value, mean_te, energy_value] for projection.
        h_patches_combined = torch.cat([h_patches_avg, h_energy], dim=-1) 

        # Project to hid_dim and apply a residual FFN + LayerNorm.
        h_patches_proj = self.projection_layer(h_patches_combined)       
        h_patches      = self.norm(h_patches_proj + self.ffn(h_patches_proj))

        # Return the geometric centre of each learned patch window.
        patch_centers = (t_left_n_p + t_right_n_p) / 2                  
        return h_patches, patch_centers
"""
    - From this point onward, the code is no longer adapted from the above stated credits.
"""


class FixedPatchAggregation(nn.Module):
    """
    Baseline counterpart to :class:`AttentionPatchAggregation`.

    Divides the observation window [0, history] into P equal-width,
    non-overlapping bins and averages the observations that fall into each
    bin.  Patch boundaries are deterministic and never updated by gradient
    descent, isolating the effect of adaptive vs. fixed patching.

    The projection head (Linear + residual FFN + LayerNorm) is identical to
    :class:`AttentionPatchAggregation` so model capacity is matched.

    Args:
        N:            Number of physiological channels.
        P:            Number of temporal patches to produce.
        te_dim:       Sinusoidal time-encoding dimension fed alongside the value.
        hid_dim:      Output embedding dimension for each patch.
        history:      Window length in the same time units as the timestamps.
        dropout_rate: Dropout inside the residual FFN.
    """

    def __init__(self, N: int, P: int, te_dim: int, hid_dim: int, history: float,
                 dropout_rate: float = 0.1, **_kwargs):
        super().__init__()
        self.N = N
        self.P = P
        self.history = history
        self.te_dim = te_dim
        self.feature_dim = 1 + te_dim

        # Fixed, evenly-spaced bin edges — never updated.
        edges = torch.linspace(0.0, history, P + 1)         
        self.register_buffer("bin_left", edges[:-1])          
        self.register_buffer("bin_right", edges[1:])          

        # Projection + FFN identical to AttentionPatchAggregation.
        self.projection_layer = nn.Linear(self.feature_dim + 1, hid_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hid_dim, hid_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hid_dim * 2, hid_dim),
        )
        self.norm = nn.LayerNorm(hid_dim)

    def forward(self, t_stacked, x_with_te, mask_stacked):
        """Same signature and return shapes as AttentionPatchAggregation.forward."""
        B_N, L, _ = t_stacked.shape

        # t_stacked: (B*N, L, 1) → (B*N, 1, L)  for broadcasting against P bins
        t = t_stacked.squeeze(-1).unsqueeze(1)                
        mask = mask_stacked.squeeze(-1).unsqueeze(1)          

        left = self.bin_left.view(1, self.P, 1)               
        right = self.bin_right.view(1, self.P, 1)             

        # Hard membership: 1 if t ∈ [left, right), 0 otherwise.
        # The last bin uses <= so observations at t=history are not dropped.
        in_bin = (t >= left) & (t < right)                    
        in_bin[:, -1] = in_bin[:, -1] | (t[:, 0] == right[0, -1, 0])
        membership = in_bin.float() * mask                    

        sum_weights = membership.sum(dim=-1, keepdim=True).clamp(min=1e-9)

        # Weighted (uniform within bin) average of features.
        weighted_features = torch.bmm(membership, x_with_te)  
        h_avg = weighted_features / sum_weights

        # Energy of the value channel (same as adaptive version).
        value_only = x_with_te[..., :1]                       
        weighted_energy = torch.bmm(membership, value_only ** 2)
        h_energy = weighted_energy / sum_weights               

        h_combined = torch.cat([h_avg, h_energy], dim=-1)     

        h_proj = self.projection_layer(h_combined)
        h_patches = self.norm(h_proj + self.ffn(h_proj))      

        # Fixed patch centres (deterministic).
        centers = ((self.bin_left + self.bin_right) / 2)       
        patch_centers = centers.unsqueeze(0).expand(self.N, -1)  
        return h_patches, patch_centers


class ChannelGATv2Layer(nn.Module):
    """
    Multi-head GATv2 over a fully-connected set of N physiological channels,
    backed by ``torch_geometric.nn.GATv2Conv``.

    Operates on flat node features ``(B*P*N, hid_dim)`` alongside a batched
    ``edge_index`` and ``edge_attr`` that carry the temporal patch-center
    encoding for every edge.  Returns the same flat shape.

    GATv2 scoring function (Brody et al., 2022,
    "How Attentive are Graph Attention Networks?"):

        e_ij^k = a^k · LeakyReLU( W_l^k·h_i + W_r^k·h_j + W_e^k·edge_attr_ij )

    ``W_l`` and ``W_r`` are separate learned projections, so the directed
    relationship ECG→SpO2 can differ from SpO2→ECG.  ``W_e`` projects the
    sinusoidal temporal encoding of the patch center into the attention space,
    so every edge knows *when* in the recording it is attending.

    Args:
        hid_dim:  Node feature / hidden dimension.
        te_dim:   Temporal encoding dimension (must match TimeEncoding output).
        n_heads:  Number of attention heads.
        dropout:  Dropout on attention weights (passed to GATv2Conv).
    """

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

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            x:          (B*P*N, hid_dim) flat node features.
            edge_index: (2, B*P*N*N)    batched fully-connected edge indices.
            edge_attr:  (B*P*N*N, te_dim) temporal encoding broadcast to all edges.
        Returns:
            (B*P*N, hid_dim)
        """
        return self.norm(self.conv(x, edge_index, edge_attr=edge_attr) + x)


class TemporalPatchAttention(nn.Module):
    """
    Self-attention over P temporal patch positions.

    Operates on shape ``(B*N, S, hid_dim)`` where S is either P (patches only)
    or P+1 (a CLS token prepended at index 0 by the caller).  Learnable patch
    positional embeddings are added to the **last** P positions, so a CLS token
    at index 0 is unaffected.

    Backed by ``nn.TransformerEncoderLayer`` (batch_first=True, post-norm) so
    PyTorch handles QKV projections, scaled dot-product attention, FFN, norms,
    and dropout internally.

    Args:
        n_patches: Number of temporal patch positions P.
        hid_dim:   Feature dimension.
        n_heads:   Number of attention heads; must divide hid_dim evenly.
        dropout:   Dropout probability applied after attention weights and FFN.
    """

    def __init__(
        self,
        n_patches: int,
        hid_dim: int,
        n_heads: int,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.n_patches = n_patches
        self.pos_emb = nn.Parameter(torch.zeros(1, n_patches, hid_dim))
        nn.init.trunc_normal_(self.pos_emb, std=0.02)

        self.encoder_layer = nn.TransformerEncoderLayer(
            d_model=hid_dim,
            nhead=n_heads,
            dim_feedforward=hid_dim * 4,
            dropout=dropout,
            batch_first=True,
            norm_first=False,
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """
        Args:
            h: (BN, S, hid_dim)  S == n_patches, or n_patches+1 if CLS prepended.
        Returns:
            (BN, S, hid_dim)
        """
        if h.size(1) > self.n_patches:
            h = torch.cat([h[:, :1], h[:, 1:] + self.pos_emb], dim=1)
        else:
            h = h + self.pos_emb
        return self.encoder_layer(h)


class TAGAT(nn.Module):
    """
    Temporal Adaptive Graph Attention Network for sleep apnea binary classification.

    Two-axis attention design applied in each of ``n_gat_layers`` paired blocks:

    * **Axis 1 — Channel GAT**: all N channels attend within the same patch
      ``(B*P, N, hid_dim)`` via ``ChannelGATv2Layer`` (GATv2 pairwise scoring).
    * **Axis 2 — Temporal Patch Attention**: all P patch positions attend within
      the same channel ``(B*N, P, hid_dim)`` via ``TemporalPatchAttention``.

    Window-level classification uses max-pooling over the per-patch logits.
    This mirrors the clinical AHI criterion: a single apnea event anywhere in
    the window is enough to flag the whole window as positive.

    Args:
        n_channels:   Number of physiological channels N.
        n_patches:    Number of temporal patches P.
        te_dim:       Sinusoidal time-encoding dimension (must be even).
        hid_dim:      Hidden / embedding dimension throughout the network.
        n_gat_heads:  Attention heads for both channel GAT and temporal attention.
        n_gat_layers: Number of paired (GAT, TemporalPatchAttention) blocks.
        history:      Length of the input window in the same time units as ``t``.
        dropout:      Dropout probability used everywhere.
        patch_stride: Initial patch width for ``AttentionPatchAggregation``
                      (``None`` → history / n_patches).
        patch_mode:   ``"adaptive"`` (default) uses learned soft boundaries;
                      ``"fixed"`` uses deterministic, non-overlapping bins.

    Returns:
        window_logit: (B,)   — unnormalised score for the whole window
                               (max over patch logits).
        patch_logits: (B, P) — per-patch unnormalised scores for auxiliary
                               supervision.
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
        use_temporal_attn: bool = True,
    ):
        super().__init__()
        self.n_channels = n_channels
        self.n_patches = n_patches
        self.patch_mode = patch_mode
        self.use_temporal_attn = use_temporal_attn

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
            [ChannelGATv2Layer(hid_dim, te_dim=te_dim, n_heads=n_gat_heads, dropout=dropout)
             for _ in range(n_gat_layers)]
        )

        idx = torch.arange(n_channels)
        self.register_buffer(
            '_edge_index_single',
            torch.stack([idx.repeat_interleave(n_channels), idx.repeat(n_channels)], dim=0),
        ) 

        if use_temporal_attn:
            self.temporal_layers = nn.ModuleList(
                [TemporalPatchAttention(
                    n_patches=n_patches,
                    hid_dim=hid_dim,
                    n_heads=n_gat_heads,
                    dropout=dropout,
                 )
                 for _ in range(n_gat_layers)]
            )
        else:
            self.temporal_layers = nn.ModuleList()

        # Attention pooling over patches — learns which patches matter
        # while keeping gradients flowing to all of them.
        self.pool_attn = nn.Sequential(
            nn.Linear(hid_dim, hid_dim // 2),
            nn.Tanh(),
            nn.Linear(hid_dim // 2, 1),
        )

        self.classifier = nn.Sequential(
            nn.Linear(hid_dim, hid_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hid_dim // 2, 1),
        )

    def forward(
        self, x: torch.Tensor, mask: torch.Tensor, t: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x:    (B, N, L)  channel values; 0-imputed where masked.
            mask: (B, N, L)  float, 1 = observed, 0 = missing.
            t:    (B, N, L)  timestamps in [0, history] (same for every channel).
        Returns:
            window_logit: (B,)   unnormalised score for the whole window.
            patch_logits: (B, P) unnormalised scores per temporal patch.
        """
        B, N, L = x.shape

        # Encode every raw timestamp as a sinusoidal vector so the model can
        # reason about when each sample was recorded, not just its value.
        te = self.time_encoder(t)                                  
        x_with_te = torch.cat([x.unsqueeze(-1), te], dim=-1)      

        t_stacked    = t.reshape(B * N, L, 1)
        x_te_stacked = x_with_te.reshape(B * N, L, 1 + self.time_encoder.te_dim)
        mask_stacked = mask.reshape(B * N, L, 1)

        h, patch_centers = self.patch_agg(t_stacked, x_te_stacked, mask_stacked)

        h = h.reshape(B, N, self.n_patches, -1)                   

        # Average patch centres across channels to get one representative time
        # per patch, then encode it sinusoidally.  This vector becomes the edge
        # attribute for every edge in that patch-graph so GATv2Conv's W_e can
        # learn how much each channel relationship matters at that moment in time.
        P = self.n_patches
        centers_mean = patch_centers.mean(dim=0)                   
        te_centers   = self.time_encoder(centers_mean)             

        # Build a batched edge_index by repeating the single fully-connected
        # N-node graph B*P times with per-graph node offsets, so all B*P
        # patch-graphs are treated as one large disconnected graph by PyG.
        N_sq    = N * N
        offsets = torch.arange(B * P, device=h.device) * N        
        edge_index = (
            self._edge_index_single                                
            .unsqueeze(0).expand(B * P, -1, -1)                   
            + offsets.view(-1, 1, 1)
        ).permute(1, 0, 2).reshape(2, -1)                         

        # Every edge in a given patch-graph carries the same temporal encoding.
        edge_attr = (
            te_centers                                             
            .unsqueeze(0).expand(B, -1, -1)                       
            .reshape(B * P, -1)                                   
            .unsqueeze(1).expand(-1, N_sq, -1)                    
            .reshape(B * P * N_sq, -1)                            
        )

        for gat, temp_attn in zip(self.gat_layers, self.temporal_layers):

            # Axis 1 — Channel GATv2
            # Each patch is an independent fully-connected graph of N channels.
            # PyG expects a flat node list, so we reshape to (B*P*N, hid_dim).
            h_flat = h.permute(0, 2, 1, 3).reshape(B * P * N, -1) 
            h_flat = gat(h_flat, edge_index, edge_attr)            
            h = h_flat.reshape(B, P, N, -1).permute(0, 2, 1, 3)   

            # Axis 2 — Temporal patch attention
            # Each channel's P patch embeddings attend to one another so the
            # model can learn temporal dependencies (e.g. SpO2 drops after apnea).
            h_bn = h.reshape(B * N, P, -1)                        
            h_bn = temp_attn(h_bn)                                
            h = h_bn.reshape(B, N, P, -1)                         

        # Mean over channels: fuse all physiological signals into one vector
        # per temporal patch before scoring.
        h_patch = h.mean(dim=1)                                    

        # Per-patch logits for auxiliary supervision during training.
        patch_logits = self.classifier(h_patch).squeeze(-1)        

        # Attention-weighted pooling over patches — learns to focus on the
        # most informative patches while keeping gradient flow to all of them.
        pool_w = F.softmax(self.pool_attn(h_patch).squeeze(-1), dim=-1)  
        window_logit = (patch_logits * pool_w).sum(dim=-1)               

        return window_logit, patch_logits
