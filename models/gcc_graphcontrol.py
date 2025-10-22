from typing import Any, Mapping
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GINConv
from torch_geometric.nn import global_mean_pool, global_add_pool, global_max_pool
from utils.register import register
import copy
from .gcc import GCC
from .filters import BandGatingFilter, BandGatingFilter2Band
from utils.confidence import ConfidenceEMA, compute_confidence_knn, apply_confidence_gating

@register.model_register
class GCC_GraphControl(nn.Module):

    def __init__(
        self,
        **kwargs
    ):
        super(GCC_GraphControl, self).__init__()
        input_dim = kwargs['positional_embedding_size']
        hidden_size = kwargs['node_hidden_dim']
        output_dim = kwargs['num_classes']
        num_nodes = kwargs.get('num_nodes', 1000)  # For EMA initialization

        # Extract Module 2-5 kwargs (not for GCC)
        self.use_band_gate = kwargs.pop('band_gate', False)
        cheb_k = kwargs.pop('cheb_k', 3)
        self.alpha_high_max = kwargs.pop('alpha_high_max', None)
        norm_per_band = kwargs.pop('norm_per_band', False)

        # Module 2: Band-Gating mode selection (2-band vs 3-band)
        self.band_mode = kwargs.pop('band_mode', '2band')  # '2band' or '3band'
        self.adaptive_cutoff = kwargs.pop('adaptive_cutoff', True)  # Adaptive vs fixed cutoff
        self.fixed_cutoff = kwargs.pop('fixed_cutoff', 1.0)  # Fixed cutoff value (if adaptive=False)
        self.adaptive_percentile = kwargs.pop('adaptive_percentile', 0.5)  # Energy percentile for adaptive cutoff

        # Module 3: Confidence
        self.confidence_mode = kwargs.pop('confidence', 'none')
        self.conf_k = kwargs.pop('conf_k', 10)
        self.conf_tau = kwargs.pop('conf_tau', 0.9)
        self.conf_warmup = kwargs.pop('conf_warmup', 10)
        _ = kwargs.pop('num_nodes', None)  # Remove num_nodes before passing to GCC

        self.encoder = GCC(**kwargs)
        self.trainable_copy = copy.deepcopy(self.encoder)

        self.zero_conv1 = torch.nn.Linear(input_dim, input_dim)
        self.zero_conv2 = torch.nn.Linear(hidden_size, hidden_size)

        self.linear_classifier = torch.nn.Linear(hidden_size, output_dim)

        with torch.no_grad():
            self.zero_conv1.weight = torch.nn.Parameter(torch.zeros(input_dim, input_dim))
            self.zero_conv1.bias = torch.nn.Parameter(torch.zeros(input_dim))
            self.zero_conv2.weight = torch.nn.Parameter(torch.zeros(hidden_size, hidden_size))
            self.zero_conv2.bias = torch.nn.Parameter(torch.zeros(hidden_size))

        self.prompt = torch.nn.Parameter(torch.normal(mean=0, std=0.01, size=(1, input_dim)))

        # Band-gating (Module 2)
        if self.use_band_gate:
            if self.band_mode == '2band':
                # New 2-band filter with adaptive/fixed cutoff
                self.band_filter = BandGatingFilter2Band(
                    hidden_dim=hidden_size,
                    cheb_k=cheb_k,
                    norm_per_band=norm_per_band,
                    adaptive=self.adaptive_cutoff,
                    fixed_cutoff=self.fixed_cutoff,
                    adaptive_percentile=self.adaptive_percentile
                )
                cutoff_mode = f"adaptive (p={self.adaptive_percentile})" if self.adaptive_cutoff else f"fixed={self.fixed_cutoff}"
                norm_mode = "per-band" if norm_per_band else "post-agg"
                print(f"[Band-Gating-2Band] K={cheb_k}, cutoff={cutoff_mode}, norm={norm_mode}, alpha_high_max={self.alpha_high_max}")
            else:
                # Legacy 3-band filter
                self.band_filter = BandGatingFilter(hidden_dim=hidden_size, cheb_k=cheb_k, norm_per_band=norm_per_band)
                norm_mode = "per-band" if norm_per_band else "post-agg"
                print(f"[Band-Gating-3Band] K={cheb_k}, norm={norm_mode}, alpha_high_max={self.alpha_high_max}")

        # Confidence (Module 3)
        if self.confidence_mode == 'ema':
            self.confidence_ema = ConfidenceEMA(
                num_nodes=num_nodes,
                tau=self.conf_tau,
                temperature=1.0
            )
            print(f"[Confidence-EMA] Enabled with tau={self.conf_tau}, warmup={self.conf_warmup}")
        elif self.confidence_mode == 'knn':
            print(f"[Confidence-kNN] Enabled with k={self.conf_k}")
        else:
            self.confidence_ema = None
    
    def forward(self, x, edge_index, edge_weight=None, frozen=False, **kwargs):
        raise NotImplementedError('Please use --subsampling')
    
    def reset_classifier(self):
        self.linear_classifier.reset_parameters()
    
    def forward_subgraph(self, x, x_sim, edge_index, batch, root_n_id,
                         L_cond_subgraph=None, lambda_max=None,
                         labels=None, epoch=0,
                         edge_weight=None, frozen=False,
                         return_base_control=False, **kwargs):
        """
        Forward pass for subgraph

        Args:
            x: Node features [N_sub, d]
            x_sim: Positional encoding from condition graph [N_sub, d]
            edge_index: Subgraph edges [2, E_sub]
            batch: Batch assignment [N_sub]
            root_n_id: Root node indices [batch_size]
            L_cond_subgraph: Optional condition Laplacian for band-gating [N_sub, N_sub]
            lambda_max: Optional max eigenvalue of L_cond (for scaling)
            labels: Optional labels [batch_size] for kNN confidence (Module 3)
            epoch: Current epoch number for EMA warm-up (Module 3)
            frozen: Whether to freeze encoder (always True in current usage)
            return_base_control: If True, return (Z_base, Z_control) for Module 5 losses

        Returns:
            If return_base_control=False (default):
                logits: Class predictions [batch_size, num_classes]
                alphas: Band gate values [3] if band-gating enabled, else None
                confidence: Mean confidence [scalar] if confidence enabled, else None
            If return_base_control=True:
                Z_base: Base predictions before control [batch_size, num_classes]
                Z_control: Controlled predictions [batch_size, num_classes]
                alphas: Band gate values [3] if band-gating enabled, else None
                confidence: Mean confidence [scalar] if confidence enabled, else None
        """
        alphas = None  # Default return
        mean_confidence = None
        band_stats = None  # For band-gating statistics

        if frozen:
            with torch.no_grad():
                self.encoder.eval()
                out = self.encoder.forward_subgraph(x, edge_index, batch, root_n_id)

            x_down = self.zero_conv1(x_sim)
            x_down = x_down + x

            # Get node embeddings for band-gating (Module 2)
            if self.use_band_gate and L_cond_subgraph is not None:
                # Use forward_subgraph_with_nodes to get both pooled and node embeddings
                _, node_h = self.trainable_copy.forward_subgraph_with_nodes(
                    x_down, edge_index, batch, root_n_id
                )

                # Apply band-gating to node embeddings [N_sub, hidden]
                if self.band_mode == '2band':
                    # 2-band filter returns 4 values
                    node_h_gated, alphas, band_stats, cutoff_info = self.band_filter(
                        L_cond_subgraph,
                        node_h,
                        lambda_max=lambda_max,
                        alpha_high_max=self.alpha_high_max
                    )
                    # Log cutoff info on first batch
                    if hasattr(self, '_first_batch_logged') == False:
                        self._first_batch_logged = True
                        print(f"  [2-Band Cutoff] λ={cutoff_info['cutoff']:.4f}, "
                              f"energy=({cutoff_info['energy_split'][0]:.1f}%, {cutoff_info['energy_split'][1]:.1f}%)")
                else:
                    # 3-band filter returns 3 values
                    node_h_gated, alphas, band_stats = self.band_filter(
                        L_cond_subgraph,
                        node_h,
                        lambda_max=lambda_max,
                        alpha_high_max=self.alpha_high_max
                    )

                # Pool gated node embeddings to graph-level
                x_down = global_add_pool(node_h_gated, batch)
            else:
                # Original path: no band-gating
                x_down = self.trainable_copy.forward_subgraph(x_down, edge_index, batch, root_n_id)

            # Module 3: Confidence-aware gating (applied to graph-level features)
            if self.confidence_mode != 'none':
                if self.confidence_mode == 'knn' and labels is not None:
                    # kNN mode: compute from features + labels
                    # Need to expand labels to node-level, but we only have graph-level labels
                    # For now, use graph-level features x_down directly
                    # TODO: This needs full-graph context, skip for subgraph mode
                    c = torch.ones(x_down.size(0), device=x_down.device)  # Neutral fallback
                elif self.confidence_mode == 'ema':
                    # EMA mode: compute from current model predictions
                    # Get logits before confidence gating
                    logits_base = self.linear_classifier(out + x_down)
                    # Subsample to batch (root nodes only)
                    c = self.confidence_ema.update(logits_base, epoch)
                else:
                    c = torch.ones(x_down.size(0), device=x_down.device)

                # Apply confidence gating
                x_down = apply_confidence_gating(x_down, c, mode='multiply')
                mean_confidence = c.mean().item()

            x_down = self.zero_conv2(x_down)

            out = x_down + out
        else:
            raise NotImplementedError('Please freeze pre-trained models')

        # For Module 5: return base and control predictions + node embeddings for spectral loss
        if return_base_control:
            # Z_base: just frozen encoder output (graph-level)
            with torch.no_grad():
                self.encoder.eval()
                out_base_only = self.encoder.forward_subgraph(x, edge_index, batch, root_n_id)
            Z_base = self.linear_classifier(out_base_only)
            Z_control = self.linear_classifier(out)

            # Get node-level embeddings for spectral loss
            # Base embeddings: from frozen encoder
            with torch.no_grad():
                _, node_h_base = self.encoder.forward_subgraph_with_nodes(x, edge_index, batch, root_n_id)

            # Control embeddings: Already computed during forward (from band-gating path or trainable_copy)
            x_down_for_nodes = self.zero_conv1(x_sim) + x
            _, node_h_control = self.trainable_copy.forward_subgraph_with_nodes(
                x_down_for_nodes, edge_index, batch, root_n_id
            )

            # Return predictions + node embeddings as tuple
            return Z_base, Z_control, node_h_base, node_h_control, alphas, mean_confidence, band_stats

        logits = self.linear_classifier(out)

        # Return tuple (logits, alphas, mean_confidence, band_stats)
        return logits, alphas, mean_confidence, band_stats