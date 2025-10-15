"""
Module 3: Confidence-Aware Injection

Provides two modes for computing node-wise confidence scores:
1. kNN mode: Supervised label agreement
2. EMA mode: Exponential moving average pseudo-label agreement

All confidence values are stop-grad to prevent backprop influence.
"""

import torch
import torch.nn.functional as F
import numpy as np


def compute_confidence_knn(features, labels, labeled_mask, k=10):
    """
    Compute confidence based on kNN label agreement in feature space.

    For labeled nodes: c_i = (# neighbors with same label) / k
    For unlabeled nodes: c_i = 0.5 (neutral)

    Args:
        features: [N, d] node features (on GPU)
        labels: [N] labels (with unlabeled = -1 or any marker)
        labeled_mask: [N] bool mask (True for labeled nodes)
        k: number of neighbors

    Returns:
        c: [N] confidence scores (detached, stop-grad)
    """
    N = features.size(0)
    device = features.device

    # Initialize confidence to neutral
    c = torch.ones(N, device=device) * 0.5

    # Compute pairwise cosine similarity
    features_norm = F.normalize(features, p=2, dim=1)
    sim = features_norm @ features_norm.t()  # [N, N]

    # For each labeled node, find k nearest neighbors
    for i in range(N):
        if labeled_mask[i]:
            # Get k+1 nearest (including self)
            _, indices = torch.topk(sim[i], k + 1, largest=True)
            neighbors = indices[1:]  # Exclude self

            # Count neighbors with same label
            neighbor_labels = labels[neighbors]
            same_label = (neighbor_labels == labels[i]).sum().item()
            c[i] = same_label / k

    return c.detach()  # Stop-grad


class ConfidenceEMA:
    """
    Confidence based on EMA (Exponential Moving Average) pseudo-label agreement.

    Uses soft cosine similarity between current predictions and EMA predictions.
    Suitable for few-shot or unlabeled settings.

    NOTE: For subgraph training with variable batch sizes, this is a simplified
    per-batch confidence (not tracking individual nodes across batches).
    """

    def __init__(self, num_nodes, tau=0.9, temperature=1.0):
        """
        Args:
            num_nodes: Total number of nodes (not used in batch mode)
            tau: EMA momentum (default 0.9)
            temperature: Softmax temperature for soft agreement (default 1.0)
        """
        self.tau = tau
        self.temperature = temperature
        self.pred_ema = None  # Stores last batch EMA

    def update(self, current_logits, epoch):
        """
        Update confidence based on current model predictions.

        Computes soft agreement: cosine similarity between current and EMA predictions.

        c_i = cosine(softmax(logits_i / T), softmax(EMA(logits_i) / T))

        Warm-up: first 10 epochs clamp c to [0.5, 0.7]

        Args:
            current_logits: [batch_size, num_classes] raw model logits
            epoch: Current epoch number (for warm-up)

        Returns:
            c: [batch_size] confidence scores (detached, stop-grad)
        """
        current_probs = F.softmax(current_logits / self.temperature, dim=1)

        if self.pred_ema is None or self.pred_ema.size(0) != current_probs.size(0):
            # Initialize or reset EMA when batch size changes
            self.pred_ema = current_probs.detach()
            c = torch.ones(current_probs.size(0), device=current_probs.device) * 0.5
        else:
            # Update EMA (same batch size as last update)
            self.pred_ema = self.tau * self.pred_ema + (1 - self.tau) * current_probs.detach()

            # Compute cosine similarity between current and EMA
            ema_probs = F.softmax(self.pred_ema / self.temperature, dim=1)
            c = F.cosine_similarity(current_probs, ema_probs, dim=1)

            # Map [-1, 1] → [0, 1]
            c = (c + 1) / 2

            # Warm-up: clamp to [0.5, 0.7] for first 10 epochs
            if epoch < 10:
                c = torch.clamp(c, min=0.5, max=0.7)

        return c.detach()  # Stop-grad (critical!)

    def reset(self):
        """Reset EMA state (e.g., for new seed)"""
        self.pred_ema = None


def apply_confidence_gating(V, confidence, mode='multiply'):
    """
    Apply node-wise confidence gating to features.

    Args:
        V: [N, d] node features or embeddings
        confidence: [N] confidence scores (should already be detached)
        mode: 'multiply' (element-wise) or 'gate' (learned gate)

    Returns:
        V_gated: [N, d] confidence-weighted features
    """
    if mode == 'multiply':
        # Simple element-wise multiplication
        V_gated = confidence.unsqueeze(1) * V  # [N, 1] * [N, d]
    else:
        raise NotImplementedError(f"Mode {mode} not implemented")

    return V_gated


# Diagnostic: Compute confidence histogram
def confidence_histogram(c, num_bins=10):
    """
    Compute histogram of confidence values for logging.

    Args:
        c: [N] confidence scores
        num_bins: Number of histogram bins

    Returns:
        hist: dict with bin edges and counts
    """
    c_np = c.cpu().numpy()
    counts, bins = np.histogram(c_np, bins=num_bins, range=(0.0, 1.0))

    return {
        'bins': bins.tolist(),
        'counts': counts.tolist(),
        'mean': float(c_np.mean()),
        'std': float(c_np.std()),
        'min': float(c_np.min()),
        'max': float(c_np.max()),
    }
