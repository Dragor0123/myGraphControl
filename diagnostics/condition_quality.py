"""
Condition Quality Analysis Module

Analyzes the quality and effectiveness of feature-based conditions in capturing
relevant structural information for different types of graphs.

Key measurements:
1. Overlap between feature-based adjacency A' and true adjacency A
2. Spectral alignment between Laplacian eigenspaces
3. Message passing simulation differences
4. Gradient flow analysis during fine-tuning
"""

import torch
import numpy as np
from torch_geometric.data import Data
from torch_geometric.utils import to_scipy_sparse_matrix, to_dense_adj
from scipy.sparse.linalg import eigsh
from scipy.stats import entropy
from typing import Dict, List, Tuple, Optional
import json
import os


class ConditionQualityAnalyzer:
    """Analyzer for evaluating condition quality in GraphControl."""

    def __init__(self, results_dir: str = "diagnostics/results/properties"):
        """
        Initialize the condition quality analyzer.

        Args:
            results_dir: Directory to save analysis results
        """
        self.results_dir = results_dir
        os.makedirs(results_dir, exist_ok=True)
        self.condition_logs = []
        self.gradient_logs = []

    def compute_adjacency_alignment(self, true_edge_index: torch.Tensor,
                                   condition_edge_index: torch.Tensor,
                                   num_nodes: int) -> Dict[str, float]:
        """
        Compute alignment metrics between true and condition-based adjacency.

        Metrics:
        - Precision: TP / (TP + FP)
        - Recall: TP / (TP + FN)
        - F1-score: 2 * (Precision * Recall) / (Precision + Recall)
        - Jaccard similarity

        Args:
            true_edge_index: Ground truth edge indices
            condition_edge_index: Condition-based edge indices
            num_nodes: Number of nodes in the graph

        Returns:
            Dictionary of alignment metrics
        """
        # Convert to edge sets
        true_edges = set(
            tuple(edge) for edge in true_edge_index.t().cpu().numpy()
        )
        cond_edges = set(
            tuple(edge) for edge in condition_edge_index.t().cpu().numpy()
        )

        # Compute set overlaps
        tp = len(true_edges & cond_edges)  # True positives
        fp = len(cond_edges - true_edges)  # False positives
        fn = len(true_edges - cond_edges)  # False negatives

        # Compute metrics
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
        jaccard = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0.0

        return {
            'edge_precision': precision,
            'edge_recall': recall,
            'edge_f1': f1,
            'edge_jaccard': jaccard
        }

    def compute_spectral_distance(self, true_edge_index: torch.Tensor,
                                  condition_edge_index: torch.Tensor,
                                  num_nodes: int,
                                  k: int = 10) -> Dict[str, float]:
        """
        Compute spectral distance between true and condition-based graphs.

        Args:
            true_edge_index: Ground truth edge indices
            condition_edge_index: Condition-based edge indices
            num_nodes: Number of nodes
            k: Number of eigenvalues to compare

        Returns:
            Dictionary with spectral distance metrics
        """
        try:
            # Get sparse Laplacian matrices
            true_adj = to_scipy_sparse_matrix(true_edge_index, num_nodes=num_nodes)
            cond_adj = to_scipy_sparse_matrix(condition_edge_index, num_nodes=num_nodes)

            # Compute Laplacians
            true_degrees = np.array(true_adj.sum(axis=1)).flatten()
            cond_degrees = np.array(cond_adj.sum(axis=1)).flatten()

            true_L = np.diag(true_degrees) - true_adj.toarray()
            cond_L = np.diag(cond_degrees) - cond_adj.toarray()

            # Compute eigenvalues
            k_actual = min(k, num_nodes - 2)
            if k_actual < 2:
                return {'eigenvalue_distance': np.nan, 'spectral_norm_diff': np.nan}

            if num_nodes > 100:
                true_eigenvalues = eigsh(true_L, k=k_actual, which='SM',
                                        return_eigenvectors=False)
                cond_eigenvalues = eigsh(cond_L, k=k_actual, which='SM',
                                        return_eigenvectors=False)
            else:
                true_eigenvalues = np.linalg.eigvalsh(true_L)[:k_actual]
                cond_eigenvalues = np.linalg.eigvalsh(cond_L)[:k_actual]

            # Sort eigenvalues
            true_eigenvalues = np.sort(true_eigenvalues)
            cond_eigenvalues = np.sort(cond_eigenvalues)

            # Compute distances
            eigenvalue_distance = np.linalg.norm(true_eigenvalues - cond_eigenvalues)
            spectral_norm_diff = np.abs(true_eigenvalues[-1] - cond_eigenvalues[-1])

            return {
                'eigenvalue_distance': float(eigenvalue_distance),
                'spectral_norm_diff': float(spectral_norm_diff)
            }

        except Exception as e:
            return {'eigenvalue_distance': np.nan, 'spectral_norm_diff': np.nan}

    def simulate_message_passing(self, x: torch.Tensor, edge_index: torch.Tensor,
                                num_steps: int = 3) -> torch.Tensor:
        """
        Simulate k-step message passing on a graph.

        Args:
            x: Node features [num_nodes, feature_dim]
            edge_index: Edge indices
            num_steps: Number of message passing steps

        Returns:
            Final node representations after k steps
        """
        h = x.clone()
        num_nodes = x.size(0)

        # Compute normalized adjacency
        edge_weight = torch.ones(edge_index.size(1), device=x.device)
        deg = torch.zeros(num_nodes, device=x.device)
        deg.scatter_add_(0, edge_index[0], edge_weight)
        deg_inv_sqrt = deg.pow(-0.5)
        deg_inv_sqrt[deg_inv_sqrt == float('inf')] = 0

        # Normalize
        edge_weight = deg_inv_sqrt[edge_index[0]] * edge_weight * deg_inv_sqrt[edge_index[1]]

        # Message passing
        for _ in range(num_steps):
            h_new = torch.zeros_like(h)
            h_new.scatter_add_(0, edge_index[1].unsqueeze(1).expand(-1, h.size(1)),
                              h[edge_index[0]] * edge_weight.unsqueeze(1))
            h = h_new

        return h

    def compute_diffusion_divergence(self, x: torch.Tensor,
                                    true_edge_index: torch.Tensor,
                                    condition_edge_index: torch.Tensor,
                                    num_steps: int = 3) -> float:
        """
        Compute KL divergence between message passing on true vs condition graphs.

        Args:
            x: Node features
            true_edge_index: Ground truth edges
            condition_edge_index: Condition-based edges
            num_steps: Number of message passing steps

        Returns:
            Average KL divergence across nodes
        """
        # Simulate message passing on both graphs
        true_diffusion = self.simulate_message_passing(x, true_edge_index, num_steps)
        cond_diffusion = self.simulate_message_passing(x, condition_edge_index, num_steps)

        # Normalize to probability distributions
        true_diffusion = torch.softmax(true_diffusion, dim=1)
        cond_diffusion = torch.softmax(cond_diffusion, dim=1)

        # Compute KL divergence for each node
        kl_divs = []
        for i in range(x.size(0)):
            p = true_diffusion[i].cpu().numpy()
            q = cond_diffusion[i].cpu().numpy()

            # Add small epsilon for numerical stability
            p = p + 1e-10
            q = q + 1e-10
            p = p / p.sum()
            q = q / q.sum()

            kl_div = entropy(p, q)
            if not np.isnan(kl_div) and not np.isinf(kl_div):
                kl_divs.append(kl_div)

        return float(np.mean(kl_divs)) if kl_divs else np.nan

    def log_condition(self, condition: torch.Tensor, step: int):
        """
        Log condition tensor during training.

        Args:
            condition: Condition tensor
            step: Training step
        """
        self.condition_logs.append({
            'step': step,
            'condition_norm': condition.norm().item(),
            'condition_mean': condition.mean().item(),
            'condition_std': condition.std().item()
        })

    def log_gradients(self, gradients: Dict[str, torch.Tensor], step: int):
        """
        Log gradient statistics during training.

        Args:
            gradients: Dictionary of parameter names to gradients
            step: Training step
        """
        grad_stats = {'step': step}

        for name, grad in gradients.items():
            if grad is not None:
                grad_stats[f'{name}_norm'] = grad.norm().item()
                grad_stats[f'{name}_mean'] = grad.mean().item()
                grad_stats[f'{name}_std'] = grad.std().item()

        self.gradient_logs.append(grad_stats)

    def analyze_gradient_flow(self) -> Dict[str, float]:
        """
        Analyze gradient flow patterns from logged gradients.

        Returns:
            Dictionary of gradient flow statistics
        """
        if not self.gradient_logs:
            return {}

        # Extract gradient norms over time
        norm_keys = [k for k in self.gradient_logs[0].keys()
                    if k.endswith('_norm') and k != 'step']

        stats = {}
        for key in norm_keys:
            norms = [log[key] for log in self.gradient_logs if key in log]

            if norms:
                stats[f'{key}_mean'] = np.mean(norms)
                stats[f'{key}_std'] = np.std(norms)
                stats[f'{key}_max'] = np.max(norms)
                stats[f'{key}_min'] = np.min(norms)

                # Check for vanishing/exploding gradients
                if np.mean(norms) < 1e-5:
                    stats[f'{key}_vanishing'] = True
                elif np.mean(norms) > 1e3:
                    stats[f'{key}_exploding'] = True

        return stats

    def compute_all_metrics(self, x: torch.Tensor,
                           true_edge_index: torch.Tensor,
                           condition_edge_index: torch.Tensor,
                           graph_name: str) -> Dict[str, float]:
        """
        Compute all condition quality metrics.

        Args:
            x: Node features
            true_edge_index: Ground truth edges
            condition_edge_index: Condition-based edges
            graph_name: Name of the graph

        Returns:
            Dictionary of all metrics
        """
        num_nodes = x.size(0)

        metrics = {'graph_name': graph_name}

        # Adjacency alignment
        adj_metrics = self.compute_adjacency_alignment(
            true_edge_index, condition_edge_index, num_nodes
        )
        metrics.update(adj_metrics)

        # Spectral distance
        spectral_metrics = self.compute_spectral_distance(
            true_edge_index, condition_edge_index, num_nodes
        )
        metrics.update(spectral_metrics)

        # Diffusion divergence
        diffusion_kl = self.compute_diffusion_divergence(
            x, true_edge_index, condition_edge_index
        )
        metrics['diffusion_kl'] = diffusion_kl

        return metrics

    def save_results(self, results: Dict, filename: str):
        """
        Save analysis results to disk.

        Args:
            results: Results dictionary
            filename: Output filename
        """
        filepath = os.path.join(self.results_dir, filename)
        with open(filepath, 'w') as f:
            json.dump(results, f, indent=2)

    def generate_summary_table(self, metrics_list: List[Dict]) -> str:
        """
        Generate formatted summary table of condition quality metrics.

        Args:
            metrics_list: List of metric dictionaries

        Returns:
            Formatted string table
        """
        header = ("Dataset".ljust(15) + " | " +
                 "Edge_Precision".ljust(15) + " | " +
                 "Edge_Recall".ljust(12) + " | " +
                 "Spectral_Distance".ljust(18) + " | " +
                 "Diffusion_KL".ljust(13) + " | " +
                 "Gradient_Norm".ljust(14))

        separator = "-" * len(header)
        rows = [header, separator]

        for metrics in metrics_list:
            row = (f"{metrics.get('graph_name', 'Unknown')[:14]}".ljust(15) + " | " +
                  f"{metrics.get('edge_precision', np.nan):.2f}".ljust(15) + " | " +
                  f"{metrics.get('edge_recall', np.nan):.2f}".ljust(12) + " | " +
                  f"{metrics.get('eigenvalue_distance', np.nan):.2f}".ljust(18) + " | " +
                  f"{metrics.get('diffusion_kl', np.nan):.2f}".ljust(13) + " | " +
                  f"{metrics.get('gradient_norm', np.nan):.2f}".ljust(14))
            rows.append(row)

        return "\n".join(rows)
