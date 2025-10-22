#!/usr/bin/env python3
"""
Eigenvalue Distribution Analysis Script

Analyze eigenvalue spectra of condition Laplacians for different datasets
to determine optimal band cutoff points.

Usage:
    python analyze_eigenvalue_distribution.py --dataset Chameleon
    python analyze_eigenvalue_distribution.py --dataset Cora_ML
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from torch_geometric.datasets import Planetoid, WikipediaNetwork, Amazon, Actor
from torch_geometric.transforms import NormalizeFeatures
import os
import argparse


def get_homophily_ratio(edge_index, labels, num_nodes):
    """
    Compute edge homophily ratio.
    h = |{(u,v) ∈ E : y_u = y_v}| / |E|

    Args:
        edge_index: [2, num_edges] edge indices
        labels: [num_nodes] node labels
        num_nodes: number of nodes

    Returns:
        Homophily ratio in [0, 1]
    """
    # Count edges where source and target have same label
    same_label = (labels[edge_index[0]] == labels[edge_index[1]]).sum().item()
    total_edges = edge_index.size(1)

    if total_edges == 0:
        return 0.0

    return same_label / total_edges


def load_dataset(name):
    """Load dataset and return data object"""
    path = f'./data/{name}'

    if name in ['Cora', 'CiteSeer', 'PubMed']:
        dataset = Planetoid(root=path, name=name, transform=NormalizeFeatures())
    elif name in ['Chameleon', 'Squirrel']:
        dataset = WikipediaNetwork(root=path, name=name.lower(), transform=NormalizeFeatures())
    elif name in ['Photo', 'Computers']:
        dataset = Amazon(root=path, name=name, transform=NormalizeFeatures())
    elif name == 'Actor':
        dataset = Actor(root=path, transform=NormalizeFeatures())
    elif name == 'Cora_ML':
        # Custom loader for Cora_ML
        from torch_geometric.datasets import CitationFull
        dataset = CitationFull(root=path, name='Cora_ML', transform=NormalizeFeatures())
    elif name == 'DBLP':
        from torch_geometric.datasets import CitationFull
        dataset = CitationFull(root=path, name='DBLP', transform=NormalizeFeatures())
    else:
        raise ValueError(f"Unknown dataset: {name}")

    return dataset[0]


def compute_condition_laplacian(data, k=None, epsilon=1e-5):
    """
    Compute condition Laplacian using continuous soft-kernel method (Module 1)

    Returns:
        L_cond: Condition Laplacian [N, N]
        lambda_max: Maximum eigenvalue
    """
    print("Computing condition Laplacian (continuous soft-kernel)...")

    # Import similarity function
    import sys
    sys.path.append('.')
    from utils.normalize import similarity

    # Step 1: Compute cosine similarity
    S = similarity(data.x, data.x)  # [N, N]
    N = S.size(0)

    # Non-negative (clamp to [0, 1])
    S = torch.clamp(S, min=0.0, max=1.0)

    # Remove self-loops (diagonal = 0)
    S.fill_diagonal_(0)

    # Step 2: Sparsify with row-wise top-k
    if k is None:
        k = max(10, int(0.5 * np.log(N)))
    k = min(k, N - 1)  # Ensure k < N

    print(f"  N={N}, k={k}, Sparsity={k/N:.3f}")

    # Row-wise top-k
    topk_values, topk_indices = torch.topk(S, k, dim=1)

    # Create sparse weighted matrix
    W = torch.zeros_like(S)
    for i in range(N):
        W[i, topk_indices[i]] = topk_values[i]

    # Mutual kNN (symmetrize)
    W = (W + W.t()) / 2

    # Step 3: Symmetric normalization
    degree = W.sum(dim=1)
    degree = torch.clamp(degree, min=1e-12)  # Avoid division by zero

    D_inv_sqrt = torch.diag(1.0 / torch.sqrt(degree))
    W_normalized = D_inv_sqrt @ W @ D_inv_sqrt

    # Step 4: Laplacian construction
    L_cond = torch.eye(N, device=W.device) - W_normalized

    # Numerical stability
    L_cond = L_cond + epsilon * torch.eye(N, device=W.device)

    # Compute eigenvalues to get lambda_max
    eigenvalues = torch.linalg.eigvalsh(L_cond)
    lambda_max = eigenvalues.max().item()
    lambda_min = eigenvalues.min().item()

    print(f"  L_cond shape: {L_cond.shape}")
    print(f"  lambda_min: {lambda_min:.6f}")
    print(f"  lambda_max: {lambda_max:.6f}")

    if lambda_max > 2.5:
        print(f"  ⚠️  Warning: λ_max > 2.5, normalization may be unstable")
    if lambda_min < -1e-6:
        print(f"  ⚠️  Warning: Negative eigenvalue detected")

    return L_cond, lambda_max


def analyze_eigenvalue_distribution(L_cond, dataset_name, homophily):
    """
    Analyze eigenvalue distribution of condition Laplacian

    Args:
        L_cond: Condition Laplacian [N, N]
        dataset_name: Name of dataset
        homophily: Homophily ratio

    Returns:
        analysis: Dict with eigenvalues, energy distribution, suggested cutoffs
    """
    print("\n" + "="*60)
    print(f"Eigenvalue Distribution Analysis: {dataset_name}")
    print(f"Homophily: {homophily:.4f}")
    print("="*60)

    # Convert to dense if sparse
    if L_cond.is_sparse:
        L_dense = L_cond.to_dense()
    else:
        L_dense = L_cond

    # Compute eigenvalues
    print("Computing eigenvalues (this may take a while)...")
    eigenvalues = torch.linalg.eigvalsh(L_dense)  # Sorted ascending
    eigenvalues = eigenvalues.cpu().numpy()

    # Basic statistics
    print(f"\nEigenvalue Statistics:")
    print(f"  Min:    {eigenvalues.min():.6f}")
    print(f"  Max:    {eigenvalues.max():.6f}")
    print(f"  Mean:   {eigenvalues.mean():.6f}")
    print(f"  Median: {np.median(eigenvalues):.6f}")
    print(f"  Std:    {eigenvalues.std():.6f}")

    # Energy distribution
    energy = eigenvalues ** 2
    total_energy = energy.sum()
    cumsum_energy = np.cumsum(energy)

    # Find percentile cutoffs
    percentiles = [0.25, 0.33, 0.5, 0.67, 0.75]
    print(f"\nEnergy Percentile Cutoffs:")
    cutoffs = {}
    for p in percentiles:
        target_energy = p * total_energy
        idx = np.searchsorted(cumsum_energy, target_energy)
        cutoff = eigenvalues[idx]
        cutoffs[f"p{int(p*100)}"] = cutoff
        print(f"  {int(p*100):2d}%: λ = {cutoff:.4f}")

    # Fixed band energy distribution (current implementation)
    print(f"\nEnergy Distribution (Fixed Bands):")
    bands_fixed = [
        ("Low",  0.0, 0.5),
        ("Mid",  0.5, 1.5),
        ("High", 1.5, 2.0)
    ]
    for name, low, high in bands_fixed:
        mask = (eigenvalues >= low) & (eigenvalues < high)
        band_energy = energy[mask].sum()
        pct = 100 * band_energy / total_energy
        count = mask.sum()
        print(f"  {name:5s} [{low:.1f}, {high:.1f}): {pct:5.1f}% ({count:5d} eigvals)")

    # Proposed 2-band distribution
    print(f"\nEnergy Distribution (2-Band Fixed, cutoff=1.0):")
    bands_2 = [
        ("Low",  0.0, 1.0),
        ("High", 1.0, 2.0)
    ]
    for name, low, high in bands_2:
        mask = (eigenvalues >= low) & (eigenvalues < high)
        band_energy = energy[mask].sum()
        pct = 100 * band_energy / total_energy
        count = mask.sum()
        print(f"  {name:5s} [{low:.1f}, {high:.1f}): {pct:5.1f}% ({count:5d} eigvals)")

    # Suggested adaptive cutoff (50% energy)
    adaptive_cutoff = cutoffs['p50']
    print(f"\nSuggested Adaptive Cutoff (50% energy): λ = {adaptive_cutoff:.4f}")
    bands_adaptive = [
        ("Low",  0.0, adaptive_cutoff),
        ("High", adaptive_cutoff, 2.0)
    ]
    for name, low, high in bands_adaptive:
        mask = (eigenvalues >= low) & (eigenvalues < high)
        band_energy = energy[mask].sum()
        pct = 100 * band_energy / total_energy
        count = mask.sum()
        print(f"  {name:5s} [{low:.1f}, {high:.1f}): {pct:5.1f}% ({count:5d} eigvals)")

    analysis = {
        'eigenvalues': eigenvalues,
        'energy': energy,
        'cumsum_energy': cumsum_energy,
        'total_energy': total_energy,
        'cutoffs': cutoffs,
        'adaptive_cutoff': adaptive_cutoff,
        'dataset_name': dataset_name,
        'homophily': homophily
    }

    return analysis


def plot_distribution(analysis, output_dir='./eigenvalue_plots'):
    """
    Plot eigenvalue distribution and energy cumulative sum

    Args:
        analysis: Analysis dict from analyze_eigenvalue_distribution
        output_dir: Directory to save plots
    """
    os.makedirs(output_dir, exist_ok=True)

    eigenvalues = analysis['eigenvalues']
    energy = analysis['energy']
    cumsum_energy = analysis['cumsum_energy']
    total_energy = analysis['total_energy']
    dataset_name = analysis['dataset_name']
    homophily = analysis['homophily']
    adaptive_cutoff = analysis['adaptive_cutoff']

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Plot 1: Eigenvalue histogram
    ax = axes[0, 0]
    ax.hist(eigenvalues, bins=50, alpha=0.7, color='blue', edgecolor='black')
    ax.axvline(0.5, color='red', linestyle='--', label='Fixed cutoff (3-band): 0.5')
    ax.axvline(1.5, color='red', linestyle='--', label='Fixed cutoff (3-band): 1.5')
    ax.axvline(1.0, color='green', linestyle='--', label='Fixed cutoff (2-band): 1.0')
    ax.axvline(adaptive_cutoff, color='orange', linestyle='-', linewidth=2,
               label=f'Adaptive cutoff: {adaptive_cutoff:.2f}')
    ax.set_xlabel('Eigenvalue λ')
    ax.set_ylabel('Count')
    ax.set_title(f'Eigenvalue Distribution\n{dataset_name} (h={homophily:.3f})')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Plot 2: Energy distribution
    ax = axes[0, 1]
    ax.hist(eigenvalues, bins=50, weights=energy, alpha=0.7, color='green', edgecolor='black')
    ax.axvline(adaptive_cutoff, color='orange', linestyle='-', linewidth=2,
               label=f'Adaptive (50% energy): {adaptive_cutoff:.2f}')
    ax.set_xlabel('Eigenvalue λ')
    ax.set_ylabel('Energy (λ²)')
    ax.set_title('Energy Distribution')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Plot 3: Cumulative energy
    ax = axes[1, 0]
    ax.plot(eigenvalues, cumsum_energy / total_energy * 100, color='blue', linewidth=2)
    ax.axhline(50, color='orange', linestyle='--', label='50% energy')
    ax.axvline(adaptive_cutoff, color='orange', linestyle='-', linewidth=2,
               label=f'Adaptive cutoff: {adaptive_cutoff:.2f}')
    ax.axvline(1.0, color='green', linestyle='--', label='Fixed cutoff: 1.0')
    ax.set_xlabel('Eigenvalue λ')
    ax.set_ylabel('Cumulative Energy (%)')
    ax.set_title('Cumulative Energy Distribution')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Plot 4: Band energy comparison
    ax = axes[1, 1]

    # Fixed 3-band
    bands_fixed = [(0.0, 0.5), (0.5, 1.5), (1.5, 2.0)]
    energies_fixed = []
    for low, high in bands_fixed:
        mask = (eigenvalues >= low) & (eigenvalues < high)
        energies_fixed.append(100 * energy[mask].sum() / total_energy)

    # Fixed 2-band
    bands_2 = [(0.0, 1.0), (1.0, 2.0)]
    energies_2 = []
    for low, high in bands_2:
        mask = (eigenvalues >= low) & (eigenvalues < high)
        energies_2.append(100 * energy[mask].sum() / total_energy)

    # Adaptive 2-band
    bands_adaptive = [(0.0, adaptive_cutoff), (adaptive_cutoff, 2.0)]
    energies_adaptive = []
    for low, high in bands_adaptive:
        mask = (eigenvalues >= low) & (eigenvalues < high)
        energies_adaptive.append(100 * energy[mask].sum() / total_energy)

    x = np.arange(3)
    width = 0.25

    bars1 = ax.bar(x - width, energies_fixed, width, label='Fixed 3-band', alpha=0.8)
    bars2 = ax.bar(x[:2], energies_2, width, label='Fixed 2-band (cutoff=1.0)', alpha=0.8)
    bars3 = ax.bar(x[:2] + width, energies_adaptive, width,
                   label=f'Adaptive 2-band (cutoff={adaptive_cutoff:.2f})', alpha=0.8)

    ax.set_ylabel('Energy (%)')
    ax.set_title('Band Energy Comparison')
    ax.set_xticks(x)
    ax.set_xticklabels(['Low', 'Mid/High', 'High'])
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')

    # Add value labels on bars
    for bars in [bars1, bars2, bars3]:
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.1f}%', ha='center', va='bottom', fontsize=8)

    plt.tight_layout()

    output_path = os.path.join(output_dir, f'{dataset_name}_eigenvalue_analysis.png')
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"\nPlot saved to: {output_path}")

    plt.close()


def main():
    parser = argparse.ArgumentParser(description='Analyze eigenvalue distribution')
    parser.add_argument('--dataset', type=str, default='Chameleon',
                       choices=['Chameleon', 'Squirrel', 'Actor', 'Photo', 'Cora_ML', 'DBLP'],
                       help='Dataset name')
    parser.add_argument('--output_dir', type=str, default='./eigenvalue_plots',
                       help='Output directory for plots')
    args = parser.parse_args()

    # Load dataset
    print(f"Loading dataset: {args.dataset}...")
    data = load_dataset(args.dataset)
    print(f"  Nodes: {data.num_nodes}")
    print(f"  Edges: {data.num_edges}")
    print(f"  Features: {data.num_features}")

    # Compute homophily
    homophily = get_homophily_ratio(data.edge_index, data.y, data.num_nodes)
    print(f"  Homophily: {homophily:.4f}")

    # Compute condition Laplacian
    L_cond, lambda_max = compute_condition_laplacian(data)

    # Analyze distribution
    analysis = analyze_eigenvalue_distribution(L_cond, args.dataset, homophily)

    # Plot
    plot_distribution(analysis, args.output_dir)

    print("\n" + "="*60)
    print("Analysis complete!")
    print("="*60)


if __name__ == '__main__':
    main()
