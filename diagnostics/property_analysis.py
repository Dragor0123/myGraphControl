"""
Graph Property Analysis Module

Computes structural properties for graphs to identify systematic mismatches
between pre-training corpus and downstream tasks.

Required metrics:
1. Edge homophily ratio: h = |{(u,v) ∈ E : y_u = y_v}| / |E|
2. Conductance: φ(G) = min_S φ(S) where φ(S) = cut(S,S̄)/(min(vol(S),vol(S̄)))
3. Average clustering coefficient
4. Degree assortativity coefficient
5. Spectral gap (second smallest eigenvalue of Laplacian)
6. Effective diameter (90th percentile of shortest paths)
"""

import torch
import numpy as np
import networkx as nx
from torch_geometric.data import Data
from torch_geometric.utils import to_networkx, to_scipy_sparse_matrix
from scipy.sparse.linalg import eigsh
from scipy.stats import wasserstein_distance
from collections import defaultdict
import json
import os
from typing import Dict, List, Tuple, Optional
from tqdm import tqdm


class GraphPropertyAnalyzer:
    """Analyzer for computing and comparing graph structural properties."""

    def __init__(self, results_dir: str = "diagnostics/results/properties"):
        """
        Initialize the property analyzer.

        Args:
            results_dir: Directory to save computed properties
        """
        self.results_dir = results_dir
        os.makedirs(results_dir, exist_ok=True)
        self.properties_cache = {}

    def compute_homophily(self, data: Data) -> float:
        """
        Compute edge homophily ratio.

        h = |{(u,v) ∈ E : y_u = y_v}| / |E|

        Args:
            data: PyG Data object with edge_index and y (labels)

        Returns:
            Homophily ratio in [0, 1]
        """
        if not hasattr(data, 'y') or data.y is None:
            return np.nan

        edge_index = data.edge_index
        y = data.y

        # Count edges where source and target have same label
        same_label = (y[edge_index[0]] == y[edge_index[1]]).sum().item()
        total_edges = edge_index.size(1)

        if total_edges == 0:
            return np.nan

        return same_label / total_edges

    def compute_conductance(self, data: Data, num_samples: int = 100) -> float:
        """
        Compute approximate conductance using community-based sampling.

        φ(G) ≈ min_S φ(S) where φ(S) = cut(S,S̄) / min(vol(S), vol(S̄))

        Uses Louvain community detection to find meaningful cuts,
        combined with random sampling for robustness.

        Args:
            data: PyG Data object
            num_samples: Number of random subsets to sample

        Returns:
            Approximate minimum conductance
        """
        G = to_networkx(data, to_undirected=True)

        # Work with largest connected component only
        if not nx.is_connected(G):
            # Get largest connected component
            largest_cc = max(nx.connected_components(G), key=len)
            G = G.subgraph(largest_cc).copy()

        num_nodes = G.number_of_nodes()

        if num_nodes < 2:
            return np.nan

        # Ensure nodes are labeled 0, 1, 2, ...
        G = nx.convert_node_labels_to_integers(G)

        min_conductance = float('inf')
        valid_samples = 0

        # Strategy 1: Try community-based cuts
        try:
            import community as community_louvain
            # Louvain community detection
            partition = community_louvain.best_partition(G)
            communities = {}
            for node, comm_id in partition.items():
                if comm_id not in communities:
                    communities[comm_id] = []
                communities[comm_id].append(node)

            # Test conductance of each community
            for comm_nodes in communities.values():
                if len(comm_nodes) > 0 and len(comm_nodes) < num_nodes:
                    try:
                        cond = nx.conductance(G, comm_nodes)
                        if not np.isnan(cond) and not np.isinf(cond) and cond < min_conductance:
                            min_conductance = cond
                            valid_samples += 1
                    except:
                        pass
        except ImportError:
            pass  # python-louvain not installed, skip community detection

        # Strategy 2: Random walk based sampling (better than pure random)
        for _ in range(num_samples // 2):
            # Start from random node and do short random walk
            start_node = np.random.randint(0, num_nodes)
            current = start_node
            subset = {current}

            # Random walk to get connected subset
            walk_length = np.random.randint(10, min(50, num_nodes // 5))
            for _ in range(walk_length):
                neighbors = list(G.neighbors(current))
                if neighbors:
                    current = np.random.choice(neighbors)
                    subset.add(current)

            if len(subset) > 1 and len(subset) < num_nodes:
                try:
                    cond = nx.conductance(G, list(subset))
                    if not np.isnan(cond) and not np.isinf(cond) and cond < min_conductance:
                        min_conductance = cond
                        valid_samples += 1
                except:
                    pass

        # Strategy 3: Pure random sampling (for comparison)
        for _ in range(num_samples // 2):
            # Sample smaller subsets (10%-40% instead of 10%-90%)
            subset_size = np.random.randint(
                max(1, num_nodes // 10),
                max(2, 4 * num_nodes // 10)
            )
            subset = list(np.random.choice(num_nodes, subset_size, replace=False))

            try:
                cond = nx.conductance(G, subset)
                if not np.isnan(cond) and not np.isinf(cond) and cond < min_conductance:
                    min_conductance = cond
                    valid_samples += 1
            except:
                continue

        return min_conductance if min_conductance != float('inf') and valid_samples > 0 else np.nan

    def compute_clustering_coefficient(self, data: Data) -> float:
        """
        Compute average clustering coefficient.

        Args:
            data: PyG Data object

        Returns:
            Average clustering coefficient
        """
        G = to_networkx(data, to_undirected=True)

        try:
            return nx.average_clustering(G)
        except:
            return np.nan

    def compute_assortativity(self, data: Data) -> float:
        """
        Compute degree assortativity coefficient.

        Args:
            data: PyG Data object

        Returns:
            Degree assortativity coefficient
        """
        G = to_networkx(data, to_undirected=True)

        try:
            return nx.degree_assortativity_coefficient(G)
        except:
            return np.nan

    def compute_spectral_gap(self, data: Data) -> float:
        """
        Compute spectral gap (second smallest eigenvalue of Laplacian).

        Args:
            data: PyG Data object

        Returns:
            Second smallest eigenvalue (Fiedler value)
        """
        num_nodes = data.num_nodes

        if num_nodes < 2:
            return np.nan

        try:
            from scipy.sparse import csr_matrix, diags

            # Get sparse adjacency matrix
            edge_index = data.edge_index
            adj = to_scipy_sparse_matrix(edge_index, num_nodes=num_nodes)

            # Compute degree vector
            degrees = np.array(adj.sum(axis=1)).flatten()

            # Create sparse degree matrix and Laplacian
            D_sparse = diags(degrees, format='csr')
            L_sparse = D_sparse - adj  # Keep as sparse

            # Compute smallest eigenvalues using sparse solver
            if num_nodes > 100:
                try:
                    # eigsh for sparse matrices
                    eigenvalues = eigsh(L_sparse, k=min(10, num_nodes-2), which='SM',
                                       return_eigenvectors=False, maxiter=1000)
                    eigenvalues = np.sort(eigenvalues)
                except:
                    # Fallback to dense for problematic cases
                    L_dense = L_sparse.toarray()
                    eigenvalues = np.linalg.eigvalsh(L_dense)
            else:
                # For small graphs, use dense
                L_dense = L_sparse.toarray()
                eigenvalues = np.linalg.eigvalsh(L_dense)

            # Return second smallest eigenvalue (Fiedler value)
            # First eigenvalue should be ~0 (for connected graphs)
            if len(eigenvalues) > 1:
                # Filter out near-zero eigenvalues (numerical noise)
                non_zero_eigs = eigenvalues[eigenvalues > 1e-10]
                if len(non_zero_eigs) > 0:
                    return float(non_zero_eigs[0])  # Smallest non-zero = Fiedler value
                else:
                    return float(eigenvalues[1])  # Fallback
            else:
                return np.nan
        except Exception as e:
            return np.nan

    def compute_effective_diameter(self, data: Data, sample_size: int = 500) -> float:
        """
        Compute effective diameter (90th percentile of shortest paths).

        Args:
            data: PyG Data object
            sample_size: Number of node pairs to sample

        Returns:
            90th percentile of shortest path lengths
        """
        G = to_networkx(data, to_undirected=True)
        num_nodes = G.number_of_nodes()

        if num_nodes < 2:
            return np.nan

        # Sample node pairs
        sample_pairs = min(sample_size, num_nodes * (num_nodes - 1) // 2)
        path_lengths = []

        nodes = list(G.nodes())
        sampled = 0

        while sampled < sample_pairs:
            u, v = np.random.choice(nodes, 2, replace=False)
            try:
                length = nx.shortest_path_length(G, u, v)
                path_lengths.append(length)
                sampled += 1
            except nx.NetworkXNoPath:
                continue

        if not path_lengths:
            return np.nan

        return np.percentile(path_lengths, 90)

    def compute_all_properties(self, data: Data, graph_name: str) -> Dict[str, float]:
        """
        Compute all structural properties for a graph.

        Args:
            data: PyG Data object
            graph_name: Name identifier for the graph

        Returns:
            Dictionary of property names to values
        """
        properties = {
            'graph_name': graph_name,
            'num_nodes': data.num_nodes,
            'num_edges': data.edge_index.size(1) // 2,  # Undirected
            'homophily': self.compute_homophily(data),
            'conductance': self.compute_conductance(data),
            'clustering': self.compute_clustering_coefficient(data),
            'assortativity': self.compute_assortativity(data),
            'spectral_gap': self.compute_spectral_gap(data),
            'effective_diameter': self.compute_effective_diameter(data)
        }

        return properties

    def analyze_dataset(self, data: Data, dataset_name: str,
                       save_results: bool = True) -> Dict[str, float]:
        """
        Analyze a dataset and optionally cache results.

        Args:
            data: PyG Data object
            dataset_name: Name of the dataset
            save_results: Whether to save results to disk

        Returns:
            Dictionary of computed properties
        """
        print(f"Analyzing {dataset_name}...")

        properties = self.compute_all_properties(data, dataset_name)

        if save_results:
            filepath = os.path.join(self.results_dir, f"{dataset_name}_properties.json")
            with open(filepath, 'w') as f:
                json.dump(properties, f, indent=2)
            print(f"Saved properties to {filepath}")

        self.properties_cache[dataset_name] = properties
        return properties

    def load_properties(self, dataset_name: str) -> Optional[Dict[str, float]]:
        """
        Load cached properties from disk.

        Args:
            dataset_name: Name of the dataset

        Returns:
            Dictionary of properties or None if not found
        """
        filepath = os.path.join(self.results_dir, f"{dataset_name}_properties.json")

        if os.path.exists(filepath):
            with open(filepath, 'r') as f:
                properties = json.load(f)
            self.properties_cache[dataset_name] = properties
            return properties

        return None

    def compare_distributions(self, pretrain_props: List[Dict],
                            downstream_props: List[Dict]) -> Dict[str, float]:
        """
        Compare property distributions between pretrain and downstream graphs.

        Args:
            pretrain_props: List of property dicts for pretrain graphs
            downstream_props: List of property dicts for downstream graphs

        Returns:
            Dictionary of Wasserstein distances for each property
        """
        property_keys = ['homophily', 'conductance', 'clustering',
                        'assortativity', 'spectral_gap', 'effective_diameter']

        distances = {}

        for key in property_keys:
            pretrain_values = [p[key] for p in pretrain_props
                             if not np.isnan(p.get(key, np.nan))]
            downstream_values = [p[key] for p in downstream_props
                               if not np.isnan(p.get(key, np.nan))]

            if len(pretrain_values) > 0 and len(downstream_values) > 0:
                distances[key] = wasserstein_distance(pretrain_values,
                                                     downstream_values)
            else:
                distances[key] = np.nan

        return distances

    def identify_outliers(self, all_properties: List[Dict],
                         threshold: float = 2.0) -> List[str]:
        """
        Identify outlier graphs based on property z-scores.

        Args:
            all_properties: List of property dicts
            threshold: Z-score threshold for outlier detection

        Returns:
            List of outlier graph names
        """
        property_keys = ['homophily', 'conductance', 'clustering',
                        'assortativity', 'spectral_gap', 'effective_diameter']

        outliers = set()

        for key in property_keys:
            values = [p[key] for p in all_properties
                     if not np.isnan(p.get(key, np.nan))]

            if len(values) > 2:
                mean = np.mean(values)
                std = np.std(values)

                if std > 0:
                    for p in all_properties:
                        if not np.isnan(p.get(key, np.nan)):
                            z_score = abs((p[key] - mean) / std)
                            if z_score > threshold:
                                outliers.add(p['graph_name'])

        return list(outliers)

    def generate_summary_table(self, properties_list: List[Dict]) -> str:
        """
        Generate a formatted summary table of properties.

        Args:
            properties_list: List of property dictionaries

        Returns:
            Formatted string table
        """
        header = ("Dataset".ljust(20) + " | " +
                 "Homophily".ljust(10) + " | " +
                 "Conductance".ljust(12) + " | " +
                 "Clustering".ljust(11) + " | " +
                 "Assortativity".ljust(14) + " | " +
                 "Spectral_Gap".ljust(13) + " | " +
                 "Diameter".ljust(9))

        separator = "-" * len(header)

        rows = [header, separator]

        for props in properties_list:
            row = (f"{props['graph_name'][:19]}".ljust(20) + " | " +
                  f"{props.get('homophily', np.nan):.2f}".ljust(10) + " | " +
                  f"{props.get('conductance', np.nan):.2f}".ljust(12) + " | " +
                  f"{props.get('clustering', np.nan):.2f}".ljust(11) + " | " +
                  f"{props.get('assortativity', np.nan):.2f}".ljust(14) + " | " +
                  f"{props.get('spectral_gap', np.nan):.2f}".ljust(13) + " | " +
                  f"{props.get('effective_diameter', np.nan):.1f}".ljust(9))
            rows.append(row)

        return "\n".join(rows)
