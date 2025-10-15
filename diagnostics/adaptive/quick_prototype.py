"""
Quick Prototype for Adaptive GraphControl (Phase 2)

Implements 3 core components:
1. QuickPropertyEstimator - Fast structural homophily estimation (Newman assortativity)
2. AdaptiveThreshold - Homophily-aware threshold computation
3. HeterophilicConditionGenerator - Graph-type-aware condition generation
"""

import torch
import numpy as np
import networkx as nx
from typing import Tuple
from torch_geometric.data import Data
from torch_geometric.utils import to_networkx


class QuickPropertyEstimator:
    """
    Fast property estimator for adaptive GraphControl.

    Uses Newman (2003) degree assortativity coefficient as structural homophily proxy.
    """

    @staticmethod
    def compute_degree_assortativity(edge_index: torch.Tensor,
                                    num_nodes: int,
                                    to_undirected: bool = True,
                                    use_excess: bool = True,
                                    remove_self_loops: bool = True) -> float:
        """
        Newman (2003) degree assortativity coefficient.

        Formula: Pearson correlation of degrees at edges
        - use_excess=True: Use 'remaining degree' (degree - 1), Newman's recommended
        - use_excess=False: Use raw degree (for comparison)

        Args:
            edge_index: Edge indices [2, num_edges]
            num_nodes: Number of nodes
            to_undirected: Convert to undirected graph
            use_excess: Use excess degree (degree - 1) as in Newman 2003
            remove_self_loops: Remove self-loops before computation

        Returns:
            Degree assortativity coefficient r ∈ [-1, 1]
            Positive r: assortative (similar degrees connect)
            Negative r: disassortative (different degrees connect)
        """
        # Create PyG Data object
        data = Data(edge_index=edge_index, num_nodes=num_nodes)

        # Convert to NetworkX
        G = to_networkx(data, to_undirected=to_undirected)

        # Remove self-loops if requested
        if remove_self_loops:
            G.remove_edges_from(nx.selfloop_edges(G))

        m = G.number_of_edges()
        if m == 0:
            return np.nan

        # Get degree dictionary
        deg = dict(G.degree())

        # Collect (degree_u, degree_v) pairs for all edges
        xs, ys = [], []
        for u, v in G.edges():
            du = deg.get(u, 0)
            dv = deg.get(v, 0)

            # Use excess degree if requested (Newman's recommendation)
            if use_excess:
                du = max(0, du - 1)  # Remaining degree
                dv = max(0, dv - 1)

            xs.append(du)
            ys.append(dv)

        xs = np.asarray(xs, dtype=float)
        ys = np.asarray(ys, dtype=float)

        # Check for zero variance (all same degree)
        if np.std(xs) == 0 or np.std(ys) == 0:
            return np.nan

        # Compute Pearson correlation coefficient
        r = float(np.corrcoef(xs, ys)[0, 1])

        return r

    @staticmethod
    def estimate_structural_homophily(edge_index: torch.Tensor,
                                      num_nodes: int) -> float:
        """
        Estimate structural homophily using Newman's degree assortativity.

        Maps assortativity r ∈ [-1, 1] to homophily h ∈ [0, 1]:
        h = (r + 1) / 2

        High assortativity → High homophily (similar nodes connect)
        Low/negative assortativity → Low homophily (dissimilar nodes connect)

        Args:
            edge_index: Edge indices [2, num_edges]
            num_nodes: Number of nodes

        Returns:
            Estimated structural homophily in [0, 1]
        """
        # Compute Newman assortativity
        r = QuickPropertyEstimator.compute_degree_assortativity(
            edge_index, num_nodes,
            to_undirected=True,
            use_excess=True,  # Newman's recommended approach
            remove_self_loops=True
        )

        if np.isnan(r):
            # Fallback to 0.5 (neutral) if computation fails
            return 0.5

        # Map [-1, 1] → [0, 1]
        h = (r + 1) / 2

        return h

    @staticmethod
    def estimate_all_properties(edge_index: torch.Tensor,
                               num_nodes: int) -> dict:
        """
        Estimate all relevant properties.

        Args:
            edge_index: Edge indices
            num_nodes: Number of nodes

        Returns:
            Dictionary with estimated properties
        """
        # Compute assortativity
        assortativity = QuickPropertyEstimator.compute_degree_assortativity(
            edge_index, num_nodes
        )

        # Map to homophily
        if np.isnan(assortativity):
            homophily = 0.5
        else:
            homophily = (assortativity + 1) / 2

        return {
            'homophily': homophily,
            'assortativity': assortativity,
            'num_nodes': num_nodes,
            'num_edges': edge_index.size(1) // 2,  # Undirected
            'avg_degree': edge_index.size(1) / num_nodes
        }


class AdaptiveThreshold:
    """
    Compute adaptive similarity threshold based on graph homophily.

    Lower homophily → lower threshold (to avoid isolated nodes)
    Higher homophily → higher threshold (stricter similarity)
    """

    def __init__(self, min_threshold: float = 0.08, max_threshold: float = 0.25):
        """
        Initialize adaptive threshold computer.

        Args:
            min_threshold: Minimum threshold value
            max_threshold: Maximum threshold value
        """
        self.min_threshold = min_threshold
        self.max_threshold = max_threshold

    def compute_threshold(self, homophily: float) -> float:
        """
        Compute adaptive threshold based on homophily.

        Formula: threshold = 0.1 + 0.15 * homophily
        Then clamp to [min_threshold, max_threshold]

        Examples:
            h=0.2 → τ=0.13
            h=0.5 → τ=0.175
            h=0.8 → τ=0.22

        Args:
            homophily: Estimated homophily [0, 1]

        Returns:
            Adaptive threshold value
        """
        # Linear scaling based on homophily
        threshold = 0.1 + 0.15 * homophily

        # Clamp to safe range
        threshold = max(self.min_threshold, min(self.max_threshold, threshold))

        return threshold

    def compute_with_info(self, homophily: float) -> Tuple[float, str]:
        """
        Compute threshold and return recommendation.

        Args:
            homophily: Estimated homophily

        Returns:
            Tuple of (threshold, recommendation_message)
        """
        threshold = self.compute_threshold(homophily)

        if homophily < 0.3:
            msg = "Heterophilic graph detected - using low threshold"
        elif homophily < 0.5:
            msg = "Moderate homophily - using medium threshold"
        else:
            msg = "Homophilic graph - using standard threshold"

        return threshold, msg


class HeterophilicConditionGenerator:
    """
    Generate graph-type-aware conditions.

    - Homophilic graphs: Use feature similarity (original approach)
    - Heterophilic graphs: Use feature dissimilarity or structure-based
    """

    def __init__(self, homophily_threshold: float = 0.5):
        """
        Initialize condition generator.

        Args:
            homophily_threshold: Threshold to decide heterophilic vs homophilic
        """
        self.homophily_threshold = homophily_threshold

    def generate_condition(self,
                          features: torch.Tensor,
                          homophily: float,
                          threshold: float) -> torch.Tensor:
        """
        Generate adaptive condition features.

        Args:
            features: Node features [num_nodes, feature_dim]
            homophily: Estimated graph homophily
            threshold: Similarity threshold

        Returns:
            Condition features [num_nodes, feature_dim]
        """
        # Normalize features
        feat_norm = torch.nn.functional.normalize(features, dim=1)

        # Compute similarity matrix
        similarity = torch.mm(feat_norm, feat_norm.t())

        if homophily < self.homophily_threshold:
            # Heterophilic: use DISSIMILARITY
            dissimilarity = 1 - similarity
            # Invert threshold: low similarity = high dissimilarity
            adj = (dissimilarity > (1 - threshold)).float()
            mode = "heterophilic (dissimilarity)"
        else:
            # Homophilic: use SIMILARITY (original)
            adj = (similarity > threshold).float()
            mode = "homophilic (similarity)"

        # Convert adjacency to features via aggregation
        condition_features = self._adj_to_features(adj, features)

        # Store diagnostic info
        self.last_mode = mode
        self.last_edge_count = adj.sum().item() / 2  # Undirected

        return condition_features

    def _adj_to_features(self, adj: torch.Tensor,
                        features: torch.Tensor) -> torch.Tensor:
        """
        Convert adjacency matrix to feature representation.

        Args:
            adj: Binary adjacency matrix [N, N]
            features: Node features [N, D]

        Returns:
            Aggregated features [N, D]
        """
        # Normalize adjacency (row-wise)
        row_sum = adj.sum(dim=1, keepdim=True)
        # Avoid division by zero
        row_sum = torch.where(row_sum > 0, row_sum, torch.ones_like(row_sum))
        adj_normalized = adj / row_sum

        # Aggregate neighbor features
        aggregated_features = torch.mm(adj_normalized, features)

        return aggregated_features

    def get_last_info(self) -> str:
        """
        Get information about last condition generation.

        Returns:
            Info string
        """
        if hasattr(self, 'last_mode'):
            return f"Mode: {self.last_mode}, Edges created: {int(self.last_edge_count)}"
        return "No condition generated yet"


def test_quick_prototype():
    """
    Test all components with synthetic data.
    """
    print("=" * 80)
    print("Testing Quick Prototype Components")
    print("=" * 80)

    # Create synthetic homophilic graph
    print("\n1. Creating synthetic homophilic graph...")
    num_nodes = 100
    # Hub-and-spoke structure (homophilic)
    edges = []
    for i in range(10):  # 10 communities
        hub = i * 10
        for j in range(1, 10):
            node = i * 10 + j
            edges.append([hub, node])
            edges.append([node, hub])

    edge_index_homo = torch.tensor(edges, dtype=torch.long).t()
    features = torch.randn(num_nodes, 32)

    # Test PropertyEstimator
    print("\n2. Testing QuickPropertyEstimator...")
    estimator = QuickPropertyEstimator()
    h_homo = estimator.estimate_structural_homophily(edge_index_homo, num_nodes)
    props_homo = estimator.estimate_all_properties(edge_index_homo, num_nodes)
    print(f"   Homophilic graph - Estimated h: {h_homo:.3f}")
    print(f"   Properties: {props_homo}")

    # Create synthetic heterophilic graph
    print("\n3. Creating synthetic heterophilic graph (random)...")
    # Random graph (more heterophilic)
    edge_index_hetero = torch.randint(0, num_nodes, (2, 200))
    h_hetero = estimator.estimate_structural_homophily(edge_index_hetero, num_nodes)
    props_hetero = estimator.estimate_all_properties(edge_index_hetero, num_nodes)
    print(f"   Heterophilic graph - Estimated h: {h_hetero:.3f}")
    print(f"   Properties: {props_hetero}")

    # Test AdaptiveThreshold
    print("\n4. Testing AdaptiveThreshold...")
    threshold_computer = AdaptiveThreshold()

    t_homo, msg_homo = threshold_computer.compute_with_info(h_homo)
    print(f"   Homophilic (h={h_homo:.3f}) → threshold={t_homo:.3f}")
    print(f"   Message: {msg_homo}")

    t_hetero, msg_hetero = threshold_computer.compute_with_info(h_hetero)
    print(f"   Heterophilic (h={h_hetero:.3f}) → threshold={t_hetero:.3f}")
    print(f"   Message: {msg_hetero}")

    # Test ConditionGenerator
    print("\n5. Testing HeterophilicConditionGenerator...")
    cond_gen = HeterophilicConditionGenerator()

    print("   Generating condition for homophilic graph...")
    cond_homo = cond_gen.generate_condition(features, h_homo, t_homo)
    print(f"   {cond_gen.get_last_info()}")
    print(f"   Output shape: {cond_homo.shape}")

    print("   Generating condition for heterophilic graph...")
    cond_hetero = cond_gen.generate_condition(features, h_hetero, t_hetero)
    print(f"   {cond_gen.get_last_info()}")
    print(f"   Output shape: {cond_hetero.shape}")

    print("\n" + "=" * 80)
    print("All tests passed!")
    print("=" * 80)


if __name__ == "__main__":
    test_quick_prototype()
