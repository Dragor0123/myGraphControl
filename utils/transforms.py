from typing import List, Union
from torch_geometric.utils import to_undirected, remove_self_loops, to_dense_adj
import torch.nn.functional as F
import torch
import scipy

from .normalize import similarity, get_laplacian_matrix


# Adaptive threshold computation based on graph homophily
DATASET_HOMOPHILY = {
    'Cora_ML': 0.789,
    'Photo': 0.827,
    'DBLP': 0.828,
    'Chameleon': 0.235,
    'Squirrel': 0.224,
    'Actor': 0.219,
}

def compute_adaptive_threshold(dataset_name, min_threshold=0.15, max_threshold=0.25):
    """
    Compute adaptive similarity threshold based on dataset homophily.

    Lower homophily → moderate threshold (min 0.15, from Squirrel empirical result)
    Higher homophily → higher threshold (stricter similarity)

    Formula: threshold = 0.10 + 0.15 * homophily
    Examples:
    - Squirrel (h=0.224): τ=0.149
    - Chameleon (h=0.235): τ=0.151
    - Actor (h=0.219): τ=0.148
    - Cora_ML (h=0.789): τ=0.223
    - Photo (h=0.827): τ=0.228
    - DBLP (h=0.828): τ=0.228

    Args:
        dataset_name: Name of the dataset

    Returns:
        Adaptive threshold value
    """
    if dataset_name not in DATASET_HOMOPHILY:
        print(f"Warning: Dataset '{dataset_name}' not in known datasets, using default threshold 0.2")
        return 0.2

    homophily = DATASET_HOMOPHILY[dataset_name]

    # Conservative scaling: baseline 0.12 + moderate adjustment
    # Ensures heterophilic graphs get min 0.15 (Squirrel empirical result)
    threshold = 0.10 + 0.15 * homophily

    # Clamp to safe range [0.15, 0.25]
    # threshold = max(min_threshold, min(max_threshold, threshold))

    print(f"[Adaptive Threshold] Dataset: {dataset_name}, Homophily: {homophily:.3f}, Threshold: {threshold:.3f}")

    return threshold

def obtain_attributes(data, use_adj=False, threshold=0.1, num_dim=32):
    save_node_border = 30000

    if use_adj:
        # to undirected and remove self-loop
        edges = to_undirected(data.edge_index)
        edges, _ = remove_self_loops(edges)
        tmp = to_dense_adj(edges)[0]
    else:
        tmp = similarity(data.x, data.x)

        # discretize the similarity matrix by threshold
        tmp = torch.where(tmp>threshold, 1.0, 0.0)

    tmp = get_laplacian_matrix(tmp)
    if tmp.shape[0] > save_node_border:
        L, V = scipy.linalg.eigh(tmp)
        L = torch.from_numpy(L)
        V = torch.from_numpy(V)
    else:
        L, V = torch.linalg.eigh(tmp) # much faster than torch.linalg.eig

    x = V[:, :num_dim].float()
    import sklearn.preprocessing as preprocessing
    x = preprocessing.normalize(x.cpu(), norm="l2")
    x = torch.tensor(x, dtype=torch.float32)

    return x


def obtain_attributes_continuous(data, use_adj=False, k=None, num_dim=32, epsilon=1e-5):
    """
    Continuous weighted condition graph (연속 가중치 조건 그래프)

    Implements the recipe from continuous_weight_condition.md:
    1. Compute similarity matrix (cosine similarity)
    2. Sparsify with row-wise top-k + mutual kNN
    3. Symmetric normalization
    4. Laplacian construction: L = I - W_normalized
    5. Eigen-decomposition for positional encoding

    Args:
        data: PyG Data object with node features
        use_adj: If True, use original adjacency instead of similarity
        k: Number of neighbors for top-k sparsification (default: 0.5 * log(N))
        num_dim: Dimension of positional encoding
        epsilon: Numerical stability constant

    Returns:
        Positional encoding features [N, num_dim]
    """
    import numpy as np
    save_node_border = 30000

    if use_adj:
        # Use original graph structure
        edges = to_undirected(data.edge_index)
        edges, _ = remove_self_loops(edges)
        W = to_dense_adj(edges)[0].float()
    else:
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

        print(f"[Continuous Condition] N={N}, k={k}, Sparsity={k/N:.3f}")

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

        tmp = L_cond

    # Step 5: Eigen-decomposition
    if tmp.shape[0] > save_node_border:
        L_np = tmp.cpu().numpy()
        eigenvalues, eigenvectors = scipy.linalg.eigh(L_np)
        L = torch.from_numpy(eigenvalues)
        V = torch.from_numpy(eigenvectors)
    else:
        L, V = torch.linalg.eigh(tmp)

    # Use smallest eigenvalue eigenvectors for positional encoding
    x = V[:, :num_dim].float()

    # L2 normalization
    import sklearn.preprocessing as preprocessing
    x = preprocessing.normalize(x.cpu(), norm="l2")
    x = torch.tensor(x, dtype=torch.float32)

    # Sanity check
    max_eigenvalue = L.max().item()
    min_eigenvalue = L.min().item()
    print(f"[Continuous Condition] λ_min={min_eigenvalue:.6f}, λ_max={max_eigenvalue:.6f}")

    if max_eigenvalue > 2.5:
        print(f"⚠️  Warning: λ_max > 2.5, normalization may be unstable")
    if min_eigenvalue < -1e-6:
        print(f"⚠️  Warning: Negative eigenvalue detected")

    return x
    

def process_attributes(data, use_adj=False, threshold=0.1, num_dim=32, soft=False, kernel=False):
    '''
    Replace the node attributes with positional encoding. Warning: this function will replace the node attributes!
    
    Args:
      data: a single graph contains x (if use_adj=False) and edge_index.
      use_adj: use the eigen-vectors of adjacent matrix or similarity matrix as node attributes.
      threshold: only work when use_adj=False, used for discretize the similarity matrix. 1 if Adj(i,j)>0.1 else 0
      soft: only work when use_adj=False, if soft=True, we will use soft similarity matrix.
      
    Returns:
      modified data.
    '''
    
    if use_adj:
        # to undirected and remove self-loop
        edges = to_undirected(data.edge_index)
        if edges.size(1) > 1:
            edges, _ = remove_self_loops(edges)
        else:
            edges = torch.tensor([[0],[0]]) # for isolated nodes
        Adj = to_dense_adj(edges)[0]
    else:
        
        if kernel:      
            # memory efficient
            XY = (data.x@data.x.T) # 2xy
            deg = torch.diag(XY)
            Y_norm = deg.repeat(XY.shape[0],1)
            X_norm = Y_norm.T
            Adj = X_norm - 2*XY + Y_norm # |X-Y|^2
            Adj = torch.exp(-0.05*Adj) # rbf kernel
        else:
            Adj = similarity(data.x, data.x) # equal to linear kernel
        if soft:
            L, V = torch.linalg.eigh(Adj)
            x = V[:, :num_dim].float()
            x = F.normalize(x, dim=1)
            data.x = x
            return data
        else:
            # discretize the similarity matrix by threshold
            Adj = torch.where(Adj>threshold, 1.0, 0.0)
    Lap = get_laplacian_matrix(Adj)
    
    L, V = torch.linalg.eigh(Lap) # much faster than torch.linalg.eig, if this line triggers bugs please refer to https://github.com/pytorch/pytorch/issues/70122#issuecomment-1232766638
    L_sort, _ = torch.sort(L, descending=False)
    hist = torch.histc(L, bins=32, min=0, max=2)
    hist = hist.unsqueeze(0)

    # Padding
    import sklearn.preprocessing as preprocessing
    if V.shape[0] < num_dim:
        V = preprocessing.normalize(V, norm="l2")
        V = torch.tensor(V, dtype=torch.float32)
        x = torch.nn.functional.pad(V, (0, num_dim-V.shape[0]))
        data.x = x.float()
        data.eigen_val = torch.nn.functional.pad(L_sort, (0, num_dim-L_sort.shape[0])).unsqueeze(0)
    else:
        x = V[:, 0:num_dim].float()
        x = preprocessing.normalize(x, norm="l2")
        x = torch.tensor(x, dtype=torch.float32)
        data.x = x.float()
        data.eigen_val = L_sort[:num_dim].unsqueeze(0)

    return data


def process_attributes_continuous(data, use_adj=False, k=None, num_dim=32, epsilon=1e-5):
    """
    Continuous weighted condition version of process_attributes.

    Replaces node attributes with positional encoding from continuous weighted graph.

    Args:
        data: PyG Data object (subgraph)
        use_adj: Use original adjacency instead of similarity
        k: Top-k neighbors (default: 0.5 * log(N))
        num_dim: Dimension of positional encoding
        epsilon: Numerical stability constant

    Returns:
        Modified data with x replaced by positional encoding
    """
    import numpy as np

    if use_adj:
        # Use original graph structure
        edges = to_undirected(data.edge_index)
        if edges.size(1) > 1:
            edges, _ = remove_self_loops(edges)
        else:
            edges = torch.tensor([[0],[0]])  # Isolated nodes
        W = to_dense_adj(edges)[0].float()
        N = W.size(0)
    else:
        # Continuous weighted condition
        S = similarity(data.x, data.x)
        N = S.size(0)

        # Non-negative + remove self-loops
        S = torch.clamp(S, min=0.0, max=1.0)
        S.fill_diagonal_(0)

        # Sparsify with top-k
        if k is None:
            k = max(10, int(0.5 * np.log(N)))
        k = min(k, N - 1)

        topk_values, topk_indices = torch.topk(S, k, dim=1)

        W = torch.zeros_like(S)
        for i in range(N):
            W[i, topk_indices[i]] = topk_values[i]

        # Mutual kNN
        W = (W + W.t()) / 2

    # Symmetric normalization
    degree = W.sum(dim=1)
    degree = torch.clamp(degree, min=1e-12)

    D_inv_sqrt = torch.diag(1.0 / torch.sqrt(degree))
    W_normalized = D_inv_sqrt @ W @ D_inv_sqrt

    # Laplacian
    Lap = torch.eye(N, device=W.device) - W_normalized
    Lap = Lap + epsilon * torch.eye(N, device=W.device)

    # Eigen-decomposition
    L, V = torch.linalg.eigh(Lap)
    L_sort, _ = torch.sort(L, descending=False)

    # Padding
    import sklearn.preprocessing as preprocessing
    if V.shape[0] < num_dim:
        V_np = preprocessing.normalize(V.cpu().numpy(), norm="l2")
        V_tensor = torch.tensor(V_np, dtype=torch.float32)
        x = torch.nn.functional.pad(V_tensor, (0, num_dim - V.shape[0]))
        data.x = x.float()
        data.eigen_val = torch.nn.functional.pad(L_sort, (0, num_dim - L_sort.shape[0])).unsqueeze(0)
    else:
        x = V[:, 0:num_dim].float()
        x_np = preprocessing.normalize(x.cpu().numpy(), norm="l2")
        x_tensor = torch.tensor(x_np, dtype=torch.float32)
        data.x = x_tensor.float()
        data.eigen_val = L_sort[:num_dim].unsqueeze(0)

    return data