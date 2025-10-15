# Phase 2 Implementation Plan: Adaptive GraphControl

## Overview

Based on Phase 1 findings (r=0.95 correlation between homophily and performance), Phase 2 aims to make GraphControl **adaptive to graph properties**, particularly heterophilic graphs where it currently fails.

---

## Goals

### Primary Goal
**Enable GraphControl to work on heterophilic graphs (h < 0.5)** by adapting the condition generation and training strategy based on estimated graph properties.

### Success Metrics
- **Target**: Achieve >0.40 accuracy on Squirrel/Actor (currently 0.27)
- **Preserve**: Maintain >0.79 on homophilic graphs (Cora_ML, Photo, DBLP)
- **Robustness**: Eliminate need for manual threshold adjustment

### Non-Goals (Out of Scope)
- ❌ Re-training GCC pre-training model
- ❌ Architectural changes to core GNN
- ❌ Adding new datasets to pre-training corpus

---

## Implementation Strategy

We will implement **4 adaptive modules** with **incremental testing** to validate each component independently.

---

## Module 1: Property Estimator (Week 1)

### Purpose
Estimate graph homophily **without labels** during inference/fine-tuning.

### Method: Structural Homophily Estimator

```python
# diagnostics/adaptive/property_estimator.py

import torch
import numpy as np
from torch_geometric.data import Data

class PropertyEstimator:
    """Estimate graph structural properties without labels."""

    def __init__(self):
        self.cache = {}

    def estimate_structural_homophily(self, edge_index: torch.Tensor,
                                     num_nodes: int) -> float:
        """
        Estimate structural homophily using degree-based similarity.

        h_struct = 1 - avg(|deg(u) - deg(v)| / (deg(u) + deg(v)))

        Returns:
            float: Estimated structural homophily [0, 1]
        """
        # Compute degrees
        degree = torch.zeros(num_nodes, dtype=torch.float)
        degree.scatter_add_(0, edge_index[0], torch.ones(edge_index.size(1)))

        # Get degrees for each edge
        src_deg = degree[edge_index[0]]
        dst_deg = degree[edge_index[1]]

        # Compute similarity
        deg_diff = torch.abs(src_deg - dst_deg)
        deg_sum = src_deg + dst_deg + 1e-8  # Avoid division by zero

        similarity = 1 - (deg_diff / deg_sum)

        return similarity.mean().item()

    def estimate_conductance(self, edge_index: torch.Tensor,
                            num_nodes: int,
                            num_samples: int = 50) -> float:
        """
        Quick conductance estimate using random sampling.
        """
        from torch_geometric.utils import to_networkx
        import networkx as nx

        # Create graph
        data = Data(edge_index=edge_index, num_nodes=num_nodes)
        G = to_networkx(data, to_undirected=True)
        G = nx.convert_node_labels_to_integers(G)

        if not nx.is_connected(G):
            largest_cc = max(nx.connected_components(G), key=len)
            G = G.subgraph(largest_cc).copy()
            G = nx.convert_node_labels_to_integers(G)

        num_nodes = G.number_of_nodes()
        min_cond = float('inf')

        # Random walk sampling
        for _ in range(num_samples):
            start = np.random.randint(0, num_nodes)
            current = start
            subset = {current}

            for _ in range(min(20, num_nodes // 10)):
                neighbors = list(G.neighbors(current))
                if neighbors:
                    current = np.random.choice(neighbors)
                    subset.add(current)

            if 1 < len(subset) < num_nodes:
                try:
                    cond = nx.conductance(G, list(subset))
                    if not np.isnan(cond) and cond < min_cond:
                        min_cond = cond
                except:
                    pass

        return min_cond if min_cond != float('inf') else 0.5

    def estimate_all_properties(self, edge_index: torch.Tensor,
                               num_nodes: int) -> dict:
        """
        Estimate all relevant properties.
        """
        cache_key = f"{num_nodes}_{edge_index.size(1)}"

        if cache_key in self.cache:
            return self.cache[cache_key]

        properties = {
            'homophily': self.estimate_structural_homophily(edge_index, num_nodes),
            'conductance': self.estimate_conductance(edge_index, num_nodes),
            'num_nodes': num_nodes,
            'num_edges': edge_index.size(1) // 2
        }

        self.cache[cache_key] = properties
        return properties
```

### Testing
```python
# Test on known datasets
estimator = PropertyEstimator()

# Test on Cora_ML (expected h~0.6-0.8)
cora_props = estimator.estimate_all_properties(cora_data.edge_index, cora_data.num_nodes)
print(f"Cora structural h: {cora_props['homophily']}")

# Test on Squirrel (expected h~0.2-0.4)
squirrel_props = estimator.estimate_all_properties(squirrel_data.edge_index, squirrel_data.num_nodes)
print(f"Squirrel structural h: {squirrel_props['homophily']}")
```

**Validation Criteria**:
- Structural homophily should correlate with label homophily (r > 0.7)
- Estimation should take < 5 seconds per graph

---

## Module 2: Adaptive Threshold (Week 1-2)

### Purpose
Automatically adjust feature similarity threshold based on estimated homophily.

### Implementation

```python
# diagnostics/adaptive/adaptive_threshold.py

class AdaptiveThreshold:
    """Compute adaptive threshold based on graph properties."""

    def __init__(self, base_threshold: float = 0.17):
        self.base_threshold = base_threshold

    def compute_threshold(self, homophily: float,
                         conductance: float = None) -> float:
        """
        Compute adaptive threshold.

        Args:
            homophily: Estimated structural homophily [0, 1]
            conductance: Estimated conductance [0, 1] (optional)

        Returns:
            Adjusted threshold for feature similarity
        """
        # Linear scaling based on homophily
        # h=0.2 → τ=0.14, h=0.8 → τ=0.22
        threshold = 0.1 + 0.15 * homophily

        # Optional: Adjust for conductance
        # Lower conductance (stronger communities) → higher threshold OK
        if conductance is not None:
            threshold *= (1 - 0.2 * conductance)

        # Clamp to safe range
        threshold = max(0.08, min(0.25, threshold))

        return threshold

    def compute_with_search(self, features: torch.Tensor,
                           homophily: float,
                           target_sparsity: float = 0.1) -> float:
        """
        Search for threshold that achieves target sparsity.

        Args:
            features: Node features [N, D]
            homophily: Estimated homophily
            target_sparsity: Target edge density

        Returns:
            Optimal threshold
        """
        # Start with homophily-based estimate
        initial_threshold = self.compute_threshold(homophily)

        # Compute similarity matrix (sample-based for large graphs)
        if features.size(0) > 1000:
            # Sample 1000 nodes
            sample_idx = torch.randperm(features.size(0))[:1000]
            feat_sample = features[sample_idx]
        else:
            feat_sample = features

        # Normalize
        feat_norm = torch.nn.functional.normalize(feat_sample, dim=1)
        similarity = torch.mm(feat_norm, feat_norm.t())

        # Binary search for threshold
        low, high = 0.05, 0.30
        best_threshold = initial_threshold

        for _ in range(10):
            mid = (low + high) / 2
            edge_density = (similarity > mid).float().mean().item()

            if edge_density > target_sparsity * 1.2:
                low = mid
            elif edge_density < target_sparsity * 0.8:
                high = mid
            else:
                best_threshold = mid
                break

        return best_threshold
```

### Integration with GraphControl

```python
# Modify utils/transforms.py or create new file

from diagnostics.adaptive.property_estimator import PropertyEstimator
from diagnostics.adaptive.adaptive_threshold import AdaptiveThreshold

def obtain_attributes_adaptive(data, use_adj=False,
                               threshold=None,  # None = auto
                               num_dim=32):
    """
    Adaptive version of obtain_attributes.
    """
    if threshold is None:
        # Estimate properties
        estimator = PropertyEstimator()
        props = estimator.estimate_all_properties(
            data.edge_index,
            data.num_nodes
        )

        # Compute adaptive threshold
        threshold_computer = AdaptiveThreshold()
        threshold = threshold_computer.compute_threshold(
            props['homophily'],
            props.get('conductance')
        )

        print(f"[Adaptive] Estimated h={props['homophily']:.3f}, "
              f"using threshold={threshold:.3f}")

    # Use existing obtain_attributes with computed threshold
    return obtain_attributes(data, use_adj, threshold, num_dim)
```

### Testing
```bash
# Test on Squirrel (should automatically use τ~0.14)
python graphcontrol.py --dataset Squirrel --adaptive_threshold

# Test on Cora_ML (should use τ~0.18)
python graphcontrol.py --dataset Cora_ML --adaptive_threshold
```

**Validation Criteria**:
- No isolated nodes on any dataset
- Squirrel should work without manual adjustment
- Performance on homophilic graphs should not degrade (>0.79)

---

## Module 3: Heterophily-Aware Condition (Week 2-3)

### Purpose
Generate different conditions for heterophilic vs homophilic graphs.

### Method: Inverted Similarity

```python
# diagnostics/adaptive/condition_generator.py

class AdaptiveConditionGenerator:
    """Generate graph-type-aware conditions."""

    def __init__(self, homophily_threshold: float = 0.5):
        self.homophily_threshold = homophily_threshold

    def generate_condition(self, features: torch.Tensor,
                          edge_index: torch.Tensor,
                          num_nodes: int,
                          estimated_homophily: float,
                          threshold: float) -> torch.Tensor:
        """
        Generate adaptive condition based on graph type.

        Args:
            features: Node features [N, D]
            edge_index: Edge indices
            num_nodes: Number of nodes
            estimated_homophily: Estimated graph homophily
            threshold: Similarity threshold

        Returns:
            Condition features [N, D]
        """
        # Normalize features
        feat_norm = torch.nn.functional.normalize(features, dim=1)

        if estimated_homophily >= self.homophily_threshold:
            # Homophilic: Use feature similarity
            similarity = torch.mm(feat_norm, feat_norm.t())
            condition_adj = (similarity > threshold).float()

        else:
            # Heterophilic: Use DISSIMILARITY or structure-based

            # Option A: Inverted similarity
            similarity = torch.mm(feat_norm, feat_norm.t())
            dissimilarity = 1 - similarity
            condition_adj = (dissimilarity > (1 - threshold)).float()

            # Option B: k-hop structural proximity (better but slower)
            # condition_adj = compute_khop_adj(edge_index, num_nodes, k=2)

        # Convert to features using same method as original
        condition_features = self.adj_to_features(
            condition_adj,
            features,
            num_nodes
        )

        return condition_features

    def adj_to_features(self, adj: torch.Tensor,
                       original_features: torch.Tensor,
                       num_nodes: int) -> torch.Tensor:
        """
        Convert adjacency to feature representation.
        Similar to obtain_attributes logic.
        """
        # Aggregate neighbor features
        adj_normalized = adj / (adj.sum(dim=1, keepdim=True) + 1e-8)
        aggregated = torch.mm(adj_normalized, original_features)

        return aggregated
```

### Integration

```python
# Modify graphcontrol.py preprocessing

def preprocess_adaptive(config, dataset_obj, device):
    # Estimate properties
    estimator = PropertyEstimator()
    props = estimator.estimate_all_properties(
        dataset_obj.data.edge_index,
        dataset_obj.num_nodes
    )

    # Generate adaptive condition
    condition_gen = AdaptiveConditionGenerator()
    threshold = AdaptiveThreshold().compute_threshold(props['homophily'])

    # Apply to all subgraphs
    for graph in train_graphs + test_graphs:
        graph.x_sim = condition_gen.generate_condition(
            graph.x,
            graph.edge_index,
            graph.num_nodes,
            props['homophily'],
            threshold
        )
```

### Testing
```bash
# Test heterophilic condition on Squirrel
python graphcontrol.py --dataset Squirrel --adaptive_condition --heterophilic_mode

# Ablation: Test inverted similarity vs structure-based
python graphcontrol.py --dataset Squirrel --condition_type inverted
python graphcontrol.py --dataset Squirrel --condition_type khop
```

**Validation Criteria**:
- Squirrel/Actor accuracy improves by >5%p (from 0.27 → >0.32)
- Homophilic graphs maintain performance (>0.79)

---

## Module 4: Adaptive Training Strategy (Week 3-4)

### Purpose
Adjust fine-tuning hyperparameters based on graph properties.

### Method

```python
# diagnostics/adaptive/training_strategy.py

class AdaptiveTrainingStrategy:
    """Adjust training hyperparameters based on graph properties."""

    def __init__(self):
        self.default_config = {
            'lr': 0.01,
            'weight_decay': 1e-5,
            'epochs': 100,
            'patience': 15
        }

    def get_config(self, estimated_homophily: float) -> dict:
        """
        Get adaptive training configuration.

        Args:
            estimated_homophily: Estimated graph homophily

        Returns:
            Training configuration dict
        """
        config = self.default_config.copy()

        if estimated_homophily < 0.3:
            # Heterophilic: Need more training, higher LR
            config['lr'] = 0.02
            config['epochs'] = 150
            config['patience'] = 20
            config['unfreeze_encoder'] = True  # Allow encoder fine-tuning

        elif estimated_homophily < 0.5:
            # Moderate: Slight adjustments
            config['lr'] = 0.015
            config['epochs'] = 120
            config['unfreeze_encoder'] = False

        else:
            # Homophilic: Use defaults (works well)
            config['unfreeze_encoder'] = False

        return config
```

### Selective Encoder Unfreezing

```python
# Modify graphcontrol.py finetune function

def finetune_adaptive(config, model, train_loader, device, full_x_sim,
                     test_loader, estimated_homophily):

    # Get adaptive training config
    training_strategy = AdaptiveTrainingStrategy()
    train_config = training_strategy.get_config(estimated_homophily)

    # Selective freezing
    if train_config.get('unfreeze_encoder', False):
        # For heterophilic: allow encoder to adapt
        for name, param in model.named_parameters():
            if 'encoder' in name:
                # Unfreeze last layer of encoder
                if 'gconv.4' in name or 'gconv.3' in name:
                    param.requires_grad = True
                    print(f"[Adaptive] Unfroze {name}")
    else:
        # For homophilic: keep frozen (as before)
        for k, v in model.named_parameters():
            if 'encoder' in k:
                v.requires_grad = False

    # Use adaptive hyperparameters
    model.reset_classifier()
    params = filter(lambda p: p.requires_grad, model.parameters())
    optimizer = create_optimizer(
        name=config.optimizer,
        parameters=params,
        lr=train_config['lr'],
        weight_decay=train_config['weight_decay']
    )

    # Training loop with adaptive settings
    for epoch in range(train_config['epochs']):
        # ... training code
        pass
```

### Testing
```bash
# Test adaptive training on heterophilic
python graphcontrol.py --dataset Squirrel --adaptive_training

# Ablation: frozen vs unfrozen encoder
python graphcontrol.py --dataset Squirrel --unfreeze_encoder
```

**Validation Criteria**:
- Heterophilic graphs improve by additional 3-5%p
- Training remains stable (no NaN/divergence)

---

## Integration & Main Script

### Unified Adaptive GraphControl

```python
# graphcontrol_adaptive.py

from diagnostics.adaptive.property_estimator import PropertyEstimator
from diagnostics.adaptive.adaptive_threshold import AdaptiveThreshold
from diagnostics.adaptive.condition_generator import AdaptiveConditionGenerator
from diagnostics.adaptive.training_strategy import AdaptiveTrainingStrategy

def main_adaptive(config):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Load dataset
    dataset_obj = NodeDataset(config.dataset)

    # 1. Estimate properties
    print("=" * 80)
    print("PHASE 1: Property Estimation")
    print("=" * 80)
    estimator = PropertyEstimator()
    props = estimator.estimate_all_properties(
        dataset_obj.data.edge_index,
        dataset_obj.num_nodes
    )
    print(f"Estimated homophily: {props['homophily']:.3f}")
    print(f"Estimated conductance: {props['conductance']:.3f}")

    # 2. Adaptive threshold
    print("\n" + "=" * 80)
    print("PHASE 2: Adaptive Threshold")
    print("=" * 80)
    threshold_computer = AdaptiveThreshold()
    threshold = threshold_computer.compute_threshold(
        props['homophily'],
        props['conductance']
    )
    print(f"Computed threshold: {threshold:.3f}")

    # 3. Generate adaptive condition
    print("\n" + "=" * 80)
    print("PHASE 3: Adaptive Condition Generation")
    print("=" * 80)
    condition_gen = AdaptiveConditionGenerator()
    x_sim = condition_gen.generate_condition(
        dataset_obj.data.x,
        dataset_obj.data.edge_index,
        dataset_obj.num_nodes,
        props['homophily'],
        threshold
    ).to(device)

    # 4. Preprocess with adaptive condition
    train_loader, test_loader = preprocess(config, dataset_obj, device)

    # 5. Load model
    model = load_model(config.num_dim, dataset_obj.num_classes, config)
    model = model.to(device)

    # 6. Adaptive fine-tuning
    print("\n" + "=" * 80)
    print("PHASE 4: Adaptive Fine-tuning")
    print("=" * 80)
    training_strategy = AdaptiveTrainingStrategy()
    train_config = training_strategy.get_config(props['homophily'])
    print(f"Training config: {train_config}")

    best_acc = finetune_adaptive(
        config, model, train_loader, device, x_sim, test_loader,
        props['homophily']
    )

    print(f"\nFinal Accuracy: {best_acc:.4f}")
    return best_acc
```

---

## Experimental Validation Plan

### Experiment 1: Baseline Replication
**Goal**: Verify Phase 2 doesn't break existing performance

```bash
# Run on all 6 datasets with original settings
for dataset in Cora_ML Photo DBLP Chameleon Squirrel Actor; do
    python graphcontrol_adaptive.py --dataset $dataset --mode baseline
done
```

**Success**: Performance ± 1% of original

### Experiment 2: Adaptive Threshold Only
**Goal**: Test Module 2 in isolation

```bash
python graphcontrol_adaptive.py --dataset Squirrel --adaptive_threshold --no_adaptive_condition
```

**Success**: Squirrel runs without isolated nodes, acc > 0.27

### Experiment 3: Adaptive Condition Only
**Goal**: Test Module 3 in isolation

```bash
python graphcontrol_adaptive.py --dataset Squirrel --adaptive_condition --fixed_threshold 0.15
```

**Success**: Squirrel acc > 0.32

### Experiment 4: Full Adaptive Pipeline
**Goal**: Test all modules together

```bash
python graphcontrol_adaptive.py --dataset Squirrel --full_adaptive
python graphcontrol_adaptive.py --dataset Actor --full_adaptive
python graphcontrol_adaptive.py --dataset Chameleon --full_adaptive
```

**Success**:
- Squirrel: acc > 0.35 (target: beat GIN's 0.415)
- Actor: acc > 0.30
- Chameleon: acc > 0.45

### Experiment 5: Ablation Study
**Goal**: Understand contribution of each module

| Module | Squirrel Acc | Actor Acc |
|--------|-------------|-----------|
| Baseline | 0.266 | 0.267 |
| + Adaptive Threshold | 0.28 (est) | 0.27 (est) |
| + Adaptive Condition | 0.33 (est) | 0.29 (est) |
| + Adaptive Training | 0.36 (target) | 0.31 (target) |

---

## Timeline

### Week 1: Foundation (Modules 1-2)
- Day 1-2: Implement PropertyEstimator
- Day 3-4: Implement AdaptiveThreshold
- Day 5: Integration & testing
- Day 6-7: Validation on all datasets

### Week 2: Core Adaptation (Module 3)
- Day 1-3: Implement AdaptiveConditionGenerator
- Day 4-5: Integration with preprocessing
- Day 6-7: Testing & debugging

### Week 3: Advanced Features (Module 4)
- Day 1-2: Implement AdaptiveTrainingStrategy
- Day 3-4: Selective unfreezing logic
- Day 5-7: Full pipeline integration

### Week 4: Validation & Analysis
- Day 1-3: Run all experiments
- Day 4-5: Ablation studies
- Day 6-7: Write Phase 2 analysis report

---

## Success Metrics (Final)

### Quantitative Goals
✅ **Squirrel**: 0.266 → **>0.35** (+31% improvement)
✅ **Actor**: 0.267 → **>0.30** (+12% improvement)
✅ **Chameleon**: 0.412 → **>0.45** (+9% improvement)
✅ **Preserve**: Cora_ML/Photo/DBLP maintain >0.79

### Qualitative Goals
✅ **No manual threshold tuning required**
✅ **Automatic adaptation based on properties**
✅ **Graceful degradation** (never worse than baseline GNN)

---

## Risk Mitigation

### Risk 1: Module interactions cause instability
**Mitigation**: Incremental testing, each module validated independently

### Risk 2: Heterophilic condition makes things worse
**Mitigation**: Fallback to original condition if estimated homophily is unreliable

### Risk 3: Computational overhead
**Mitigation**: Property estimation cached, runs only once per dataset

---

## Deliverables

1. **Code**:
   - `diagnostics/adaptive/` module (4 Python files)
   - `graphcontrol_adaptive.py` (main script)

2. **Documentation**:
   - `phase2_implementation_guide.md` (detailed code explanations)
   - `phase2_experimental_results.md` (all experiments)

3. **Analysis**:
   - `phase2_final_analysis.md` (comparison with Phase 1)
   - Performance tables, ablation studies

---

**END OF PHASE 2 PLAN**
