# CLAUDE.md - GraphControl Distribution Mismatch Analysis

## Research Context

This project aims to identify and quantify the structural property mismatch between pre-training and downstream graphs in GraphControl, a graph domain transfer learning framework. GraphControl claims to solve the "transferability-specificity dilemma" but may suffer from implicit assumptions about graph homophily and conductance.

### Core Problem
GraphControl uses feature similarity-based conditions without considering whether the target graph's structural properties (conductance, homophily) align with those in the pre-training corpus. This may lead to performance degradation when these properties significantly differ.

## Phase 1: Diagnostic Experiments - Implementation Guide

### Objective
Quantify the structural property gap between pre-training graphs and downstream tasks to validate our hypothesis that property mismatch causes performance degradation.

### Working Directory Structure
```
GraphControl/
├── datasets/
│   ├── dataset/
│   │   ├── Hindex.py          # Existing dataset implementation
│   │   └── __init__.py
│   └── __init__.py
├── models/
│   ├── encoder.py              # GNN encoder
│   ├── gcc_graphcontrol.py    # Main GraphControl implementation - KEY FILE
│   ├── gcc.py                  # GCC pre-training model
│   ├── mlp.py                  # MLP components
│   ├── model_manager.py        # Model management utilities
│   └── pooler.py               # Graph pooling operations
├── utils/
│   ├── args.py                 # Argument parsing
│   ├── augmentation.py         # Graph augmentation - IMPORTANT FOR ANALYSIS
│   ├── normalize.py            # Normalization utilities
│   ├── sampling.py             # Graph sampling - IMPORTANT FOR ANALYSIS
│   └── transforms.py           # Graph transformations
├── gcc.py                      # Main GCC training script
├── graphcontrol.py            # Main GraphControl training script - KEY FILE
├── node2vec.py                # Node2vec implementation
│
├── diagnostics/               # NEW FOLDER - Our diagnostic experiments
│   ├── __init__.py
│   ├── property_analysis.py   # Graph property computation
│   ├── condition_quality.py   # Condition quality analysis
│   ├── correlation_study.py   # Performance correlation analysis
│   ├── visualization.py       # Plotting utilities
│   ├── utils.py               # Diagnostic-specific utilities
│   ├── configs/               # Experiment configurations
│   │   └── phase1_config.yaml
│   └── results/               # Experimental results
│       ├── properties/        # Computed graph properties
│       ├── plots/            # Generated visualizations
│       └── tables/           # Statistical results
│
└── diagnostic_data/           # NEW FOLDER - Additional datasets for analysis
    ├── heterophilic/         # Texas, Wisconsin, Actor, etc.
    ├── homophilic/           # Cora, CiteSeer, PubMed
    └── pretrain_graphs/      # Facebook, LiveJournal samples
```

## Experiment 1.1: Graph Property Profiling

### Goal
Quantify and compare structural properties between pre-training corpus and downstream tasks to identify systematic mismatches.

### Implementation Requirements

```python
"""
diagnostics/property_analysis.py - Compute structural properties for all graphs

Required metrics:
1. Edge homophily ratio: h = |{(u,v) ∈ E : y_u = y_v}| / |E|
2. Conductance: φ(G) = min_S φ(S) where φ(S) = cut(S,S̄)/(min(vol(S),vol(S̄)))
3. Average clustering coefficient
4. Degree assortativity coefficient
5. Spectral gap (second smallest eigenvalue of Laplacian)
6. Effective diameter (90th percentile of shortest paths)

Integration points:
- Uses utils/sampling.py for subgraph extraction
- Extends datasets/dataset/ for new dataset loading
- Integrates with models/gcc_graphcontrol.py for model analysis
"""
```

### Datasets to Analyze

**Pre-training corpus** (from GCC paper):
- Academia, DBLP, Facebook, IMDB, LiveJournal

**Downstream datasets** - Need to obtain:
- **Homophilic**: Cora, CiteSeer, PubMed (h > 0.7)
- **Heterophilic**: Texas, Wisconsin, Actor, Squirrel, Chameleon (h < 0.3)
- **Mixed**: Amazon-Photo, Coauthor-Physics, US-Airport, Hindex

### Key Analysis Points
1. Create distribution plots comparing pre-training vs downstream properties
2. Calculate Wasserstein distance between property distributions
3. Identify "outlier" downstream graphs with extreme property gaps
4. Compute statistical significance of property differences (t-test, KS-test)

### Integration with Existing Code
```python
# Extend datasets/dataset/__init__.py
from .heterophilic import Texas, Wisconsin, Actor, Chameleon, Squirrel
from .pretrain import Facebook, LiveJournal, DBLP_large

# Hook into utils/augmentation.py
def augment_with_property_tracking(graph, track_properties=True):
    if track_properties:
        properties = compute_graph_properties(graph)
        log_properties(properties)
    return original_augmentation(graph)
```

## Experiment 1.2: Condition Quality Analysis

### Goal
Analyze the quality and effectiveness of feature-based conditions in capturing relevant structural information for different types of graphs.

### Implementation Requirements

```python
"""
diagnostics/condition_quality.py - Analyze the quality of feature-based conditions

Key measurements:
1. Overlap between feature-based adjacency A' and true adjacency A
2. Spectral alignment between Laplacian eigenspaces
3. Message passing simulation differences
4. Gradient flow analysis during fine-tuning

Integration:
- models/gcc_graphcontrol.py: Extract intermediate conditions
- utils/transforms.py: Access graph transformation utilities
- utils/normalize.py: Use normalization methods
"""
```

### Specific Analyses

1. **Adjacency Alignment Score**:
   - Precision/Recall of edges in A' vs A
   - Jaccard similarity of neighborhoods
   - F1-score for edge prediction

2. **Spectral Distance**:
   - Compare top-k eigenvalues of L_A' vs L_A
   - Measure subspace angles between eigenvector spaces
   - Wasserstein distance between spectral distributions

3. **Information Propagation Test**:
   - Simulate k-step random walks on both graphs
   - Measure KL divergence in node visit distributions
   - Compare heat diffusion patterns

4. **Gradient Analysis**:
   - Track gradient magnitudes through Zero MLPs
   - Measure gradient alignment between frozen and trainable branches
   - Identify gradient vanishing/explosion patterns

### Integration with GraphControl
```python
# Modify models/gcc_graphcontrol.py
class GraphControl(nn.Module):
    def forward(self, x, condition):
        # Add diagnostic logging
        if self.diagnostic_mode:
            self.condition_analyzer.log_condition(condition)
            self.condition_analyzer.log_gradients(x.grad)
        # ... existing forward pass
```

## Experiment 1.3: Performance Correlation Analysis

### Goal
Establish quantitative relationship between property mismatch and performance degradation to validate our hypothesis.

### Implementation Requirements

```python
"""
diagnostics/correlation_study.py - Correlate property gaps with performance

Analysis pipeline:
1. Compute property distance metrics
2. Track fine-tuning performance curves
3. Statistical correlation analysis
4. Identify critical thresholds
"""
```

### Statistical Tests Required
1. **Pearson/Spearman correlation** between property gaps and performance
2. **Linear/polynomial regression** with confidence intervals
3. **Threshold analysis**: Identify property values where performance drops >10%
4. **ANOVA**: Test if property-based graph groupings have significantly different performance

### Integration with Training Pipeline
```python
# Modify graphcontrol.py
from diagnostics.correlation_study import PerformanceTracker

tracker = PerformanceTracker()
for epoch in range(num_epochs):
    # ... training code
    metrics = evaluate(model, val_loader)
    properties = compute_properties(graph)
    tracker.log(epoch, metrics, properties)
    
# Generate correlation report
tracker.generate_correlation_report()
```

## Expected Outputs

### Visualizations

1. **Property Distribution Plots**:
   - Box plots showing property ranges across dataset groups
   - Violin plots for detailed distribution shapes
   - Heatmap of all properties across all datasets

2. **Correlation Analysis**:
   - Scatter plots: Property gap vs Performance drop
   - Correlation matrix heatmap
   - Regression plots with confidence bands

3. **Spectral Alignment Visualization**:
   - PCA/t-SNE of Laplacian eigenspaces
   - Eigenvalue distribution comparisons
   - Eigenvector alignment matrices

4. **Condition Quality Plots**:
   - Precision-Recall curves for edge prediction
   - Gradient flow visualizations
   - Message passing divergence over layers

### Quantitative Results Tables

#### Table 1: Graph Property Summary
```
Dataset      | Homophily | Conductance | Clustering | Assortativity | Spectral_Gap | Diameter
-------------|-----------|-------------|------------|---------------|--------------|----------
# Pretrain
Facebook     | 0.65      | 0.23        | 0.42       | 0.18          | 0.08         | 8
LiveJournal  | 0.72      | 0.19        | 0.38       | 0.22          | 0.05         | 9
# Homophilic
Cora         | 0.81      | 0.15        | 0.51       | 0.45          | 0.12         | 6
# Heterophilic
Texas        | 0.11      | 0.42        | 0.18       | -0.15         | 0.35         | 4
```

#### Table 2: Condition Quality Metrics
```
Dataset | Edge_Precision | Edge_Recall | Spectral_Distance | Diffusion_KL | Gradient_Norm
--------|----------------|-------------|-------------------|--------------|---------------
Cora    | 0.73           | 0.65        | 0.18              | 0.22         | 1.24
Texas   | 0.31           | 0.28        | 0.67              | 0.89         | 0.43
```

#### Table 3: Performance Correlation Results
```
Property_Gap      | Correlation | p-value | R²    | Critical_Threshold
------------------|-------------|---------|-------|-------------------
Homophily_diff    | -0.82       | 0.001   | 0.67  | 0.35
Conductance_diff  | -0.65       | 0.012   | 0.42  | 0.28
Spectral_diff     | -0.71       | 0.005   | 0.50  | 0.45
```

### Statistical Reports

1. **Hypothesis Test Results**: 
   - H0: No correlation between property mismatch and performance
   - Statistical significance levels for each property

2. **Regression Models**:
   - Performance = β₀ + β₁(homophily_gap) + β₂(conductance_gap) + ε
   - Model fit statistics and residual analysis

3. **Failure Case Analysis**:
   - List of datasets where GraphControl fails (>20% performance drop)
   - Common properties of failure cases

## Critical Implementation Notes

1. **GPU Memory Management**: 
   - Batch eigenvalue computations for large graphs
   - Use sparse matrix operations where possible
   - Implement checkpointing for long-running analyses

2. **Reproducibility**:
   - Set random seeds: `torch.manual_seed(42)`, `np.random.seed(42)`
   - Log all hyperparameters in YAML configs
   - Version control computed properties

3. **Error Handling**:
   - Handle disconnected components in heterophilic graphs
   - Check for numerical stability in eigenvalue computation
   - Validate property ranges (e.g., homophily ∈ [0,1])

4. **Efficiency Optimizations**:
   - Cache computed properties in `diagnostics/results/properties/`
   - Parallelize property computation across datasets
   - Use approximation algorithms for large graphs (e.g., conductance)

## Success Criteria

Phase 1 is successful if we can:

1. **Quantitative Goals**:
   - Show statistically significant correlation (p < 0.05) between property mismatch and performance
   - Identify at least 3 structural properties that predict failure cases with >70% accuracy
   - Demonstrate >15% performance gap between property-aligned and misaligned datasets

2. **Scientific Insights**:
   - Determine which properties are most critical (homophily vs conductance vs others)
   - Identify property ranges where GraphControl remains robust
   - Understand failure modes through gradient and spectral analysis

3. **Actionable Outcomes**:
   - Clear recommendations for Phase 2 improvements
   - Specific thresholds for adaptive mechanisms
   - Priority list of properties to address

## Next Steps After Phase 1

Based on diagnostic results, we will:

1. **If homophily mismatch is critical** → Design adaptive threshold mechanisms
2. **If conductance matters most** → Implement property-aware condition generation
3. **If spectral alignment is poor** → Develop consistency regularization
4. **If gradient issues exist** → Redesign Zero MLP architecture

## Questions for Implementation

When implementing, consider:
- Should we use full graphs or sampled subgraphs for property computation?
- How many random samples for reliable conductance estimation (100? 1000?)?
- Should we compute properties on raw features or after transformation?
- What's the minimum dataset size for statistically valid conclusions?

---

*This document provides comprehensive guidance ONLY for Phase 1 diagnostic experiments. Update sections marked with results as experiments progress.*