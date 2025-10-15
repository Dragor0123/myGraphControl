# GraphControl Phase 1 Diagnostics

This module implements diagnostic experiments to quantify structural property mismatch between pre-training and downstream graphs in GraphControl.

## Quick Start

### 1. List Available Datasets
```bash
python run_diagnostics.py --experiment list
```

### 2. Analyze a Single Dataset
```bash
# Analyze Cora dataset properties
python run_diagnostics.py --experiment property_analysis --dataset Cora

# Analyze condition quality for CiteSeer
python run_diagnostics.py --experiment condition_quality --dataset CiteSeer
```

### 3. Analyze Multiple Datasets
```bash
python run_diagnostics.py --experiment property_analysis \
    --datasets Cora CiteSeer PubMed Texas Wisconsin
```

### 4. Run All Experiments
```bash
python run_diagnostics.py --experiment all --dataset Cora
```

## Module Structure

```
diagnostics/
├── __init__.py              # Module initialization
├── property_analysis.py     # Compute 6 structural properties
├── condition_quality.py     # Analyze condition effectiveness
├── correlation_study.py     # Performance correlation analysis
├── visualization.py         # Plotting utilities
├── utils.py                 # Helper functions
├── configs/
│   └── phase1_config.yaml   # Experiment configuration
└── results/
    ├── properties/          # Cached property computations
    ├── plots/              # Generated visualizations
    └── tables/             # Statistical results
```

## Experiments

### Experiment 1.1: Graph Property Profiling

Computes 6 structural properties:
- **Homophily**: Edge label agreement ratio
- **Conductance**: Graph partitioning quality
- **Clustering**: Transitivity coefficient
- **Assortativity**: Degree correlation
- **Spectral Gap**: Fiedler eigenvalue
- **Effective Diameter**: 90th percentile shortest path

**Usage:**
```python
from diagnostics.property_analysis import GraphPropertyAnalyzer
from datasets import NodeDataset

analyzer = GraphPropertyAnalyzer()
dataset = NodeDataset("Cora")
properties = analyzer.analyze_dataset(dataset.data, "Cora")
print(properties)
```

### Experiment 1.2: Condition Quality Analysis

Evaluates feature-based conditions:
- Adjacency alignment (precision/recall/F1)
- Spectral distance between Laplacians
- Message passing divergence
- Gradient flow tracking

**Usage:**
```python
from diagnostics.condition_quality import ConditionQualityAnalyzer

analyzer = ConditionQualityAnalyzer()
metrics = analyzer.compute_all_metrics(
    node_features,
    true_edge_index,
    condition_edge_index,
    "Cora"
)
```

### Experiment 1.3: Performance Correlation Analysis

Correlates property gaps with performance:
- Pearson/Spearman correlations
- Linear/polynomial regression
- Critical threshold identification
- Failure case analysis

**Usage:**
```python
from diagnostics.correlation_study import PerformanceTracker

tracker = PerformanceTracker()
correlations = tracker.correlate_properties_with_performance(
    property_gaps,
    performances,
    dataset_names
)
```

## Programmatic Usage

### Complete Analysis Pipeline

```python
from diagnostics import (
    GraphPropertyAnalyzer,
    ConditionQualityAnalyzer,
    PerformanceTracker,
    DiagnosticVisualizer
)
from datasets import NodeDataset

# Initialize
analyzer = GraphPropertyAnalyzer()
visualizer = DiagnosticVisualizer()

# Load datasets
datasets = ["Cora", "CiteSeer", "PubMed"]
all_properties = []

for name in datasets:
    data = NodeDataset(name).data
    props = analyzer.analyze_dataset(data, name)
    all_properties.append(props)

# Generate summary
table = analyzer.generate_summary_table(all_properties)
print(table)

# Visualize
pretrain_props = all_properties[:2]
downstream_props = all_properties[2:]
visualizer.plot_property_distributions(pretrain_props, downstream_props)
```

## Configuration

Edit `diagnostics/configs/phase1_config.yaml` to customize:
- Dataset paths
- Computational parameters (samples, thresholds)
- Statistical test settings
- Visualization options
- Caching behavior

## Output Files

Results are saved to `diagnostics/results/`:

- **Properties**: `properties/{dataset}_properties.json`
- **Plots**: `plots/*.png`
- **Tables**: `tables/*.json`
- **Cache**: `.cache/*.pkl`

## Requirements

Additional packages may be needed:
```bash
pip install torch torch_geometric networkx scipy scikit-learn matplotlib seaborn pyyaml
```

## Troubleshooting

**Memory issues with large graphs:**
- Enable caching: Set `use_cache: true` in config
- Use approximations: Set `use_approximation_for_large_graphs: true`
- Reduce samples: Lower `conductance_samples` and `diameter_sample_size`

**Missing datasets:**
- First run will auto-download from PyG
- Manually place in `diagnostic_data/` if needed

**Import errors:**
- Ensure you run from project root: `python run_diagnostics.py`
- Check Python path includes GraphControl directory

## Next Steps

After completing Phase 1 diagnostics:

1. Review correlation results to identify critical properties
2. Check failure cases in `results/tables/`
3. Examine visualizations in `results/plots/`
4. Proceed to Phase 2 improvements based on findings

See `CLAUDE.md` for full research context and methodology.
