#!/bin/bash

# ============================================================================
# Eigenvalue Distribution Analysis - All Datasets
# ============================================================================

echo "================================================================"
echo "Eigenvalue Distribution Analysis"
echo "================================================================"
echo ""

# Create output directory
mkdir -p eigenvalue_plots

# Datasets to analyze
DATASETS=("Chameleon" "Squirrel" "Cora_ML" "Photo" "Actor")

# Run analysis for each dataset
for dataset in "${DATASETS[@]}"; do
    echo "----------------------------------------"
    echo "Analyzing: $dataset"
    echo "----------------------------------------"

    python analyze_eigenvalue_distribution.py \
        --dataset $dataset \
        --output_dir eigenvalue_plots

    if [ $? -eq 0 ]; then
        echo "✓ $dataset completed"
    else
        echo "✗ $dataset failed"
    fi
    echo ""
done

echo "================================================================"
echo "All analyses complete!"
echo "================================================================"
echo "Plots saved in: eigenvalue_plots/"
echo ""
echo "Summary of findings:"
echo "  - Check adaptive cutoff values for each dataset"
echo "  - Compare with homophily ratios"
echo "  - Homophilic datasets should have cutoff < 1.0"
echo "  - Heterophilic datasets should have cutoff ~ 1.0"
echo ""
