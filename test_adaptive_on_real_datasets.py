#!/usr/bin/env python3
"""
Test adaptive components on real datasets.

Validates that:
1. Structural homophily estimates correlate with label homophily
2. Adaptive thresholds are reasonable
3. Condition generation works without errors
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import torch
from datasets import NodeDataset
from diagnostics.adaptive import (
    QuickPropertyEstimator,
    AdaptiveThreshold,
    HeterophilicConditionGenerator
)
from run_diagnostics import DiagnosticRunner


def test_on_dataset(dataset_name: str):
    """Test adaptive components on a specific dataset."""
    print(f"\n{'='*80}")
    print(f"Testing on {dataset_name}")
    print(f"{'='*80}")

    try:
        # Load dataset
        runner = DiagnosticRunner()
        data = runner.load_dataset(dataset_name)

        print(f"Graph: {data.num_nodes} nodes, {data.edge_index.size(1)//2} edges")

        # 1. Estimate properties
        print("\n1. Property Estimation:")
        estimator = QuickPropertyEstimator()
        props = estimator.estimate_all_properties(data.edge_index, data.num_nodes)

        structural_h = props['homophily']
        print(f"   Structural homophily: {structural_h:.3f}")

        # Compute label homophily if available
        if hasattr(data, 'y') and data.y is not None:
            edge_index = data.edge_index
            y = data.y
            same_label = (y[edge_index[0]] == y[edge_index[1]]).sum().item()
            label_h = same_label / edge_index.size(1)
            print(f"   Label homophily:      {label_h:.3f}")
            print(f"   Difference:           {abs(structural_h - label_h):.3f}")
        else:
            label_h = None
            print("   Label homophily:      N/A (no labels)")

        # 2. Compute adaptive threshold
        print("\n2. Adaptive Threshold:")
        threshold_computer = AdaptiveThreshold()
        threshold, msg = threshold_computer.compute_with_info(structural_h)
        print(f"   Threshold: {threshold:.3f}")
        print(f"   Mode: {msg}")

        # 3. Generate condition
        print("\n3. Condition Generation:")
        cond_gen = HeterophilicConditionGenerator()

        # Use small sample for large graphs
        if data.num_nodes > 2000:
            print("   [Using 2000-node sample for large graph]")
            sample_idx = torch.randperm(data.num_nodes)[:2000]
            sample_features = data.x[sample_idx]
        else:
            sample_features = data.x

        condition = cond_gen.generate_condition(
            sample_features,
            structural_h,
            threshold
        )

        print(f"   {cond_gen.get_last_info()}")
        print(f"   Condition shape: {condition.shape}")

        # Check for issues
        if torch.isnan(condition).any():
            print("   ⚠️  WARNING: NaN values in condition!")
        elif torch.isinf(condition).any():
            print("   ⚠️  WARNING: Inf values in condition!")
        else:
            print("   ✓ Condition is valid (no NaN/Inf)")

        return {
            'dataset': dataset_name,
            'structural_h': structural_h,
            'label_h': label_h,
            'threshold': threshold,
            'mode': msg,
            'condition_valid': not (torch.isnan(condition).any() or torch.isinf(condition).any())
        }

    except Exception as e:
        print(f"\n❌ ERROR: {str(e)}")
        import traceback
        traceback.print_exc()
        return None


def main():
    """Test all 6 datasets."""
    datasets = ['Cora_ML', 'Photo', 'DBLP', 'Chameleon', 'Squirrel', 'Actor']

    print("=" * 80)
    print("Testing Adaptive Components on Real Datasets")
    print("=" * 80)

    results = []
    for dataset_name in datasets:
        result = test_on_dataset(dataset_name)
        if result:
            results.append(result)

    # Summary table
    print("\n\n" + "=" * 80)
    print("SUMMARY TABLE")
    print("=" * 80)

    print(f"\n{'Dataset':<12} | {'Struct H':<9} | {'Label H':<8} | {'Diff':<6} | "
          f"{'Threshold':<10} | {'Mode':<25}")
    print("-" * 90)

    for r in results:
        struct_h = r['structural_h']
        label_h = r['label_h'] if r['label_h'] is not None else float('nan')
        diff = abs(struct_h - label_h) if r['label_h'] is not None else float('nan')
        threshold = r['threshold']
        mode = r['mode'][:25]

        print(f"{r['dataset']:<12} | {struct_h:<9.3f} | {label_h:<8.3f} | "
              f"{diff:<6.3f} | {threshold:<10.3f} | {mode:<25}")

    print("\n" + "=" * 80)
    print("All tests completed!")
    print("=" * 80)


if __name__ == "__main__":
    main()
