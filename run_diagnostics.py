#!/usr/bin/env python3
"""
Main script to run Phase 1 diagnostic experiments.

Usage:
    python run_diagnostics.py --config diagnostics/configs/phase1_config.yaml
    python run_diagnostics.py --experiment property_analysis --dataset Cora
    python run_diagnostics.py --experiment all
"""

import argparse
import sys
import os
import torch
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from diagnostics.property_analysis import GraphPropertyAnalyzer
from diagnostics.condition_quality import ConditionQualityAnalyzer
from diagnostics.correlation_study import PerformanceTracker
from diagnostics.visualization import DiagnosticVisualizer
from diagnostics.utils import (
    set_random_seeds,
    ExperimentLogger,
    load_experiment_config,
    validate_graph_data,
    print_experiment_summary
)
from datasets import NodeDataset
import torch_geometric.transforms as T
from torch_geometric.datasets import Planetoid, WebKB, WikipediaNetwork, Actor


class DiagnosticRunner:
    """Main runner for diagnostic experiments."""

    def __init__(self, config_path: str = None):
        """Initialize diagnostic runner."""
        if config_path and os.path.exists(config_path):
            self.config = load_experiment_config(config_path)
        else:
            self.config = self._default_config()

        # Set random seeds
        set_random_seeds(self.config.get('random_seed', 42))

        # Initialize components
        self.property_analyzer = GraphPropertyAnalyzer()
        self.condition_analyzer = ConditionQualityAnalyzer()
        self.performance_tracker = PerformanceTracker()
        self.visualizer = DiagnosticVisualizer()
        self.logger = ExperimentLogger()

        self.logger.log("Diagnostic runner initialized")

    def _default_config(self):
        """Return default configuration."""
        return {
            'random_seed': 42,
            'property_analysis': {'enabled': True},
            'condition_quality': {'enabled': True},
            'correlation_study': {'enabled': True},
            'visualization': {'enabled': True}
        }

    def load_dataset(self, dataset_name: str):
        """
        Load dataset from various sources.

        Args:
            dataset_name: Name of dataset to load

        Returns:
            PyG Data object
        """
        # Try existing datasets first
        existing_datasets = ['Photo', 'Physics', 'usa', 'brazil', 'europe',
                           'DBLP', 'Cora_ML', 'Hindex']

        if dataset_name in existing_datasets:
            self.logger.log(f"Loading from existing dataset: {dataset_name}")
            dataset = NodeDataset(dataset_name)
            return dataset.data

        # Try PyTorch Geometric datasets
        data_path = './datasets/data'

        # Planetoid datasets (Cora, CiteSeer, PubMed)
        if dataset_name in ['Cora', 'CiteSeer', 'PubMed']:
            self.logger.log(f"Loading Planetoid dataset: {dataset_name}")
            dataset = Planetoid(root=data_path, name=dataset_name)
            return dataset[0]

        # WebKB datasets (Cornell, Texas, Wisconsin)
        if dataset_name in ['Cornell', 'Texas', 'Wisconsin']:
            self.logger.log(f"Loading WebKB dataset: {dataset_name}")
            dataset = WebKB(root=data_path, name=dataset_name)
            return dataset[0]

        # Wikipedia networks (Chameleon, Squirrel)
        if dataset_name in ['Chameleon', 'Squirrel']:
            self.logger.log(f"Loading Wikipedia network: {dataset_name}")
            dataset = WikipediaNetwork(root=data_path, name=dataset_name)
            return dataset[0]

        # Actor dataset
        if dataset_name == 'Actor':
            self.logger.log(f"Loading Actor dataset")
            dataset = Actor(root=data_path)
            return dataset[0]

        raise ValueError(f"Unknown dataset: {dataset_name}. Available datasets: "
                        f"{existing_datasets + ['Cora', 'CiteSeer', 'PubMed', 'Cornell', 'Texas', 'Wisconsin', 'Chameleon', 'Squirrel', 'Actor']}")

    def run_property_analysis_demo(self, dataset_name: str = "Cora"):
        """
        Run property analysis on a single dataset (demo).

        Args:
            dataset_name: Name of dataset to analyze
        """
        self.logger.log(f"Running property analysis demo on {dataset_name}")

        try:
            # Load dataset
            self.logger.log(f"Loading dataset: {dataset_name}")
            data = self.load_dataset(dataset_name)

            # Validate data
            is_valid, error_msg = validate_graph_data(data)
            if not is_valid:
                self.logger.log(f"Invalid data: {error_msg}", level="ERROR")
                return

            # Compute properties
            self.logger.log("Computing graph properties...")
            properties = self.property_analyzer.analyze_dataset(
                data,
                dataset_name,
                save_results=True
            )

            # Print results
            print("\n" + "=" * 80)
            print(f"Graph Properties for {dataset_name}".center(80))
            print("=" * 80)
            print(f"Number of nodes:      {properties['num_nodes']}")
            print(f"Number of edges:      {properties['num_edges']}")
            print(f"Homophily:            {properties['homophily']:.4f}")
            print(f"Conductance:          {properties['conductance']:.4f}")
            print(f"Clustering:           {properties['clustering']:.4f}")
            print(f"Assortativity:        {properties['assortativity']:.4f}")
            print(f"Spectral gap:         {properties['spectral_gap']:.4f}")
            print(f"Effective diameter:   {properties['effective_diameter']:.2f}")
            print("=" * 80 + "\n")

            return properties

        except Exception as e:
            self.logger.log(f"Error in property analysis: {str(e)}", level="ERROR")
            import traceback
            traceback.print_exc()
            return None

    def run_multiple_datasets(self, dataset_names: list):
        """
        Run property analysis on multiple datasets.

        Args:
            dataset_names: List of dataset names
        """
        self.logger.log(f"Analyzing {len(dataset_names)} datasets")

        all_properties = []

        for dataset_name in dataset_names:
            self.logger.log(f"\nProcessing {dataset_name}...")

            try:
                data = self.load_dataset(dataset_name)
                properties = self.property_analyzer.analyze_dataset(
                    data,
                    dataset_name,
                    save_results=True
                )
                all_properties.append(properties)

            except Exception as e:
                self.logger.log(f"Failed to process {dataset_name}: {str(e)}", level="WARNING")
                continue

        # Generate summary table
        if all_properties:
            print("\n" + self.property_analyzer.generate_summary_table(all_properties))

            # # Create visualizations
            # if self.config.get('visualization', {}).get('enabled', True):
            #     self.logger.log("Generating visualizations...")

            #     # For demo, split into pretrain vs downstream
            #     pretrain = all_properties[:len(all_properties)//2]
            #     downstream = all_properties[len(all_properties)//2:]

            #     if pretrain and downstream:
            #         self.visualizer.plot_property_distributions(pretrain, downstream)
            #         self.visualizer.plot_property_heatmap(all_properties)

        return all_properties

    def run_condition_quality_demo(self, dataset_name: str = "Cora"):
        """
        Run condition quality analysis demo.

        Args:
            dataset_name: Name of dataset
        """
        self.logger.log(f"Running condition quality demo on {dataset_name}")

        try:
            data = self.load_dataset(dataset_name)

            # For demo: Create a simple feature-based condition
            # (In real use, this would come from the GraphControl model)
            from utils.transforms import obtain_attributes

            self.logger.log("Computing feature-based adjacency...")
            x_sim = obtain_attributes(data, use_adj=False)

            # Compute similarity-based edges (simple threshold)
            similarity = torch.mm(x_sim, x_sim.t())
            threshold = similarity.mean()
            condition_edge_index = (similarity > threshold).nonzero(as_tuple=False).t()

            self.logger.log("Analyzing condition quality...")
            metrics = self.condition_analyzer.compute_all_metrics(
                data.x,
                data.edge_index,
                condition_edge_index,
                dataset_name
            )

            # Print results
            print("\n" + "=" * 80)
            print(f"Condition Quality Metrics for {dataset_name}".center(80))
            print("=" * 80)
            print(f"Edge Precision:       {metrics['edge_precision']:.4f}")
            print(f"Edge Recall:          {metrics['edge_recall']:.4f}")
            print(f"Edge F1:              {metrics['edge_f1']:.4f}")
            print(f"Edge Jaccard:         {metrics['edge_jaccard']:.4f}")
            print(f"Eigenvalue Distance:  {metrics['eigenvalue_distance']:.4f}")
            print(f"Diffusion KL:         {metrics['diffusion_kl']:.4f}")
            print("=" * 80 + "\n")

            return metrics

        except Exception as e:
            self.logger.log(f"Error in condition quality analysis: {str(e)}", level="ERROR")
            import traceback
            traceback.print_exc()
            return None

    def list_available_datasets(self):
        """List datasets available for analysis."""
        print("\n" + "=" * 80)
        print("Available Datasets for Analysis".center(80))
        print("=" * 80)

        print("\n📊 Project Datasets:")
        project_datasets = ["Photo", "Physics", "usa", "brazil", "europe", "DBLP", "Cora_ML", "Hindex"]
        for ds in project_datasets:
            print(f"  - {ds}")

        print("\n🏠 Homophilic Datasets (will auto-download):")
        homophilic = ["Cora", "CiteSeer", "PubMed"]
        for ds in homophilic:
            print(f"  - {ds}")

        print("\n🔀 Heterophilic Datasets (will auto-download):")
        heterophilic = ["Texas", "Wisconsin", "Cornell", "Chameleon", "Squirrel", "Actor"]
        for ds in heterophilic:
            print(f"  - {ds}")

        print("\n💡 Usage examples:")
        print("  python run_diagnostics.py --experiment property_analysis --dataset Cora")
        print("  python run_diagnostics.py --datasets Cora CiteSeer PubMed Texas")
        print("  python run_diagnostics.py --experiment all --dataset Hindex")

        print("\n⚠️  Note: First-time use will download datasets automatically from PyTorch Geometric")
        print("=" * 80 + "\n")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Run Phase 1 diagnostic experiments for GraphControl"
    )

    parser.add_argument(
        '--config',
        type=str,
        default='diagnostics/configs/phase1_config.yaml',
        help='Path to configuration file'
    )

    parser.add_argument(
        '--experiment',
        type=str,
        choices=['property_analysis', 'condition_quality', 'all', 'list'],
        default='property_analysis',
        help='Which experiment to run'
    )

    parser.add_argument(
        '--dataset',
        type=str,
        default='Cora',
        help='Dataset name for single-dataset experiments'
    )

    parser.add_argument(
        '--datasets',
        type=str,
        nargs='+',
        help='Multiple dataset names for batch analysis'
    )

    args = parser.parse_args()

    # Initialize runner
    config_path = args.config if os.path.exists(args.config) else None
    runner = DiagnosticRunner(config_path)

    # List datasets
    if args.experiment == 'list':
        runner.list_available_datasets()
        return

    # Run experiments
    if args.experiment == 'property_analysis':
        if args.datasets:
            runner.run_multiple_datasets(args.datasets)
        else:
            runner.run_property_analysis_demo(args.dataset)

    elif args.experiment == 'condition_quality':
        runner.run_condition_quality_demo(args.dataset)

    elif args.experiment == 'all':
        print("\nRunning all diagnostic experiments...\n")

        # Property analysis
        print("\n### 1. Property Analysis ###")
        datasets = args.datasets if args.datasets else [args.dataset]
        runner.run_multiple_datasets(datasets)

        # Condition quality
        print("\n### 2. Condition Quality Analysis ###")
        runner.run_condition_quality_demo(args.dataset)

        print("\n=== All experiments complete ===\n")


if __name__ == "__main__":
    main()
