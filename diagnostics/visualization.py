"""
Visualization Module

Plotting utilities for diagnostic experiments including:
1. Property distribution plots
2. Correlation analysis visualizations
3. Spectral alignment visualizations
4. Condition quality plots
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Optional
import os


class DiagnosticVisualizer:
    """Visualizer for diagnostic experiment results."""

    def __init__(self, plots_dir: str = "diagnostics/results/plots"):
        """
        Initialize the visualizer.

        Args:
            plots_dir: Directory to save plots
        """
        self.plots_dir = plots_dir
        os.makedirs(plots_dir, exist_ok=True)

        # Set style
        sns.set_style("whitegrid")
        plt.rcParams['figure.figsize'] = (10, 6)
        plt.rcParams['font.size'] = 11

    def plot_property_distributions(
        self,
        pretrain_props: List[Dict],
        downstream_props: List[Dict],
        save_name: str = "property_distributions.png"
    ):
        """
        Create box plots comparing property distributions.

        Args:
            pretrain_props: List of property dicts for pretrain graphs
            downstream_props: List of property dicts for downstream graphs
            save_name: Filename to save plot
        """
        property_keys = ['homophily', 'conductance', 'clustering',
                        'assortativity', 'spectral_gap', 'effective_diameter']

        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        axes = axes.flatten()

        for idx, key in enumerate(property_keys):
            ax = axes[idx]

            pretrain_values = [p[key] for p in pretrain_props
                             if not np.isnan(p.get(key, np.nan))]
            downstream_values = [p[key] for p in downstream_props
                               if not np.isnan(p.get(key, np.nan))]

            data = [pretrain_values, downstream_values]
            labels = ['Pre-train', 'Downstream']

            bp = ax.boxplot(data, labels=labels, patch_artist=True)

            # Color boxes
            colors = ['lightblue', 'lightcoral']
            for patch, color in zip(bp['boxes'], colors):
                patch.set_facecolor(color)

            ax.set_title(key.replace('_', ' ').title())
            ax.set_ylabel('Value')
            ax.grid(True, alpha=0.3)

        plt.tight_layout()
        filepath = os.path.join(self.plots_dir, save_name)
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Saved property distribution plot to {filepath}")

    def plot_property_violin(
        self,
        pretrain_props: List[Dict],
        downstream_props: List[Dict],
        save_name: str = "property_violin.png"
    ):
        """
        Create violin plots for detailed distribution shapes.

        Args:
            pretrain_props: List of property dicts for pretrain graphs
            downstream_props: List of property dicts for downstream graphs
            save_name: Filename to save plot
        """
        property_keys = ['homophily', 'conductance', 'clustering',
                        'assortativity', 'spectral_gap', 'effective_diameter']

        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        axes = axes.flatten()

        for idx, key in enumerate(property_keys):
            ax = axes[idx]

            pretrain_values = [p[key] for p in pretrain_props
                             if not np.isnan(p.get(key, np.nan))]
            downstream_values = [p[key] for p in downstream_props
                               if not np.isnan(p.get(key, np.nan))]

            # Prepare data for seaborn
            import pandas as pd
            data = pd.DataFrame({
                'Value': pretrain_values + downstream_values,
                'Type': ['Pre-train'] * len(pretrain_values) +
                       ['Downstream'] * len(downstream_values)
            })

            sns.violinplot(data=data, x='Type', y='Value', ax=ax)
            ax.set_title(key.replace('_', ' ').title())
            ax.set_ylabel('Value')
            ax.grid(True, alpha=0.3)

        plt.tight_layout()
        filepath = os.path.join(self.plots_dir, save_name)
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Saved property violin plot to {filepath}")

    def plot_property_heatmap(
        self,
        properties_list: List[Dict],
        save_name: str = "property_heatmap.png"
    ):
        """
        Create heatmap of all properties across all datasets.

        Args:
            properties_list: List of property dictionaries
            save_name: Filename to save plot
        """
        property_keys = ['homophily', 'conductance', 'clustering',
                        'assortativity', 'spectral_gap', 'effective_diameter']

        # Build matrix
        dataset_names = [p['graph_name'] for p in properties_list]
        matrix = []

        for props in properties_list:
            row = [props.get(key, np.nan) for key in property_keys]
            matrix.append(row)

        matrix = np.array(matrix)

        # Create heatmap
        fig, ax = plt.subplots(figsize=(10, len(dataset_names) * 0.5))

        im = ax.imshow(matrix, cmap='RdYlBu_r', aspect='auto')

        # Set ticks
        ax.set_xticks(np.arange(len(property_keys)))
        ax.set_yticks(np.arange(len(dataset_names)))
        ax.set_xticklabels([k.replace('_', '\n') for k in property_keys])
        ax.set_yticklabels(dataset_names)

        # Rotate the tick labels
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

        # Add colorbar
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label('Property Value', rotation=270, labelpad=20)

        # Add text annotations
        for i in range(len(dataset_names)):
            for j in range(len(property_keys)):
                if not np.isnan(matrix[i, j]):
                    text = ax.text(j, i, f'{matrix[i, j]:.2f}',
                                 ha="center", va="center", color="black", fontsize=8)

        ax.set_title("Graph Property Heatmap")
        plt.tight_layout()

        filepath = os.path.join(self.plots_dir, save_name)
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Saved property heatmap to {filepath}")

    def plot_correlation_scatter(
        self,
        property_gaps: List[float],
        performances: List[float],
        property_name: str,
        dataset_names: Optional[List[str]] = None,
        save_name: Optional[str] = None
    ):
        """
        Create scatter plot showing correlation between property gap and performance.

        Args:
            property_gaps: List of property gap values
            performances: List of performance values
            property_name: Name of the property
            dataset_names: Optional list of dataset names for labels
            save_name: Filename to save plot
        """
        fig, ax = plt.subplots(figsize=(10, 6))

        ax.scatter(property_gaps, performances, alpha=0.6, s=100)

        # Add dataset labels if provided
        if dataset_names:
            for i, name in enumerate(dataset_names):
                ax.annotate(name, (property_gaps[i], performances[i]),
                          xytext=(5, 5), textcoords='offset points',
                          fontsize=8, alpha=0.7)

        # Fit and plot regression line
        z = np.polyfit(property_gaps, performances, 1)
        p = np.poly1d(z)
        x_line = np.linspace(min(property_gaps), max(property_gaps), 100)
        ax.plot(x_line, p(x_line), "r--", alpha=0.8, linewidth=2,
               label=f'Linear fit: y={z[0]:.3f}x+{z[1]:.3f}')

        # Compute correlation
        from scipy.stats import pearsonr
        r, p_value = pearsonr(property_gaps, performances)

        ax.set_xlabel(f'{property_name} Gap')
        ax.set_ylabel('Performance')
        ax.set_title(f'Performance vs {property_name} Gap\n(r={r:.3f}, p={p_value:.4f})')
        ax.legend()
        ax.grid(True, alpha=0.3)

        if save_name is None:
            save_name = f"correlation_{property_name.lower()}.png"

        filepath = os.path.join(self.plots_dir, save_name)
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Saved correlation scatter plot to {filepath}")

    def plot_correlation_matrix(
        self,
        correlations: Dict[str, Dict],
        save_name: str = "correlation_matrix.png"
    ):
        """
        Create heatmap of correlation coefficients.

        Args:
            correlations: Dictionary of correlation results
            save_name: Filename to save plot
        """
        property_names = list(correlations.keys())
        pearson_rs = [correlations[k]['pearson_r'] for k in property_names]
        p_values = [correlations[k]['pearson_p'] for k in property_names]
        r_squareds = [correlations[k]['r_squared'] for k in property_names]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

        # Plot Pearson correlation coefficients
        colors = ['green' if p < 0.05 else 'orange' if p < 0.1 else 'red'
                 for p in p_values]

        ax1.barh(property_names, pearson_rs, color=colors, alpha=0.7)
        ax1.set_xlabel('Pearson Correlation Coefficient')
        ax1.set_title('Property Gap vs Performance Correlation')
        ax1.axvline(x=0, color='black', linestyle='-', linewidth=0.5)
        ax1.grid(True, alpha=0.3, axis='x')

        # Add significance markers
        for i, (r, p) in enumerate(zip(pearson_rs, p_values)):
            marker = '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else 'ns'
            ax1.text(r, i, f' {marker}', va='center', fontweight='bold')

        # Plot R² values
        ax2.barh(property_names, r_squareds, color='steelblue', alpha=0.7)
        ax2.set_xlabel('R² (Coefficient of Determination)')
        ax2.set_title('Model Fit Quality')
        ax2.grid(True, alpha=0.3, axis='x')

        plt.tight_layout()
        filepath = os.path.join(self.plots_dir, save_name)
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Saved correlation matrix to {filepath}")

    def plot_regression_with_confidence(
        self,
        property_gaps: List[float],
        performances: List[float],
        property_name: str,
        save_name: Optional[str] = None
    ):
        """
        Plot regression line with confidence bands.

        Args:
            property_gaps: List of property gap values
            performances: List of performance values
            property_name: Name of the property
            save_name: Filename to save plot
        """
        from scipy import stats

        fig, ax = plt.subplots(figsize=(10, 6))

        x = np.array(property_gaps)
        y = np.array(performances)

        # Scatter plot
        ax.scatter(x, y, alpha=0.6, s=100, label='Data points')

        # Linear regression
        slope, intercept, r_value, p_value, std_err = stats.linregress(x, y)

        # Prediction line
        x_line = np.linspace(x.min(), x.max(), 100)
        y_pred = slope * x_line + intercept
        ax.plot(x_line, y_pred, 'r-', linewidth=2, label='Linear fit')

        # Confidence interval
        predict_y = slope * x + intercept
        residuals = y - predict_y
        s_err = np.sqrt(np.sum(residuals**2) / (len(x) - 2))
        t = stats.t.ppf(0.975, len(x) - 2)
        confidence = t * s_err * np.sqrt(1/len(x) + (x_line - x.mean())**2 / np.sum((x - x.mean())**2))

        ax.fill_between(x_line, y_pred - confidence, y_pred + confidence,
                       alpha=0.2, color='red', label='95% Confidence')

        ax.set_xlabel(f'{property_name} Gap')
        ax.set_ylabel('Performance')
        ax.set_title(f'Regression Analysis: Performance vs {property_name} Gap\n' +
                    f'(R²={r_value**2:.3f}, p={p_value:.4f})')
        ax.legend()
        ax.grid(True, alpha=0.3)

        if save_name is None:
            save_name = f"regression_{property_name.lower()}.png"

        filepath = os.path.join(self.plots_dir, save_name)
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Saved regression plot to {filepath}")

    def plot_gradient_flow(
        self,
        gradient_logs: List[Dict],
        save_name: str = "gradient_flow.png"
    ):
        """
        Visualize gradient flow over training.

        Args:
            gradient_logs: List of gradient log dictionaries
            save_name: Filename to save plot
        """
        if not gradient_logs:
            print("No gradient logs to plot")
            return

        fig, ax = plt.subplots(figsize=(12, 6))

        # Extract gradient norms
        steps = [log['step'] for log in gradient_logs]
        norm_keys = [k for k in gradient_logs[0].keys()
                    if k.endswith('_norm') and k != 'step']

        for key in norm_keys:
            norms = [log[key] for log in gradient_logs if key in log]
            ax.plot(steps[:len(norms)], norms, label=key.replace('_norm', ''),
                   alpha=0.7, linewidth=2)

        ax.set_xlabel('Training Step')
        ax.set_ylabel('Gradient Norm')
        ax.set_title('Gradient Flow During Training')
        ax.set_yscale('log')
        ax.legend()
        ax.grid(True, alpha=0.3)

        filepath = os.path.join(self.plots_dir, save_name)
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Saved gradient flow plot to {filepath}")

    def plot_eigenvalue_comparison(
        self,
        true_eigenvalues: np.ndarray,
        condition_eigenvalues: np.ndarray,
        graph_name: str,
        save_name: Optional[str] = None
    ):
        """
        Compare eigenvalue distributions.

        Args:
            true_eigenvalues: Eigenvalues of true Laplacian
            condition_eigenvalues: Eigenvalues of condition-based Laplacian
            graph_name: Name of the graph
            save_name: Filename to save plot
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

        # Eigenvalue spectrum
        ax1.plot(true_eigenvalues, 'o-', label='True Graph', alpha=0.7)
        ax1.plot(condition_eigenvalues, 's-', label='Condition Graph', alpha=0.7)
        ax1.set_xlabel('Index')
        ax1.set_ylabel('Eigenvalue')
        ax1.set_title(f'Eigenvalue Spectrum - {graph_name}')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # Distribution comparison
        ax2.hist(true_eigenvalues, bins=20, alpha=0.5, label='True Graph', density=True)
        ax2.hist(condition_eigenvalues, bins=20, alpha=0.5, label='Condition Graph', density=True)
        ax2.set_xlabel('Eigenvalue')
        ax2.set_ylabel('Density')
        ax2.set_title('Eigenvalue Distribution')
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()

        if save_name is None:
            save_name = f"eigenvalues_{graph_name.lower().replace(' ', '_')}.png"

        filepath = os.path.join(self.plots_dir, save_name)
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Saved eigenvalue comparison to {filepath}")
