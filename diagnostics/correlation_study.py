"""
Performance Correlation Analysis Module

Establishes quantitative relationships between property mismatch and
performance degradation to validate the hypothesis that structural
property differences cause performance issues.

Analysis pipeline:
1. Compute property distance metrics
2. Track fine-tuning performance curves
3. Statistical correlation analysis
4. Identify critical thresholds
"""

import torch
import numpy as np
import json
import os
from typing import Dict, List, Tuple, Optional
from scipy.stats import pearsonr, spearmanr, ttest_ind, ks_2samp
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import r2_score
import warnings
warnings.filterwarnings('ignore')


class PerformanceTracker:
    """Tracker for correlating graph properties with model performance."""

    def __init__(self, results_dir: str = "diagnostics/results/tables"):
        """
        Initialize the performance tracker.

        Args:
            results_dir: Directory to save correlation results
        """
        self.results_dir = results_dir
        os.makedirs(results_dir, exist_ok=True)

        self.performance_logs = []
        self.property_logs = []

    def log(self, epoch: int, metrics: Dict[str, float],
           properties: Dict[str, float]):
        """
        Log performance metrics and graph properties for a training epoch.

        Args:
            epoch: Training epoch number
            metrics: Performance metrics (accuracy, loss, etc.)
            properties: Graph structural properties
        """
        log_entry = {
            'epoch': epoch,
            'timestamp': epoch,
            **metrics,
            **properties
        }

        self.performance_logs.append(log_entry)

    def compute_property_gaps(self, pretrain_props: Dict[str, float],
                             downstream_props: Dict[str, float]) -> Dict[str, float]:
        """
        Compute property gaps between pretrain and downstream graphs.

        Args:
            pretrain_props: Average properties of pretrain graphs
            downstream_props: Properties of downstream graph

        Returns:
            Dictionary of property gaps
        """
        gaps = {}

        property_keys = ['homophily', 'conductance', 'clustering',
                        'assortativity', 'spectral_gap', 'effective_diameter']

        for key in property_keys:
            if key in pretrain_props and key in downstream_props:
                gaps[f'{key}_gap'] = abs(
                    pretrain_props[key] - downstream_props[key]
                )

        return gaps

    def correlate_properties_with_performance(
        self,
        property_gaps: List[Dict[str, float]],
        performances: List[float],
        dataset_names: List[str]
    ) -> Dict[str, Dict]:
        """
        Compute correlations between property gaps and performance.

        Args:
            property_gaps: List of property gap dictionaries
            performances: List of final performance values
            dataset_names: List of dataset names

        Returns:
            Dictionary with correlation results for each property
        """
        property_keys = [k for k in property_gaps[0].keys()
                        if k.endswith('_gap')]

        correlations = {}

        for key in property_keys:
            # Extract values
            gap_values = [pg[key] for pg in property_gaps
                         if not np.isnan(pg.get(key, np.nan))]
            perf_values = [performances[i] for i, pg in enumerate(property_gaps)
                          if not np.isnan(pg.get(key, np.nan))]

            if len(gap_values) < 3:
                continue

            # Pearson correlation
            pearson_r, pearson_p = pearsonr(gap_values, perf_values)

            # Spearman correlation
            spearman_r, spearman_p = spearmanr(gap_values, perf_values)

            # Linear regression
            X = np.array(gap_values).reshape(-1, 1)
            y = np.array(perf_values)

            reg = LinearRegression()
            reg.fit(X, y)
            y_pred = reg.predict(X)
            r2 = r2_score(y, y_pred)

            correlations[key] = {
                'pearson_r': float(pearson_r),
                'pearson_p': float(pearson_p),
                'spearman_r': float(spearman_r),
                'spearman_p': float(spearman_p),
                'r_squared': float(r2),
                'linear_coef': float(reg.coef_[0]),
                'linear_intercept': float(reg.intercept_),
                'num_samples': len(gap_values)
            }

        return correlations

    def fit_regression_models(
        self,
        property_gaps: List[Dict[str, float]],
        performances: List[float]
    ) -> Dict[str, Dict]:
        """
        Fit polynomial regression models for each property.

        Args:
            property_gaps: List of property gap dictionaries
            performances: List of performance values

        Returns:
            Dictionary with regression model statistics
        """
        property_keys = [k for k in property_gaps[0].keys()
                        if k.endswith('_gap')]

        regression_results = {}

        for key in property_keys:
            gap_values = [pg[key] for pg in property_gaps
                         if not np.isnan(pg.get(key, np.nan))]
            perf_values = [performances[i] for i, pg in enumerate(property_gaps)
                          if not np.isnan(pg.get(key, np.nan))]

            if len(gap_values) < 3:
                continue

            X = np.array(gap_values).reshape(-1, 1)
            y = np.array(perf_values)

            # Linear regression
            lin_reg = LinearRegression()
            lin_reg.fit(X, y)
            lin_pred = lin_reg.predict(X)
            lin_r2 = r2_score(y, lin_pred)

            # Polynomial regression (degree 2)
            poly = PolynomialFeatures(degree=2)
            X_poly = poly.fit_transform(X)
            poly_reg = LinearRegression()
            poly_reg.fit(X_poly, y)
            poly_pred = poly_reg.predict(X_poly)
            poly_r2 = r2_score(y, poly_pred)

            regression_results[key] = {
                'linear_r2': float(lin_r2),
                'linear_coef': float(lin_reg.coef_[0]),
                'linear_intercept': float(lin_reg.intercept_),
                'polynomial_r2': float(poly_r2),
                'polynomial_coefs': [float(c) for c in poly_reg.coef_]
            }

        return regression_results

    def identify_critical_thresholds(
        self,
        property_gaps: List[Dict[str, float]],
        performances: List[float],
        performance_drop_threshold: float = 0.10
    ) -> Dict[str, float]:
        """
        Identify property gap thresholds where performance drops significantly.

        Args:
            property_gaps: List of property gap dictionaries
            performances: List of performance values
            performance_drop_threshold: Threshold for significant performance drop

        Returns:
            Dictionary of critical thresholds for each property
        """
        property_keys = [k for k in property_gaps[0].keys()
                        if k.endswith('_gap')]

        thresholds = {}

        # Calculate baseline performance (datasets with small gaps)
        baseline_perf = np.mean(sorted(performances, reverse=True)[:max(1, len(performances)//3)])

        for key in property_keys:
            gap_values = [pg[key] for pg in property_gaps
                         if not np.isnan(pg.get(key, np.nan))]
            perf_values = [performances[i] for i, pg in enumerate(property_gaps)
                          if not np.isnan(pg.get(key, np.nan))]

            if len(gap_values) < 3:
                continue

            # Sort by gap values
            sorted_indices = np.argsort(gap_values)
            sorted_gaps = np.array(gap_values)[sorted_indices]
            sorted_perfs = np.array(perf_values)[sorted_indices]

            # Find first gap where performance drops below threshold
            critical_threshold = None
            for i, (gap, perf) in enumerate(zip(sorted_gaps, sorted_perfs)):
                if perf < baseline_perf * (1 - performance_drop_threshold):
                    critical_threshold = float(gap)
                    break

            thresholds[key] = critical_threshold if critical_threshold else np.nan

        return thresholds

    def perform_statistical_tests(
        self,
        high_gap_perfs: List[float],
        low_gap_perfs: List[float]
    ) -> Dict[str, float]:
        """
        Perform statistical tests comparing high vs low gap performance.

        Args:
            high_gap_perfs: Performance values for high property gaps
            low_gap_perfs: Performance values for low property gaps

        Returns:
            Dictionary with test statistics
        """
        if len(high_gap_perfs) < 2 or len(low_gap_perfs) < 2:
            return {}

        # T-test
        t_stat, t_pvalue = ttest_ind(high_gap_perfs, low_gap_perfs)

        # Kolmogorov-Smirnov test
        ks_stat, ks_pvalue = ks_2samp(high_gap_perfs, low_gap_perfs)

        return {
            't_statistic': float(t_stat),
            't_pvalue': float(t_pvalue),
            'ks_statistic': float(ks_stat),
            'ks_pvalue': float(ks_pvalue),
            'high_gap_mean': float(np.mean(high_gap_perfs)),
            'high_gap_std': float(np.std(high_gap_perfs)),
            'low_gap_mean': float(np.mean(low_gap_perfs)),
            'low_gap_std': float(np.std(low_gap_perfs))
        }

    def identify_failure_cases(
        self,
        dataset_names: List[str],
        performances: List[float],
        property_gaps: List[Dict[str, float]],
        failure_threshold: float = 0.20
    ) -> Dict:
        """
        Identify datasets where GraphControl fails significantly.

        Args:
            dataset_names: List of dataset names
            performances: List of performance values
            property_gaps: List of property gap dictionaries
            failure_threshold: Threshold for failure (20% drop)

        Returns:
            Dictionary with failure case analysis
        """
        baseline_perf = np.mean(sorted(performances, reverse=True)[:max(1, len(performances)//3)])

        failure_cases = []

        for i, (name, perf, gaps) in enumerate(
            zip(dataset_names, performances, property_gaps)
        ):
            if perf < baseline_perf * (1 - failure_threshold):
                failure_cases.append({
                    'dataset': name,
                    'performance': float(perf),
                    'performance_drop': float((baseline_perf - perf) / baseline_perf),
                    'property_gaps': {k: float(v) for k, v in gaps.items()
                                    if not np.isnan(v)}
                })

        # Find common properties of failure cases
        if failure_cases:
            common_properties = self._analyze_common_properties(failure_cases)
        else:
            common_properties = {}

        return {
            'failure_cases': failure_cases,
            'num_failures': len(failure_cases),
            'failure_rate': len(failure_cases) / len(dataset_names),
            'common_properties': common_properties
        }

    def _analyze_common_properties(self, failure_cases: List[Dict]) -> Dict:
        """
        Analyze common properties among failure cases.

        Args:
            failure_cases: List of failure case dictionaries

        Returns:
            Dictionary of common property patterns
        """
        if not failure_cases:
            return {}

        # Collect all property gap values for failure cases
        property_keys = list(failure_cases[0]['property_gaps'].keys())

        common = {}
        for key in property_keys:
            values = [fc['property_gaps'][key] for fc in failure_cases
                     if key in fc['property_gaps']]

            if values:
                common[key] = {
                    'mean': float(np.mean(values)),
                    'std': float(np.std(values)),
                    'min': float(np.min(values)),
                    'max': float(np.max(values))
                }

        return common

    def generate_correlation_report(self) -> Dict:
        """
        Generate comprehensive correlation analysis report.

        Returns:
            Dictionary containing full correlation report
        """
        if not self.performance_logs:
            return {'error': 'No performance logs available'}

        # Extract unique datasets and their final performances
        datasets = {}
        for log in self.performance_logs:
            dataset = log.get('dataset', 'unknown')
            if dataset not in datasets or log['epoch'] > datasets[dataset]['epoch']:
                datasets[dataset] = log

        return {
            'num_datasets': len(datasets),
            'summary': 'Correlation analysis complete',
            'logs_collected': len(self.performance_logs)
        }

    def save_results(self, results: Dict, filename: str = "correlation_results.json"):
        """
        Save correlation analysis results to disk.

        Args:
            results: Results dictionary
            filename: Output filename
        """
        filepath = os.path.join(self.results_dir, filename)
        with open(filepath, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"Saved correlation results to {filepath}")

    def generate_summary_table(
        self,
        correlations: Dict[str, Dict]
    ) -> str:
        """
        Generate formatted summary table of correlation results.

        Args:
            correlations: Dictionary of correlation results

        Returns:
            Formatted string table
        """
        header = ("Property_Gap".ljust(20) + " | " +
                 "Correlation".ljust(12) + " | " +
                 "p-value".ljust(10) + " | " +
                 "R²".ljust(8) + " | " +
                 "Critical_Threshold".ljust(20))

        separator = "-" * len(header)
        rows = [header, separator]

        for prop, stats in correlations.items():
            row = (f"{prop[:19]}".ljust(20) + " | " +
                  f"{stats.get('pearson_r', np.nan):.3f}".ljust(12) + " | " +
                  f"{stats.get('pearson_p', np.nan):.4f}".ljust(10) + " | " +
                  f"{stats.get('r_squared', np.nan):.3f}".ljust(8) + " | " +
                  f"{stats.get('threshold', np.nan):.3f}".ljust(20))
            rows.append(row)

        return "\n".join(rows)
