"""
Diagnostic Utilities Module

Helper functions for diagnostic experiments including:
- Dataset loading and preprocessing
- Statistical utilities
- Caching mechanisms
- Logging utilities
"""

import torch
import numpy as np
import json
import os
import pickle
from typing import Dict, List, Any, Optional, Tuple
from pathlib import Path
import hashlib


def set_random_seeds(seed: int = 42):
    """
    Set random seeds for reproducibility.

    Args:
        seed: Random seed value
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def compute_hash(obj: Any) -> str:
    """
    Compute hash of an object for caching.

    Args:
        obj: Object to hash

    Returns:
        MD5 hash string
    """
    return hashlib.md5(str(obj).encode()).hexdigest()


class ResultsCache:
    """Cache manager for computed results."""

    def __init__(self, cache_dir: str = "diagnostics/results/.cache"):
        """
        Initialize cache manager.

        Args:
            cache_dir: Directory for cache files
        """
        self.cache_dir = cache_dir
        os.makedirs(cache_dir, exist_ok=True)

    def get_cache_path(self, key: str) -> str:
        """Get cache file path for a key."""
        return os.path.join(self.cache_dir, f"{key}.pkl")

    def exists(self, key: str) -> bool:
        """Check if cache entry exists."""
        return os.path.exists(self.get_cache_path(key))

    def save(self, key: str, data: Any):
        """Save data to cache."""
        filepath = self.get_cache_path(key)
        with open(filepath, 'wb') as f:
            pickle.dump(data, f)

    def load(self, key: str) -> Optional[Any]:
        """Load data from cache."""
        if not self.exists(key):
            return None

        filepath = self.get_cache_path(key)
        try:
            with open(filepath, 'rb') as f:
                return pickle.load(f)
        except:
            return None

    def clear(self, key: Optional[str] = None):
        """Clear cache entry or all entries."""
        if key is None:
            # Clear all cache
            for file in os.listdir(self.cache_dir):
                os.remove(os.path.join(self.cache_dir, file))
        else:
            filepath = self.get_cache_path(key)
            if os.path.exists(filepath):
                os.remove(filepath)


class ExperimentLogger:
    """Logger for experiment results and metadata."""

    def __init__(self, log_dir: str = "diagnostics/results"):
        """
        Initialize experiment logger.

        Args:
            log_dir: Directory for log files
        """
        self.log_dir = log_dir
        os.makedirs(log_dir, exist_ok=True)
        self.logs = []

    def log(self, message: str, level: str = "INFO"):
        """
        Log a message.

        Args:
            message: Log message
            level: Log level (INFO, WARNING, ERROR)
        """
        import datetime
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        log_entry = f"[{timestamp}] [{level}] {message}"
        print(log_entry)
        self.logs.append(log_entry)

    def save_logs(self, filename: str = "experiment.log"):
        """Save logs to file."""
        filepath = os.path.join(self.log_dir, filename)
        with open(filepath, 'w') as f:
            f.write('\n'.join(self.logs))


def validate_graph_data(data) -> Tuple[bool, str]:
    """
    Validate graph data for required attributes.

    Args:
        data: PyG Data object

    Returns:
        Tuple of (is_valid, error_message)
    """
    if not hasattr(data, 'x') or data.x is None:
        return False, "Missing node features (x)"

    if not hasattr(data, 'edge_index') or data.edge_index is None:
        return False, "Missing edge index"

    if data.edge_index.size(0) != 2:
        return False, "Edge index should have shape [2, num_edges]"

    if data.num_nodes == 0:
        return False, "Graph has no nodes"

    # Check for disconnected components
    if data.num_edges == 0:
        return False, "Graph has no edges"

    # Validate edge indices
    if data.edge_index.max() >= data.num_nodes:
        return False, "Invalid edge indices (exceed number of nodes)"

    if data.edge_index.min() < 0:
        return False, "Invalid edge indices (negative values)"

    return True, ""


def validate_property_range(property_name: str, value: float) -> bool:
    """
    Validate that a property value is in expected range.

    Args:
        property_name: Name of the property
        value: Property value

    Returns:
        True if valid, False otherwise
    """
    if np.isnan(value) or np.isinf(value):
        return False

    # Define expected ranges
    ranges = {
        'homophily': (0.0, 1.0),
        'conductance': (0.0, 1.0),
        'clustering': (0.0, 1.0),
        'assortativity': (-1.0, 1.0),
        'spectral_gap': (0.0, float('inf')),
        'effective_diameter': (0.0, float('inf'))
    }

    if property_name not in ranges:
        return True  # Unknown property, assume valid

    min_val, max_val = ranges[property_name]
    return min_val <= value <= max_val


def compute_statistics(values: List[float]) -> Dict[str, float]:
    """
    Compute summary statistics for a list of values.

    Args:
        values: List of numerical values

    Returns:
        Dictionary of statistics
    """
    valid_values = [v for v in values if not np.isnan(v) and not np.isinf(v)]

    if not valid_values:
        return {
            'mean': np.nan,
            'std': np.nan,
            'min': np.nan,
            'max': np.nan,
            'median': np.nan,
            'q25': np.nan,
            'q75': np.nan,
            'count': 0
        }

    return {
        'mean': float(np.mean(valid_values)),
        'std': float(np.std(valid_values)),
        'min': float(np.min(valid_values)),
        'max': float(np.max(valid_values)),
        'median': float(np.median(valid_values)),
        'q25': float(np.percentile(valid_values, 25)),
        'q75': float(np.percentile(valid_values, 75)),
        'count': len(valid_values)
    }


def aggregate_properties(properties_list: List[Dict]) -> Dict[str, Dict]:
    """
    Aggregate properties across multiple graphs.

    Args:
        properties_list: List of property dictionaries

    Returns:
        Dictionary of aggregated statistics for each property
    """
    if not properties_list:
        return {}

    property_keys = [k for k in properties_list[0].keys()
                    if k not in ['graph_name', 'num_nodes', 'num_edges']]

    aggregated = {}

    for key in property_keys:
        values = [p[key] for p in properties_list if key in p]
        aggregated[key] = compute_statistics(values)

    return aggregated


def load_experiment_config(config_path: str) -> Dict:
    """
    Load experiment configuration from YAML file.

    Args:
        config_path: Path to config file

    Returns:
        Configuration dictionary
    """
    import yaml

    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    return config


def save_experiment_config(config: Dict, config_path: str):
    """
    Save experiment configuration to YAML file.

    Args:
        config: Configuration dictionary
        config_path: Path to save config
    """
    import yaml

    with open(config_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False, indent=2)


def create_experiment_directory(base_dir: str, experiment_name: str) -> str:
    """
    Create directory for experiment results with timestamp.

    Args:
        base_dir: Base directory for experiments
        experiment_name: Name of the experiment

    Returns:
        Path to created directory
    """
    import datetime
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_dir = os.path.join(base_dir, f"{experiment_name}_{timestamp}")
    os.makedirs(exp_dir, exist_ok=True)

    # Create subdirectories
    os.makedirs(os.path.join(exp_dir, "plots"), exist_ok=True)
    os.makedirs(os.path.join(exp_dir, "tables"), exist_ok=True)
    os.makedirs(os.path.join(exp_dir, "properties"), exist_ok=True)

    return exp_dir


def format_dict_for_display(d: Dict, indent: int = 0) -> str:
    """
    Format dictionary for pretty printing.

    Args:
        d: Dictionary to format
        indent: Indentation level

    Returns:
        Formatted string
    """
    lines = []
    indent_str = "  " * indent

    for key, value in d.items():
        if isinstance(value, dict):
            lines.append(f"{indent_str}{key}:")
            lines.append(format_dict_for_display(value, indent + 1))
        elif isinstance(value, (list, tuple)):
            lines.append(f"{indent_str}{key}: {len(value)} items")
        elif isinstance(value, float):
            lines.append(f"{indent_str}{key}: {value:.4f}")
        else:
            lines.append(f"{indent_str}{key}: {value}")

    return "\n".join(lines)


def check_numerical_stability(tensor: torch.Tensor, name: str = "tensor") -> bool:
    """
    Check tensor for numerical issues.

    Args:
        tensor: Tensor to check
        name: Name for logging

    Returns:
        True if stable, False otherwise
    """
    if torch.isnan(tensor).any():
        print(f"WARNING: {name} contains NaN values")
        return False

    if torch.isinf(tensor).any():
        print(f"WARNING: {name} contains Inf values")
        return False

    if tensor.abs().max() > 1e6:
        print(f"WARNING: {name} contains very large values (max={tensor.abs().max():.2e})")
        return False

    if tensor.abs().min() < 1e-6 and tensor.abs().min() > 0:
        print(f"WARNING: {name} contains very small values (min={tensor.abs().min():.2e})")

    return True


def merge_results(results_list: List[Dict]) -> Dict:
    """
    Merge multiple result dictionaries.

    Args:
        results_list: List of result dictionaries

    Returns:
        Merged dictionary
    """
    if not results_list:
        return {}

    merged = {}

    # Get all keys
    all_keys = set()
    for result in results_list:
        all_keys.update(result.keys())

    # Merge values
    for key in all_keys:
        values = [r[key] for r in results_list if key in r]

        if not values:
            continue

        # If all values are numeric, compute statistics
        if all(isinstance(v, (int, float)) for v in values):
            merged[key] = compute_statistics(values)
        # If all values are dicts, recursively merge
        elif all(isinstance(v, dict) for v in values):
            merged[key] = merge_results(values)
        # Otherwise, just keep the list
        else:
            merged[key] = values

    return merged


def print_experiment_summary(results: Dict, title: str = "Experiment Summary"):
    """
    Print formatted experiment summary.

    Args:
        results: Results dictionary
        title: Title for the summary
    """
    print("\n" + "=" * 80)
    print(f"{title:^80}")
    print("=" * 80)
    print(format_dict_for_display(results))
    print("=" * 80 + "\n")
