"""
Time Steps Configuration for OpenFOAM URANS Training Data

This module contains all available time steps from the OpenFOAM simulation
data (t=566.5 to t=599.5) in various formats for convenient use in training.

Data source: data_from_t=566.5_to_t=599.5/
Total time steps: 133
Time step interval: 0.25 seconds
"""

import numpy as np
from pathlib import Path
from typing import List, Tuple, Dict

# ==============================================================================
# TIME STEP DATA
# ==============================================================================

# All available time steps as floats (for numerical operations)
TIMESTEPS = np.array([
    566.5, 566.75, 567.0, 567.25, 567.5, 567.75, 568.0, 568.25, 568.5, 568.75,
    569.0, 569.25, 569.5, 569.75, 570.0, 570.25, 570.5, 570.75, 571.0, 571.25,
    571.5, 571.75, 572.0, 572.25, 572.5, 572.75, 573.0, 573.25, 573.5, 573.75,
    574.0, 574.25, 574.5, 574.75, 575.0, 575.25, 575.5, 575.75, 576.0, 576.25,
    576.5, 576.75, 577.0, 577.25, 577.5, 577.75, 578.0, 578.25, 578.5, 578.75,
    579.0, 579.25, 579.5, 579.75, 580.0, 580.25, 580.5, 580.75, 581.0, 581.25,
    581.5, 581.75, 582.0, 582.25, 582.5, 582.75, 583.0, 583.25, 583.5, 583.75,
    584.0, 584.25, 584.5, 584.75, 585.0, 585.25, 585.5, 585.75, 586.0, 586.25,
    586.5, 586.75, 587.0, 587.25, 587.5, 587.75, 588.0, 588.25, 588.5, 588.75,
    589.0, 589.25, 589.5, 589.75, 590.0, 590.25, 590.5, 590.75, 591.0, 591.25,
    591.5, 591.75, 592.0, 592.25, 592.5, 592.75, 593.0, 593.25, 593.5, 593.75,
    594.0, 594.25, 594.5, 594.75, 595.0, 595.25, 595.5, 595.75, 596.0, 596.25,
    596.5, 596.75, 597.0, 597.25, 597.5, 597.75, 598.0, 598.25, 598.5, 598.75,
    599.0, 599.25, 599.5
], dtype=np.float32)

# Time steps as strings (matching directory names in OpenFOAM data)
TIMESTEPS_STR = [
    '566.5', '566.75', '567', '567.25', '567.5', '567.75', '568', '568.25',
    '568.5', '568.75', '569', '569.25', '569.5', '569.75', '570', '570.25',
    '570.5', '570.75', '571', '571.25', '571.5', '571.75', '572', '572.25',
    '572.5', '572.75', '573', '573.25', '573.5', '573.75', '574', '574.25',
    '574.5', '574.75', '575', '575.25', '575.5', '575.75', '576', '576.25',
    '576.5', '576.75', '577', '577.25', '577.5', '577.75', '578', '578.25',
    '578.5', '578.75', '579', '579.25', '579.5', '579.75', '580', '580.25',
    '580.5', '580.75', '581', '581.25', '581.5', '581.75', '582', '582.25',
    '582.5', '582.75', '583', '583.25', '583.5', '583.75', '584', '584.25',
    '584.5', '584.75', '585', '585.25', '585.5', '585.75', '586', '586.25',
    '586.5', '586.75', '587', '587.25', '587.5', '587.75', '588', '588.25',
    '588.5', '588.75', '589', '589.25', '589.5', '589.75', '590', '590.25',
    '590.5', '590.75', '591', '591.25', '591.5', '591.75', '592', '592.25',
    '592.5', '592.75', '593', '593.25', '593.5', '593.75', '594', '594.25',
    '594.5', '594.75', '595', '595.25', '595.5', '595.75', '596', '596.25',
    '596.5', '596.75', '597', '597.25', '597.5', '597.75', '598', '598.25',
    '598.5', '598.75', '599', '599.25', '599.5'
]

# ==============================================================================
# METADATA
# ==============================================================================

TIMESTEP_INFO = {
    'total_count': len(TIMESTEPS),
    'start_time': TIMESTEPS[0],
    'end_time': TIMESTEPS[-1],
    'dt': 0.25,  # Time interval between consecutive steps
    'duration': TIMESTEPS[-1] - TIMESTEPS[0],  # Total simulation duration
    'data_dir': 'data_from_t=566.5_to_t=599.5',
}

# ==============================================================================
# UTILITY FUNCTIONS
# ==============================================================================

def get_timesteps(normalize: bool = False, 
                  start_idx: int = None, 
                  end_idx: int = None) -> np.ndarray:
    """
    Get time step values with optional normalization and slicing.
    
    Args:
        normalize: If True, normalize time steps to [0, 1] range
        start_idx: Starting index (inclusive), None for beginning
        end_idx: Ending index (exclusive), None for end
        
    Returns:
        numpy array of time steps
        
    Examples:
        >>> get_timesteps()  # All time steps
        >>> get_timesteps(normalize=True)  # Normalized to [0, 1]
        >>> get_timesteps(start_idx=0, end_idx=10)  # First 10 time steps
    """
    ts = TIMESTEPS[start_idx:end_idx].copy()
    
    if normalize:
        ts = (ts - ts.min()) / (ts.max() - ts.min())
    
    return ts


def get_timestep_paths(data_root: str = None, 
                      start_idx: int = None,
                      end_idx: int = None) -> List[Path]:
    """
    Get full paths to time step directories.
    
    Args:
        data_root: Root directory containing time step folders
                   If None, uses default relative path
        start_idx: Starting index (inclusive)
        end_idx: Ending index (exclusive)
        
    Returns:
        List of Path objects for each time step directory
        
    Example:
        >>> paths = get_timestep_paths('../data_from_t=566.5_to_t=599.5')
        >>> for path in paths[:5]:
        ...     print(path)
    """
    if data_root is None:
        data_root = Path(__file__).parent.parent / TIMESTEP_INFO['data_dir']
    else:
        data_root = Path(data_root)
    
    timesteps_subset = TIMESTEPS_STR[start_idx:end_idx]
    return [data_root / ts for ts in timesteps_subset]


def split_train_val_test(train_ratio: float = 0.7,
                         val_ratio: float = 0.15,
                         test_ratio: float = 0.15,
                         shuffle: bool = False,
                         seed: int = 42) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Split time steps into train/validation/test sets.
    
    Args:
        train_ratio: Fraction of data for training
        val_ratio: Fraction of data for validation
        test_ratio: Fraction of data for testing
        shuffle: If True, randomly shuffle before splitting (use with caution for time series!)
        seed: Random seed for reproducibility
        
    Returns:
        Tuple of (train_indices, val_indices, test_indices)
        
    Example:
        >>> train_idx, val_idx, test_idx = split_train_val_test()
        >>> train_timesteps = TIMESTEPS[train_idx]
        >>> val_timesteps = TIMESTEPS[val_idx]
        >>> test_timesteps = TIMESTEPS[test_idx]
    """
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, \
        "Ratios must sum to 1.0"
    
    n_total = len(TIMESTEPS)
    indices = np.arange(n_total)
    
    if shuffle:
        rng = np.random.RandomState(seed)
        rng.shuffle(indices)
    
    n_train = int(n_total * train_ratio)
    n_val = int(n_total * val_ratio)
    
    train_indices = indices[:n_train]
    val_indices = indices[n_train:n_train + n_val]
    test_indices = indices[n_train + n_val:]
    
    return train_indices, val_indices, test_indices


def get_temporal_windows(window_size: int, 
                        stride: int = 1,
                        return_indices: bool = False) -> List:
    """
    Create sliding temporal windows for sequence-based training.
    
    Args:
        window_size: Number of consecutive time steps per window
        stride: Step size between windows
        return_indices: If True, return indices; if False, return time values
        
    Returns:
        List of windows (either indices or time values)
        
    Example:
        >>> windows = get_temporal_windows(window_size=5, stride=2)
        >>> print(f"First window: {windows[0]}")
        >>> print(f"Total windows: {len(windows)}")
    """
    n_total = len(TIMESTEPS)
    windows = []
    
    for start in range(0, n_total - window_size + 1, stride):
        end = start + window_size
        if return_indices:
            windows.append(np.arange(start, end))
        else:
            windows.append(TIMESTEPS[start:end])
    
    return windows


def get_timestep_index(time_value: float, tolerance: float = 1e-3) -> int:
    """
    Find the index of a specific time value.
    
    Args:
        time_value: The time value to find
        tolerance: Tolerance for floating point comparison
        
    Returns:
        Index of the time step
        
    Raises:
        ValueError: If time value not found
        
    Example:
        >>> idx = get_timestep_index(570.5)
        >>> print(f"Time 570.5 is at index {idx}")
    """
    diff = np.abs(TIMESTEPS - time_value)
    idx = np.argmin(diff)
    
    if diff[idx] > tolerance:
        raise ValueError(f"Time value {time_value} not found (closest: {TIMESTEPS[idx]})")
    
    return idx


def print_summary():
    """Print a summary of available time steps."""
    print("=" * 80)
    print("OpenFOAM URANS Time Steps Configuration")
    print("=" * 80)
    print(f"Total time steps:      {TIMESTEP_INFO['total_count']}")
    print(f"Time range:            {TIMESTEP_INFO['start_time']:.2f} - {TIMESTEP_INFO['end_time']:.2f} s")
    print(f"Time step interval:    {TIMESTEP_INFO['dt']:.2f} s")
    print(f"Total duration:        {TIMESTEP_INFO['duration']:.2f} s")
    print(f"Data directory:        {TIMESTEP_INFO['data_dir']}")
    print("=" * 80)
    print(f"First 5 time steps:    {TIMESTEPS[:5]}")
    print(f"Last 5 time steps:     {TIMESTEPS[-5:]}")
    print("=" * 80)


# ==============================================================================
# MAIN
# ==============================================================================

if __name__ == '__main__':
    # Print summary
    print_summary()
    
    # Example usage
    print("\n--- Example Usage ---\n")
    
    # Get train/val/test splits
    train_idx, val_idx, test_idx = split_train_val_test()
    print(f"Training set:   {len(train_idx)} time steps (indices {train_idx[0]}-{train_idx[-1]})")
    print(f"Validation set: {len(val_idx)} time steps (indices {val_idx[0]}-{val_idx[-1]})")
    print(f"Test set:       {len(test_idx)} time steps (indices {test_idx[0]}-{test_idx[-1]})")
    
    # Create temporal windows
    windows = get_temporal_windows(window_size=10, stride=5)
    print(f"\nTemporal windows (size=10, stride=5): {len(windows)} windows")
    print(f"First window: {windows[0]}")
    
    # Get normalized time steps
    normalized_times = get_timesteps(normalize=True)
    print(f"\nNormalized time range: [{normalized_times.min():.4f}, {normalized_times.max():.4f}]")

