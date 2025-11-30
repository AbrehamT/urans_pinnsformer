"""
Demo: How to use timesteps_config for training PINNsFormer on OpenFOAM data

This script demonstrates various ways to use the timesteps configuration
for loading and organizing your training data.
"""

import numpy as np
from pathlib import Path
from timesteps_config import (
    TIMESTEPS, 
    TIMESTEPS_STR,
    TIMESTEP_INFO,
    get_timesteps, 
    get_timestep_paths,
    split_train_val_test,
    get_temporal_windows,
    get_timestep_index,
    print_summary
)

# ==============================================================================
# 1. BASIC USAGE: Access time steps
# ==============================================================================

print("="*80)
print("1. BASIC USAGE: Access Time Steps")
print("="*80)

# All time steps as numpy array
print(f"Total time steps: {len(TIMESTEPS)}")
print(f"First 5: {TIMESTEPS[:5]}")
print(f"Last 5: {TIMESTEPS[-5:]}")
print(f"Data type: {TIMESTEPS.dtype}")
print()

# Time steps as strings (matching directory names)
print(f"First 5 strings: {TIMESTEPS_STR[:5]}")
print()

# ==============================================================================
# 2. TRAIN/VAL/TEST SPLIT (Temporal Order Preserved)
# ==============================================================================

print("="*80)
print("2. TRAIN/VAL/TEST SPLIT (Recommended for Time Series)")
print("="*80)

# Split without shuffling (maintains temporal order)
train_idx, val_idx, test_idx = split_train_val_test(
    train_ratio=0.7,
    val_ratio=0.15,
    test_ratio=0.15,
    shuffle=False  # Keep temporal order for time series!
)

print(f"Training set:   {len(train_idx)} samples")
print(f"  - Time range: {TIMESTEPS[train_idx[0]]:.2f} - {TIMESTEPS[train_idx[-1]]:.2f}")
print(f"  - Indices: {train_idx[0]} to {train_idx[-1]}")
print()

print(f"Validation set: {len(val_idx)} samples")
print(f"  - Time range: {TIMESTEPS[val_idx[0]]:.2f} - {TIMESTEPS[val_idx[-1]]:.2f}")
print(f"  - Indices: {val_idx[0]} to {val_idx[-1]}")
print()

print(f"Test set:       {len(test_idx)} samples")
print(f"  - Time range: {TIMESTEPS[test_idx[0]]:.2f} - {TIMESTEPS[test_idx[-1]]:.2f}")
print(f"  - Indices: {test_idx[0]} to {test_idx[-1]}")
print()

# ==============================================================================
# 3. NORMALIZED TIME STEPS (For Neural Network Input)
# ==============================================================================

print("="*80)
print("3. NORMALIZED TIME STEPS (For Neural Network Input)")
print("="*80)

# Get normalized time steps [0, 1]
normalized_times = get_timesteps(normalize=True)
print(f"Normalized range: [{normalized_times.min():.4f}, {normalized_times.max():.4f}]")
print(f"First 5 normalized: {normalized_times[:5]}")
print()

# Normalize specific subset
train_times_normalized = get_timesteps(normalize=True, start_idx=train_idx[0], end_idx=train_idx[-1]+1)
print(f"Training subset normalized: [{train_times_normalized.min():.4f}, {train_times_normalized.max():.4f}]")
print()

# ==============================================================================
# 4. TEMPORAL WINDOWS (For Sequence-to-Sequence Models)
# ==============================================================================

print("="*80)
print("4. TEMPORAL WINDOWS (For Sequence-to-Sequence Models)")
print("="*80)

# Create overlapping temporal windows
windows = get_temporal_windows(window_size=10, stride=5, return_indices=False)
print(f"Created {len(windows)} windows (window_size=10, stride=5)")
print(f"First window: {windows[0]}")
print(f"Second window: {windows[1]}")
print()

# Get window indices instead of values
window_indices = get_temporal_windows(window_size=10, stride=5, return_indices=True)
print(f"First window indices: {window_indices[0]}")
print()

# ==============================================================================
# 5. GET FILE PATHS (For Data Loading)
# ==============================================================================

print("="*80)
print("5. GET FILE PATHS (For Data Loading)")
print("="*80)

# Get paths to first 5 time step directories
data_root = Path(__file__).parent.parent / 'data_from_t=566.5_to_t=599.5'
paths = get_timestep_paths(data_root=str(data_root), start_idx=0, end_idx=5)

print(f"First 5 time step directories:")
for i, path in enumerate(paths):
    exists = "✓" if path.exists() else "✗"
    print(f"  {exists} {path.name}: {path}")
print()

# ==============================================================================
# 6. QUERY SPECIFIC TIME STEP
# ==============================================================================

print("="*80)
print("6. QUERY SPECIFIC TIME STEP")
print("="*80)

# Find index of specific time value
query_time = 570.5
idx = get_timestep_index(query_time)
print(f"Time {query_time} is at index {idx}")
print(f"Verification: TIMESTEPS[{idx}] = {TIMESTEPS[idx]}")
print(f"Directory name: {TIMESTEPS_STR[idx]}")
print()

# ==============================================================================
# 7. PRACTICAL EXAMPLE: DataLoader Setup
# ==============================================================================

print("="*80)
print("7. PRACTICAL EXAMPLE: DataLoader Setup for Training")
print("="*80)

class OpenFOAMDatasetExample:
    """Example dataset class using timesteps configuration"""
    
    def __init__(self, indices, data_root, normalize_time=True):
        self.indices = indices
        self.data_root = Path(data_root)
        self.normalize_time = normalize_time
        
        # Get time values for this split
        self.times = TIMESTEPS[indices]
        if normalize_time:
            self.times = (self.times - TIMESTEPS.min()) / (TIMESTEPS.max() - TIMESTEPS.min())
        
    def __len__(self):
        return len(self.indices)
    
    def __getitem__(self, idx):
        # Get the global time step index
        global_idx = self.indices[idx]
        time_value = self.times[idx]
        time_str = TIMESTEPS_STR[global_idx]
        
        # Path to data directory for this time step
        data_path = self.data_root / time_str
        
        # Here you would load your actual data
        # U, p, nut, etc. from the data_path
        
        return {
            'time': time_value,
            'time_str': time_str,
            'data_path': data_path,
            'global_idx': global_idx
        }

# Create example datasets
data_root = Path(__file__).parent.parent / 'data_from_t=566.5_to_t=599.5'

train_dataset = OpenFOAMDatasetExample(train_idx, data_root, normalize_time=True)
val_dataset = OpenFOAMDatasetExample(val_idx, data_root, normalize_time=True)
test_dataset = OpenFOAMDatasetExample(test_idx, data_root, normalize_time=True)

print(f"Created datasets:")
print(f"  Training:   {len(train_dataset)} samples")
print(f"  Validation: {len(val_dataset)} samples")
print(f"  Test:       {len(test_dataset)} samples")
print()

# Example: Access a sample
sample = train_dataset[0]
print(f"First training sample:")
print(f"  Normalized time: {sample['time']:.6f}")
print(f"  Time string: {sample['time_str']}")
print(f"  Global index: {sample['global_idx']}")
print(f"  Data path: {sample['data_path'].name}")
print()

# ==============================================================================
# 8. SAVE/LOAD SPLIT INDICES
# ==============================================================================

print("="*80)
print("8. SAVE/LOAD SPLIT INDICES (For Reproducibility)")
print("="*80)

# Save split indices for reproducibility
split_file = Path(__file__).parent / 'data_split_indices.npz'
np.savez(
    split_file,
    train_indices=train_idx,
    val_indices=val_idx,
    test_indices=test_idx,
    train_times=TIMESTEPS[train_idx],
    val_times=TIMESTEPS[val_idx],
    test_times=TIMESTEPS[test_idx]
)
print(f"✓ Saved split indices to: {split_file.name}")

# Load split indices
loaded = np.load(split_file)
print(f"✓ Loaded splits: train={len(loaded['train_indices'])}, "
      f"val={len(loaded['val_indices'])}, test={len(loaded['test_indices'])}")
print()

# ==============================================================================
# SUMMARY
# ==============================================================================

print("="*80)
print("SUMMARY")
print("="*80)
print_summary()

print("\n" + "="*80)
print("Next Steps for Training:")
print("="*80)
print("1. Use train_idx, val_idx, test_idx to split your data")
print("2. Create Dataset class that loads data from time step directories")
print("3. Use normalized times as input features to your model")
print("4. For sequence models, use get_temporal_windows() for sequential data")
print("5. Save split indices for reproducibility across experiments")
print("="*80)

