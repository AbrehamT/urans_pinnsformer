"""
Script to create additional time step data files in various formats
for convenient use across different tools and frameworks.
"""

import json
import numpy as np
from pathlib import Path
from timesteps_config import TIMESTEPS, TIMESTEPS_STR, TIMESTEP_INFO

# Output directory
output_dir = Path(__file__).parent
output_dir.mkdir(exist_ok=True)

# ==============================================================================
# 1. Save as NumPy binary file (.npy) - Fastest loading
# ==============================================================================
print("Creating NumPy binary file...")
np.save(output_dir / 'timesteps.npy', TIMESTEPS)
print(f"✓ Saved: timesteps.npy ({len(TIMESTEPS)} time steps)")

# ==============================================================================
# 2. Save as JSON file - For cross-platform/language compatibility
# ==============================================================================
print("\nCreating JSON configuration file...")
json_data = {
    'metadata': {
        'total_count': int(TIMESTEP_INFO['total_count']),
        'start_time': float(TIMESTEP_INFO['start_time']),
        'end_time': float(TIMESTEP_INFO['end_time']),
        'dt': float(TIMESTEP_INFO['dt']),
        'duration': float(TIMESTEP_INFO['duration']),
        'data_dir': TIMESTEP_INFO['data_dir'],
    },
    'timesteps': {
        'values': [float(x) for x in TIMESTEPS],
        'strings': TIMESTEPS_STR,
        'count': len(TIMESTEPS)
    },
    'recommended_splits': {
        'train': {
            'start_idx': 0,
            'end_idx': 93,  # 70% of 133
            'timesteps': [float(x) for x in TIMESTEPS[:93]]
        },
        'validation': {
            'start_idx': 93,
            'end_idx': 113,  # 15% of 133
            'timesteps': [float(x) for x in TIMESTEPS[93:113]]
        },
        'test': {
            'start_idx': 113,
            'end_idx': 133,  # 15% of 133
            'timesteps': [float(x) for x in TIMESTEPS[113:]]
        }
    }
}

with open(output_dir / 'timesteps_config.json', 'w') as f:
    json.dump(json_data, f, indent=2)
print(f"✓ Saved: timesteps_config.json")

# ==============================================================================
# 3. Save as plain text file - For easy viewing/debugging
# ==============================================================================
print("\nCreating plain text file...")
with open(output_dir / 'timesteps.txt', 'w') as f:
    f.write("# OpenFOAM URANS Time Steps (t=566.5 to t=599.5)\n")
    f.write(f"# Total: {len(TIMESTEPS)} time steps\n")
    f.write(f"# Interval: {TIMESTEP_INFO['dt']} seconds\n")
    f.write("#" + "="*78 + "\n\n")
    
    for i, (ts_float, ts_str) in enumerate(zip(TIMESTEPS, TIMESTEPS_STR)):
        f.write(f"{i:3d}  {ts_float:7.2f}  {ts_str:>7s}\n")

print(f"✓ Saved: timesteps.txt")

# ==============================================================================
# 4. Save as CSV file - For use in spreadsheets/pandas
# ==============================================================================
print("\nCreating CSV file...")
import csv

with open(output_dir / 'timesteps.csv', 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['index', 'time_float', 'time_string', 'normalized_time'])
    
    normalized = (TIMESTEPS - TIMESTEPS.min()) / (TIMESTEPS.max() - TIMESTEPS.min())
    
    for i, (ts_float, ts_str, norm) in enumerate(zip(TIMESTEPS, TIMESTEPS_STR, normalized)):
        writer.writerow([i, ts_float, ts_str, f"{norm:.6f}"])

print(f"✓ Saved: timesteps.csv")

# ==============================================================================
# 5. Create README
# ==============================================================================
print("\nCreating README for time steps data...")
readme_content = """# Time Steps Data Files

This directory contains time step information from the OpenFOAM URANS simulation in multiple formats.

## Files

### 1. `timesteps_config.py` (Main Module)
Python module with utilities for working with time steps:
- Access time steps as numpy arrays or strings
- Split data into train/val/test sets
- Create temporal windows for sequence learning
- Query specific time steps

**Usage:**
```python
from timesteps_config import TIMESTEPS, get_timesteps, split_train_val_test

# Get all time steps
times = TIMESTEPS  # numpy array

# Get normalized time steps
normalized = get_timesteps(normalize=True)

# Split into train/val/test
train_idx, val_idx, test_idx = split_train_val_test()
```

### 2. `timesteps.npy`
Binary NumPy file for fast loading:
```python
import numpy as np
timesteps = np.load('timesteps.npy')
```

### 3. `timesteps_config.json`
JSON format for cross-platform use:
```python
import json
with open('timesteps_config.json', 'r') as f:
    config = json.load(f)
    timesteps = config['timesteps']['values']
```

### 4. `timesteps.txt`
Plain text format (human-readable):
```
# OpenFOAM URANS Time Steps (t=566.5 to t=599.5)
  0   566.50    566.5
  1   566.75  566.75
  2   567.00      567
  ...
```

### 5. `timesteps.csv`
CSV format for spreadsheets/pandas:
```python
import pandas as pd
df = pd.read_csv('timesteps.csv')
```

## Data Information

- **Total Time Steps:** 133
- **Time Range:** 566.5 - 599.5 seconds
- **Time Interval:** 0.25 seconds
- **Total Duration:** 33.0 seconds
- **Data Source:** `data_from_t=566.5_to_t=599.5/`

## Recommended Data Splits

Based on temporal ordering:
- **Training:** Time steps 0-92 (70%, t=566.5 to t=589.5)
- **Validation:** Time steps 93-112 (15%, t=589.75 to t=594.5)
- **Test:** Time steps 113-132 (15%, t=594.75 to t=599.5)

## Examples

### Example 1: Load time steps for training
```python
from timesteps_config import TIMESTEPS, split_train_val_test

# Split data
train_idx, val_idx, test_idx = split_train_val_test(
    train_ratio=0.7, val_ratio=0.15, test_ratio=0.15
)

# Get actual time values
train_times = TIMESTEPS[train_idx]
val_times = TIMESTEPS[val_idx]
test_times = TIMESTEPS[test_idx]

print(f"Training: {len(train_times)} time steps")
print(f"Validation: {len(val_times)} time steps")
print(f"Test: {len(test_times)} time steps")
```

### Example 2: Create temporal sequences
```python
from timesteps_config import get_temporal_windows

# Create windows of 10 consecutive time steps
windows = get_temporal_windows(window_size=10, stride=5)

print(f"Created {len(windows)} temporal windows")
print(f"First window: {windows[0]}")
```

### Example 3: Get file paths
```python
from timesteps_config import get_timestep_paths

# Get paths to time step directories
paths = get_timestep_paths(
    data_root='../data_from_t=566.5_to_t=599.5',
    start_idx=0,
    end_idx=10
)

# Load data from each time step
for path in paths:
    U_file = path / 'U'
    p_file = path / 'p'
    # Load your data here
```

### Example 4: Find specific time step
```python
from timesteps_config import get_timestep_index, TIMESTEPS

# Find index of a specific time
idx = get_timestep_index(570.5)
print(f"Time 570.5 is at index {idx}")
print(f"Verification: TIMESTEPS[{idx}] = {TIMESTEPS[idx]}")
```

## Notes

- Time steps are stored in chronological order
- For time series prediction, avoid shuffling when splitting data
- Use `shuffle=False` in `split_train_val_test()` to maintain temporal order
- The data represents steady-state turbulent flow, so later time steps may be more stable
"""

with open(output_dir / 'TIMESTEPS_README.md', 'w') as f:
    f.write(readme_content)

print(f"✓ Saved: TIMESTEPS_README.md")

# ==============================================================================
# Summary
# ==============================================================================
print("\n" + "="*80)
print("✓ All time step data files created successfully!")
print("="*80)
print("\nCreated files:")
print("  1. timesteps_config.py    - Main Python module with utilities")
print("  2. timesteps.npy          - NumPy binary (fast loading)")
print("  3. timesteps_config.json  - JSON format (cross-platform)")
print("  4. timesteps.txt          - Plain text (human-readable)")
print("  5. timesteps.csv          - CSV format (spreadsheets/pandas)")
print("  6. TIMESTEPS_README.md    - Documentation and examples")
print("\nRecommended: Import from timesteps_config.py for Python projects")
print("="*80)

