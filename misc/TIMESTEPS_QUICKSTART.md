# Time Steps Quick Start Guide 🚀

Quick reference for using OpenFOAM URANS time steps in your training code.

## ⚡ Quick Import

```python
from timesteps_config import TIMESTEPS, split_train_val_test, get_timesteps
```

## 📊 Essential Operations

### 1. Get All Time Steps
```python
from timesteps_config import TIMESTEPS

# As numpy array (133 time steps from 566.5 to 599.5)
print(TIMESTEPS)  # [566.5, 566.75, 567.0, ...]
```

### 2. Split Train/Val/Test
```python
from timesteps_config import split_train_val_test, TIMESTEPS

# Get indices for train/val/test split (maintains temporal order)
train_idx, val_idx, test_idx = split_train_val_test(
    train_ratio=0.7,    # 70% training
    val_ratio=0.15,     # 15% validation  
    test_ratio=0.15,    # 15% test
    shuffle=False       # Keep time order!
)

# Get actual time values
train_times = TIMESTEPS[train_idx]  # 93 time steps
val_times = TIMESTEPS[val_idx]      # 19 time steps
test_times = TIMESTEPS[test_idx]    # 21 time steps
```

### 3. Normalize Time Steps (for neural networks)
```python
from timesteps_config import get_timesteps

# Normalize to [0, 1] range
normalized = get_timesteps(normalize=True)

# Or normalize a subset
train_normalized = get_timesteps(
    normalize=True, 
    start_idx=0, 
    end_idx=93
)
```

### 4. Get File Paths
```python
from timesteps_config import get_timestep_paths

# Get paths to time step directories
paths = get_timestep_paths(
    data_root='../data_from_t=566.5_to_t=599.5',
    start_idx=0,
    end_idx=10  # First 10 time steps
)

# Load data from each time step
for path in paths:
    U_file = path / 'U'      # Velocity field
    p_file = path / 'p'      # Pressure field
    # ... load your data
```

### 5. Create Temporal Windows (for sequence models)
```python
from timesteps_config import get_temporal_windows

# Create sliding windows of consecutive time steps
windows = get_temporal_windows(
    window_size=10,  # 10 time steps per window
    stride=5,        # Move 5 steps between windows
    return_indices=True  # Get indices instead of time values
)

# Use for sequence-to-sequence learning
for window_indices in windows:
    input_times = TIMESTEPS[window_indices[:-1]]  # First 9 as input
    target_time = TIMESTEPS[window_indices[-1]]   # Last 1 as target
```

### 6. Find Specific Time Step
```python
from timesteps_config import get_timestep_index, TIMESTEPS_STR

# Find index of a specific time value
idx = get_timestep_index(570.5)
print(f"Index: {idx}")              # Index: 16
print(f"Directory: {TIMESTEPS_STR[idx]}")  # Directory: 570.5
```

## 💾 Alternative Loading Methods

### NumPy (Fastest)
```python
import numpy as np
timesteps = np.load('timesteps.npy')
```

### JSON (Cross-platform)
```python
import json
with open('timesteps_config.json', 'r') as f:
    config = json.load(f)
    timesteps = config['timesteps']['values']
```

### CSV (Pandas/Excel)
```python
import pandas as pd
df = pd.read_csv('timesteps.csv')
times = df['time_float'].values
```

## 📝 Typical Training Setup

```python
from pathlib import Path
import numpy as np
from torch.utils.data import Dataset, DataLoader
from timesteps_config import TIMESTEPS, TIMESTEPS_STR, split_train_val_test

# 1. Split data
train_idx, val_idx, test_idx = split_train_val_test(
    train_ratio=0.7, val_ratio=0.15, test_ratio=0.15, shuffle=False
)

# 2. Create dataset class
class OpenFOAMDataset(Dataset):
    def __init__(self, indices, data_root, normalize_time=True):
        self.indices = indices
        self.data_root = Path(data_root)
        self.times = TIMESTEPS[indices]
        
        if normalize_time:
            self.times = (self.times - TIMESTEPS.min()) / (TIMESTEPS.max() - TIMESTEPS.min())
    
    def __len__(self):
        return len(self.indices)
    
    def __getitem__(self, idx):
        global_idx = self.indices[idx]
        time_value = self.times[idx]
        time_dir = self.data_root / TIMESTEPS_STR[global_idx]
        
        # Load your OpenFOAM data here
        # U = load_velocity_field(time_dir / 'U')
        # p = load_pressure_field(time_dir / 'p')
        
        return {
            'time': time_value,
            'U': ...,  # Your loaded data
            'p': ...,
        }

# 3. Create data loaders
data_root = '../data_from_t=566.5_to_t=599.5'
train_dataset = OpenFOAMDataset(train_idx, data_root)
val_dataset = OpenFOAMDataset(val_idx, data_root)
test_dataset = OpenFOAMDataset(test_idx, data_root)

train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=8, shuffle=False)

# 4. Train your model
for epoch in range(num_epochs):
    for batch in train_loader:
        times = batch['time']  # Shape: (batch_size,)
        # ... training code
```

## 📈 Data Statistics

- **Total Time Steps:** 133
- **Time Range:** 566.5 - 599.5 seconds
- **Interval:** 0.25 seconds (Δt)
- **Duration:** 33.0 seconds
- **Recommended Split:**
  - Training: 93 samples (70%) → t ∈ [566.5, 589.5]
  - Validation: 19 samples (15%) → t ∈ [589.75, 594.25]
  - Test: 21 samples (15%) → t ∈ [594.5, 599.5]

## 🔑 Key Points

1. **Always maintain temporal order** when splitting (set `shuffle=False`)
2. **Normalize time values** before feeding to neural networks
3. **Save split indices** for reproducibility across experiments
4. **Use temporal windows** for sequence-based models
5. **Check data paths exist** before training

## 📚 More Information

- Full documentation: `TIMESTEPS_README.md`
- Code examples: `demo_timesteps_usage.py`
- Module reference: `timesteps_config.py`

## 🐛 Troubleshooting

**Import Error:**
```python
# Make sure you're in the right directory
import sys
sys.path.append('/path/to/urans_pinnsformer')
from timesteps_config import TIMESTEPS
```

**File Not Found:**
```python
# Check if data directory exists
from pathlib import Path
data_root = Path('../data_from_t=566.5_to_t=599.5')
print(f"Exists: {data_root.exists()}")
```

**Memory Issues:**
```python
# Load data in smaller batches
# Use a smaller window_size in get_temporal_windows()
# Consider subsampling time steps for initial experiments
```

---

**Ready to train?** Just copy the "Typical Training Setup" code above and modify it for your needs! 🎉

