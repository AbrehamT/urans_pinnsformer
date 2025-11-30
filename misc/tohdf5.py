import h5py
import numpy as np
from pathlib import Path
from tqdm import tqdm
from timesteps_config import TIMESTEPS, TIMESTEPS_STR
import re

def read_openfoam_scalar_field(filepath):
    """Read OpenFOAM scalar field file and return numpy array"""
    with open(filepath, 'r') as f:
        lines = f.readlines()
    
    # Find dimensions and number of values
    dimensions = None
    start_idx = None
    n_values = None
    
    for i, line in enumerate(lines):
        if 'dimensions' in line:
            dimensions = line.strip()
        if line.strip().isdigit() and i > 20:  # Skip header lines
            n_values = int(line.strip())
            start_idx = i + 2  # Skip the opening parenthesis
            break
    
    if start_idx is None:
        raise ValueError(f"Could not find data in {filepath}")
    
    # print(f"Reading {n_values:,} values from {filepath.name}...")
    
    # Read scalar values
    values = []
    for i, line in enumerate(lines[start_idx:], start=1):
        line = line.strip()
        if line == ')' or line.startswith('//'):
            break
        try:
            values.append(float(line))
        except ValueError:
            continue
        
        # if i % 500000 == 0:
        #     print(f"  Progress: {i:,} / {n_values:,}")
    
    values = np.array(values)
    # print(f"✓ Read {len(values):,} values")
    return values, dimensions


def read_openfoam_vector_field(filepath):
    """Read OpenFOAM vector field file and return numpy array (N, 3)"""
    with open(filepath, 'r') as f:
        lines = f.readlines()
    
    # Find number of vectors
    start_idx = None
    n_vectors = None
    dimensions = None
    
    for i, line in enumerate(lines):
        if 'dimensions' in line:
            dimensions = line.strip()
        if line.strip().isdigit() and i > 20:
            n_vectors = int(line.strip())
            start_idx = i + 2
            break
    
    if start_idx is None:
        raise ValueError(f"Could not find data in {filepath}")
    
    # print(f"Reading {n_vectors:,} vectors from {filepath.name}...")
    
    # Read vectors
    vectors = []
    for i, line in enumerate(lines[start_idx:], start=1):
        line = line.strip()
        if line == ')' or line.startswith('//'):
            break
        # Parse (x y z) format
        # match = re.match(r'\(([-.\\de+]+)\s+([-.\\de+]+)\s+([-.\\de+]+)\)', line)
        match = re.match(r'\(([+-]?\d+\.?\d*(?:[eE][+-]?\d+)?)\s+([+-]?\d+\.?\d*(?:[eE][+-]?\d+)?)\s+([+-]?\d+\.?\d*(?:[eE][+-]?\d+)?)\)', line)
        if match:
            x, y, z = float(match.group(1)), float(match.group(2)), float(match.group(3))
            vectors.append([x, y, z])
        
        # if i % 500000 == 0:
        #     print(f"  Progress: {i:,} / {n_vectors:,}")
    
    vectors = np.array(vectors)
    # print(f"✓ Read {len(vectors):,} vectors")
    return vectors, dimensions


def create_hdf5_dataset(data_root, output_file='openfoam_urans.h5'):
    """
    Convert all OpenFOAM timesteps to a single HDF5 file
    """
    data_root = Path(data_root)
    
    # Define fields to process
    scalar_fields = ['p', 'nut', 'Q', 'phi']
    vector_fields = ['U']  # Add 'gradU' if needed
    
    with h5py.File(output_file, 'w') as hf:
        # Store metadata
        meta_group = hf.create_group('metadata')
        meta_group.create_dataset('timesteps', data=TIMESTEPS)
        meta_group.attrs['n_timesteps'] = len(TIMESTEPS)
        meta_group.attrs['n_cells'] = 1468783       # TODO: make sure this is correct
        meta_group.attrs['dt'] = 0.25
        
        # First pass: determine dimensions from first timestep
        first_ts = data_root / TIMESTEPS_STR[0]
        
        # Create datasets with compression
        # print("Creating HDF5 datasets...")
        
        # Scalar fields: (n_timesteps, n_cells)
        for field in scalar_fields:
            hf.create_dataset(
                f'{field}/data',
                shape=(len(TIMESTEPS), 4408986 if field == 'phi' else 1468783),
                dtype='float32',
                compression='gzip',
                compression_opts=4,  # Balance between speed and compression
                chunks=(1, 4408986 if field == 'phi' else 1468783)  # Chunk by timestep for efficient loading
            )
         
        # Vector fields: (n_timesteps, n_cells, 3)
        for field in vector_fields:
            hf.create_dataset(
                f'{field}/data',
                shape=(len(TIMESTEPS), 1468783, 3),
                dtype='float32',
                compression='gzip',
                compression_opts=4,
                chunks=(1, 1468783, 3)
            )
        
        # Load and store data for each timestep
        # print("\nLoading OpenFOAM data into HDF5...")
        for i, ts_str in enumerate(tqdm(TIMESTEPS_STR, desc="Processing timesteps")):
            ts_dir = data_root / ts_str
            
            # Load scalar fields
            for field in scalar_fields:
                field_file = ts_dir / field
                if field_file.exists():
                    data, _ = read_openfoam_scalar_field(field_file)
                    hf[f'{field}/data'][i, :] = data.astype('float32')
            
            # Load vector  fields
            for field in vector_fields:
                field_file = ts_dir / field
                if field_file.exists():
                    data, _ = read_openfoam_vector_field(field_file)
                    hf[f'{field}/data'][i, :, :] = data.astype('float32')
        
        print(f"\n✓ Successfully created {output_file}")
        print(f"  File size: {Path(output_file).stat().st_size / 1e9:.2f} GB")

create_hdf5_dataset('/homes/tadesse/misc/data_from_t=566.5_to_t=599.5', 'openfoam_urans.h5')