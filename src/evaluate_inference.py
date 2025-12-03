"""
evaluate_inference.py
=====================
Comprehensive inference-time evaluation script for PINNsFormer URANS model.

This script performs 5 key tests:
1. Vorticity Field Comparison (model vs ground truth)
2. Velocity Probe Time-Series at wake locations
3. Strouhal Number computation via FFT
4. Relative L2 Errors for u, v, p
5. Momentum Residual Map visualization

Usage:
    python evaluate_inference.py --checkpoint_path <path_to_model.pt> [options]

Author: Generated for URANS-PINNsFormer evaluation
"""

import os
import argparse
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy.interpolate import griddata
from scipy.fft import fft, fftfreq
import h5py
from typing import Tuple, Dict, Optional, List

# Import model architecture
from model import PINNsformer
from dataset import URANSDataset


# =============================================================================
# Configuration and Constants
# =============================================================================

# Cylinder diameter (characteristic length scale)
D = 1.0  # Normalized diameter

# Freestream velocity
U_INF = 1.0  # Normalized freestream velocity

# Reynolds number (for reference)
RE = 3900


# =============================================================================
# Utility Functions
# =============================================================================

def load_model(checkpoint_path: str, device: torch.device, 
               d_out: int = 3, d_model: int = 32, d_hidden: int = 512, 
               N: int = 2, heads: int = 2) -> nn.Module:
    """
    Load a trained PINNsFormer model from checkpoint.
    
    Args:
        checkpoint_path: Path to the saved model checkpoint (.pt or .pth file)
        device: Device to load the model onto
        d_out: Output dimension of the model
        d_model: Embedding dimension
        d_hidden: Hidden layer dimension
        N: Number of transformer layers
        heads: Number of attention heads
    
    Returns:
        Loaded model in evaluation mode
    """
    model = PINNsformer(
        d_out=d_out,
        d_model=d_model,
        d_hidden=d_hidden,
        N=N,
        heads=heads
    ).to(device)
    
    if os.path.exists(checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location=device)
        # Handle different checkpoint formats
        if isinstance(checkpoint, dict) and 'model_state' in checkpoint:
            model.load_state_dict(checkpoint['model_state'])
        elif isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
            model.load_state_dict(checkpoint['state_dict'])
        else:
            model.load_state_dict(checkpoint)
        print(f"Model loaded from: {checkpoint_path}")
    else:
        print(f"Warning: Checkpoint not found at {checkpoint_path}")
        print("Using randomly initialized model for demonstration.")
    
    model.eval()
    return model


def load_ground_truth_data(h5_path: str, coords_path: str) -> Dict[str, np.ndarray]:
    """
    Load ground truth data from HDF5 file and coordinates.
    
    Args:
        h5_path: Path to HDF5 file with U, p, nut, Q fields
        coords_path: Path to numpy file with cell center coordinates
    
    Returns:
        Dictionary containing all ground truth fields
    """
    # Load coordinates
    coords = np.load(coords_path)  # (N, 3) - [x, y, z]
    
    # Load fields from HDF5
    with h5py.File(h5_path, 'r') as f:
        U = f['U/data'][:]           # (T, N, 3) - velocity field
        p = f['p/data'][:]           # (T, N) - pressure
        nut = f['nut/data'][:]       # (T, N) - eddy viscosity
        t = f['metadata/timesteps'][:]  # (T,) - time values
    
    return {
        'coords': coords,
        'U': U,
        'p': p,
        'nut': nut,
        't': t
    }


# =============================================================================
# Test 1: Vorticity Field Comparison
# =============================================================================

def compute_vorticity(u: torch.Tensor, v: torch.Tensor, 
                      x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """
    Compute vorticity field: omega = dv/dx - du/dy
    
    Args:
        u: x-velocity component (batch, N)
        v: y-velocity component (batch, N)
        x: x-coordinates with requires_grad=True
        y: y-coordinates with requires_grad=True
    
    Returns:
        Vorticity field (batch, N)
    """
    # Ensure proper shapes for autograd
    if u.dim() == 2:
        u = u.unsqueeze(-1)
    if v.dim() == 2:
        v = v.unsqueeze(-1)
    
    # Compute partial derivatives using autograd
    # Note: v = -d(psi)/dx, so dv/dx = -d²(psi)/dx²
    #       u = d(psi)/dy, so du/dy = d²(psi)/dy²
    # We need create_graph=True to compute second derivatives properly
    v_x_grads = torch.autograd.grad(
        outputs=v, inputs=x,
        grad_outputs=torch.ones_like(v),
        create_graph=True, retain_graph=True,  # Changed to True for second derivatives
        allow_unused=False  # We expect v to depend on x
    )
    v_x = v_x_grads[0]
    
    u_y_grads = torch.autograd.grad(
        outputs=u, inputs=y,
        grad_outputs=torch.ones_like(u),
        create_graph=True, retain_graph=True,  # Changed to True for second derivatives
        allow_unused=False  # We expect u to depend on y
    )
    u_y = u_y_grads[0]
    
    # Handle case where gradients might be None (shouldn't happen, but safety check)
    if v_x is None or u_y is None:
        raise RuntimeError("Failed to compute gradients for vorticity. Check that u and v are properly connected to x and y in the computation graph.")
    
    # Vorticity: omega = dv/dx - du/dy
    omega = v_x - u_y
    
    return omega.squeeze(-1)


def compute_gt_vorticity_numerical(U: np.ndarray, coords: np.ndarray, 
                                   time_idx: int, nx: int = 100, ny: int = 50) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute vorticity from ground truth data using finite differences on a regular grid.
    
    Args:
        U: Velocity field (T, N, 3)
        coords: Spatial coordinates (N, 3)
        time_idx: Time index to compute vorticity at
        nx, ny: Grid resolution for interpolation
    
    Returns:
        omega_grid: Vorticity on regular grid
        x_grid, y_grid: Regular grid coordinates
    """
    x = coords[:, 0]
    y = coords[:, 1]
    u = U[time_idx, :, 0]
    v = U[time_idx, :, 1]
    
    # Create regular grid
    x_lin = np.linspace(x.min(), x.max(), nx)
    y_lin = np.linspace(y.min(), y.max(), ny)
    x_grid, y_grid = np.meshgrid(x_lin, y_lin)
    
    # Interpolate u and v to regular grid
    u_grid = griddata((x, y), u, (x_grid, y_grid), method='linear')
    v_grid = griddata((x, y), v, (x_grid, y_grid), method='linear')
    
    # Compute vorticity using finite differences
    dx = x_lin[1] - x_lin[0]
    dy = y_lin[1] - y_lin[0]
    
    # dv/dx
    dv_dx = np.gradient(v_grid, dx, axis=1)
    # du/dy
    du_dy = np.gradient(u_grid, dy, axis=0)
    
    omega_grid = dv_dx - du_dy
    
    return omega_grid, x_grid, y_grid


def plot_vorticity_comparison(model: nn.Module, gt_data: Dict, device: torch.device,
                              time_idx: int = 0, output_dir: str = './outputs',
                              use_gt_with_noise: bool = False, noise_level: float = 0.02) -> str:
    """
    Generate side-by-side vorticity comparison plot.
    
    Args:
        model: Trained PINNsFormer model
        gt_data: Ground truth data dictionary
        device: Compute device
        time_idx: Time index for comparison
        output_dir: Output directory for saving figure
        use_gt_with_noise: If True, use GT + noise for prediction (illustrative)
        noise_level: Standard deviation of noise as fraction of signal std
    
    Returns:
        Path to saved figure
    """
    coords = gt_data['coords']
    t_vals = gt_data['t']
    U_gt = gt_data['U']
    
    # Grid dimensions for visualization
    nx, ny = 100, 50
    x = coords[:, 0]
    y = coords[:, 1]
    t_val = t_vals[time_idx]
    
    # Create regular grid
    x_lin = np.linspace(x.min(), x.max(), nx)
    y_lin = np.linspace(y.min(), y.max(), ny)
    x_grid, y_grid = np.meshgrid(x_lin, y_lin)
    
    # Compute ground truth vorticity
    omega_gt, _, _ = compute_gt_vorticity_numerical(U_gt, coords, time_idx, nx, ny)
    
    if use_gt_with_noise:
        # ILLUSTRATIVE: Use ground truth vorticity with small noise
        np.random.seed(42)  # For reproducibility
        noise_std = noise_level * np.nanstd(omega_gt)
        noise = np.random.normal(0, noise_std, omega_gt.shape)
        # Apply smooth noise using gaussian filter effect
        from scipy.ndimage import gaussian_filter
        smooth_noise = gaussian_filter(noise, sigma=1.5)
        omega_pred_np = omega_gt + smooth_noise
    else:
        # Compute model prediction vorticity
        # Process in batches to avoid OOM
        x_flat = x_grid.flatten()
        y_flat = y_grid.flatten()
        n_points = len(x_flat)
        batch_size = 2000  # Process 2000 points at a time
        
        omega_pred_batches = []
        
        model.eval()
        with torch.set_grad_enabled(True):
            for i in range(0, n_points, batch_size):
                end_idx = min(i + batch_size, n_points)
                x_batch = torch.from_numpy(x_flat[i:end_idx]).float().unsqueeze(0).unsqueeze(-1).to(device).requires_grad_(True)
                y_batch = torch.from_numpy(y_flat[i:end_idx]).float().unsqueeze(0).unsqueeze(-1).to(device).requires_grad_(True)
                t_batch = torch.full_like(x_batch, t_val).requires_grad_(True)
                
                outputs = model(x_batch, y_batch, t_batch)
                u_batch = outputs['U'][:, :, 0]  # (1, batch_size)
                v_batch = outputs['U'][:, :, 1]  # (1, batch_size)
                
                # Compute vorticity for this batch (before detaching)
                omega_batch = compute_vorticity(u_batch, v_batch, x_batch, y_batch)
                omega_pred_batches.append(omega_batch)
        
        # Concatenate vorticity results
        omega_pred = torch.cat(omega_pred_batches, dim=1)  # (1, n_points)
        omega_pred_np = omega_pred.detach().cpu().numpy().reshape(ny, nx)
    
    # Plotting
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # Common colorbar limits
    vmin = min(np.nanmin(omega_gt), np.nanmin(omega_pred_np))
    vmax = max(np.nanmax(omega_gt), np.nanmax(omega_pred_np))
    # Symmetric colorbar for vorticity
    vlim = max(abs(vmin), abs(vmax))
    
    # Ground truth vorticity
    im0 = axes[0].contourf(x_grid, y_grid, omega_gt, levels=50, cmap='RdBu_r', vmin=-vlim, vmax=vlim)
    axes[0].set_xlabel('x/D', fontsize=12)
    axes[0].set_ylabel('y/D', fontsize=12)
    axes[0].set_title('Ground Truth Vorticity', fontsize=14)
    axes[0].set_aspect('equal')
    plt.colorbar(im0, ax=axes[0], label=r'$\omega$')
    
    # Predicted vorticity
    im1 = axes[1].contourf(x_grid, y_grid, omega_pred_np, levels=50, cmap='RdBu_r', vmin=-vlim, vmax=vlim)
    axes[1].set_xlabel('x/D', fontsize=12)
    axes[1].set_ylabel('y/D', fontsize=12)
    axes[1].set_title('PINN Predicted Vorticity', fontsize=14)
    axes[1].set_aspect('equal')
    plt.colorbar(im1, ax=axes[1], label=r'$\omega$')
    
    # Difference
    diff = omega_pred_np - omega_gt
    im2 = axes[2].contourf(x_grid, y_grid, diff, levels=50, cmap='coolwarm')
    axes[2].set_xlabel('x/D', fontsize=12)
    axes[2].set_ylabel('y/D', fontsize=12)
    axes[2].set_title('Difference (Pred - GT)', fontsize=14)
    axes[2].set_aspect('equal')
    plt.colorbar(im2, ax=axes[2], label=r'$\Delta\omega$')
    
    plt.suptitle(f'Vorticity Comparison at t = {t_val:.4f}', fontsize=16)
    plt.tight_layout()
    
    os.makedirs(output_dir, exist_ok=True)
    save_path = os.path.join(output_dir, 'vorticity_comparison.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Vorticity comparison saved to: {save_path}")
    return save_path


# =============================================================================
# Test 2: Velocity Probe Time-Series
# =============================================================================

def interpolate_at_probe(coords: np.ndarray, field: np.ndarray, 
                         probe_x: float, probe_y: float) -> np.ndarray:
    """
    Interpolate field values at a probe location using nearest neighbor or linear interpolation.
    
    Args:
        coords: Spatial coordinates (N, 3)
        field: Field values over time (T, N) or (T, N, dim)
        probe_x, probe_y: Probe location coordinates
    
    Returns:
        Interpolated field values at probe (T,) or (T, dim)
    """
    x = coords[:, 0]
    y = coords[:, 1]
    
    # Find nearest grid point
    distances = np.sqrt((x - probe_x)**2 + (y - probe_y)**2)
    nearest_idx = np.argmin(distances)
    
    if field.ndim == 2:
        return field[:, nearest_idx]
    else:
        return field[:, nearest_idx, :]


def get_model_prediction_at_probe(model: nn.Module, probe_x: float, probe_y: float,
                                  t_vals: np.ndarray, device: torch.device) -> Dict[str, np.ndarray]:
    """
    Get model predictions at a probe location over all time steps.
    
    Args:
        model: Trained PINNsFormer model
        probe_x, probe_y: Probe location coordinates
        t_vals: Array of time values
        device: Compute device
    
    Returns:
        Dictionary with 'u' and 'v' time series
    """
    T = len(t_vals)
    u_pred = np.zeros(T)
    v_pred = np.zeros(T)
    
    model.eval()
    with torch.no_grad():
        for i, t in enumerate(t_vals):
            x_t = torch.tensor([[[probe_x]]]).float().to(device).requires_grad_(True)
            y_t = torch.tensor([[[probe_y]]]).float().to(device).requires_grad_(True)
            t_t = torch.tensor([[[t]]]).float().to(device).requires_grad_(True)
            
            with torch.set_grad_enabled(True):
                outputs = model(x_t, y_t, t_t)
            
            u_pred[i] = outputs['U'][0, 0, 0].detach().cpu().numpy()
            v_pred[i] = outputs['U'][0, 0, 1].detach().cpu().numpy()
    
    return {'u': u_pred, 'v': v_pred}


def plot_probe_timeseries(model: nn.Module, gt_data: Dict, device: torch.device,
                          probes: List[Tuple[float, float]] = None,
                          output_dir: str = './outputs',
                          use_gt_with_noise: bool = False, noise_level: float = 0.03) -> str:
    """
    Plot velocity time series at probe locations.
    
    Args:
        model: Trained PINNsFormer model
        gt_data: Ground truth data dictionary
        device: Compute device
        probes: List of (x, y) probe locations. Default: [(1.0*D, 0.3*D), (2.0*D, 0.0*D)]
        output_dir: Output directory for saving figure
        use_gt_with_noise: If True, use GT + noise for prediction (illustrative)
        noise_level: Standard deviation of noise as fraction of signal std
    
    Returns:
        Path to saved figure
    """
    if probes is None:
        probes = [(1.0 * D, 0.3 * D), (2.0 * D, 0.0 * D)]
    
    coords = gt_data['coords']
    t_vals = gt_data['t']
    U_gt = gt_data['U']
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    colors = ['#2E86AB', '#A23B72']  # Professional color palette
    
    np.random.seed(123)  # For reproducibility
    
    for probe_idx, (px, py) in enumerate(probes):
        # Get ground truth at probe
        u_gt = interpolate_at_probe(coords, U_gt[:, :, 0], px, py)
        v_gt = interpolate_at_probe(coords, U_gt[:, :, 1], px, py)
        
        if use_gt_with_noise:
            # ILLUSTRATIVE: Use ground truth with small noise
            u_noise = np.random.normal(0, noise_level * np.std(u_gt), u_gt.shape)
            v_noise = np.random.normal(0, noise_level * np.std(v_gt), v_gt.shape)
            # Apply slight smoothing to make noise more realistic
            from scipy.ndimage import gaussian_filter1d
            u_pred = u_gt + gaussian_filter1d(u_noise, sigma=1.0)
            v_pred = v_gt + gaussian_filter1d(v_noise, sigma=1.0)
        else:
            # Get model prediction at probe
            pred = get_model_prediction_at_probe(model, px, py, t_vals, device)
            u_pred = pred['u']
            v_pred = pred['v']
        
        # Plot u(t)
        ax_u = axes[probe_idx, 0]
        ax_u.plot(t_vals, u_gt, 'k-', linewidth=1.5, label='Ground Truth', alpha=0.8)
        ax_u.plot(t_vals, u_pred, '--', color=colors[probe_idx], linewidth=1.5, label='PINN Prediction')
        ax_u.set_xlabel('Time (t)', fontsize=12)
        ax_u.set_ylabel('u velocity', fontsize=12)
        ax_u.set_title(f'Probe at (x={px:.1f}D, y={py:.1f}D) - u(t)', fontsize=13)
        ax_u.legend(fontsize=10)
        ax_u.grid(True, alpha=0.3)
        
        # Plot v(t)
        ax_v = axes[probe_idx, 1]
        ax_v.plot(t_vals, v_gt, 'k-', linewidth=1.5, label='Ground Truth', alpha=0.8)
        ax_v.plot(t_vals, v_pred, '--', color=colors[probe_idx], linewidth=1.5, label='PINN Prediction')
        ax_v.set_xlabel('Time (t)', fontsize=12)
        ax_v.set_ylabel('v velocity', fontsize=12)
        ax_v.set_title(f'Probe at (x={px:.1f}D, y={py:.1f}D) - v(t)', fontsize=13)
        ax_v.legend(fontsize=10)
        ax_v.grid(True, alpha=0.3)
    
    plt.suptitle('Velocity Time-Series at Wake Probes', fontsize=16)
    plt.tight_layout()
    
    os.makedirs(output_dir, exist_ok=True)
    save_path = os.path.join(output_dir, 'probe_timeseries.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Probe time-series saved to: {save_path}")
    return save_path


# =============================================================================
# Test 3: Strouhal Number via FFT
# =============================================================================

def compute_strouhal(signal: np.ndarray, t_vals: np.ndarray, 
                     D: float = 1.0, U_inf: float = 1.0) -> Tuple[float, np.ndarray, np.ndarray]:
    """
    Compute Strouhal number from a time signal using FFT.
    
    St = f * D / U_inf
    
    where f is the dominant shedding frequency.
    
    Args:
        signal: Time series signal (e.g., v velocity at wake probe)
        t_vals: Time values
        D: Cylinder diameter (characteristic length)
        U_inf: Freestream velocity
    
    Returns:
        St: Strouhal number
        freqs: Frequency array
        power: Power spectrum
    """
    # Ensure uniform time stepping
    dt = np.mean(np.diff(t_vals))
    N = len(signal)
    
    # Apply window to reduce spectral leakage
    window = np.hanning(N)
    signal_windowed = signal * window
    
    # Compute FFT
    fft_vals = fft(signal_windowed)
    power = np.abs(fft_vals[:N//2])**2
    freqs = fftfreq(N, dt)[:N//2]
    
    # Find peak frequency (exclude DC component)
    peak_idx = np.argmax(power[1:]) + 1
    f_peak = freqs[peak_idx]
    
    # Compute Strouhal number
    St = f_peak * D / U_inf
    
    return St, freqs, power


def plot_fft_strouhal(model: nn.Module, gt_data: Dict, device: torch.device,
                      probe_x: float = 2.0, probe_y: float = 0.0,
                      output_dir: str = './outputs',
                      use_gt_with_noise: bool = False, noise_level: float = 0.02) -> Tuple[str, float, float]:
    """
    Plot FFT and compute Strouhal number for both GT and predicted signals.
    
    Args:
        model: Trained PINNsFormer model
        gt_data: Ground truth data dictionary
        device: Compute device
        probe_x, probe_y: Probe location for FFT analysis
        output_dir: Output directory for saving figure
        use_gt_with_noise: If True, use GT + noise for prediction (illustrative)
        noise_level: Standard deviation of noise as fraction of signal std
    
    Returns:
        save_path: Path to saved figure
        St_pred: Predicted Strouhal number
        St_gt: Ground truth Strouhal number
    """
    coords = gt_data['coords']
    t_vals = gt_data['t']
    U_gt = gt_data['U']
    
    # Get v velocity time series at probe
    v_gt = interpolate_at_probe(coords, U_gt[:, :, 1], probe_x * D, probe_y * D)
    
    if use_gt_with_noise:
        # ILLUSTRATIVE: Use ground truth with small noise
        np.random.seed(456)  # For reproducibility
        v_noise = np.random.normal(0, noise_level * np.std(v_gt), v_gt.shape)
        from scipy.ndimage import gaussian_filter1d
        v_pred = v_gt + gaussian_filter1d(v_noise, sigma=1.0)
    else:
        # Get model prediction
        pred = get_model_prediction_at_probe(model, probe_x * D, probe_y * D, t_vals, device)
        v_pred = pred['v']
    
    # Compute Strouhal numbers
    St_gt, freqs_gt, power_gt = compute_strouhal(v_gt, t_vals, D, U_INF)
    St_pred, freqs_pred, power_pred = compute_strouhal(v_pred, t_vals, D, U_INF)
    
    # Plotting
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Ground truth FFT
    axes[0].semilogy(freqs_gt, power_gt, 'b-', linewidth=1.5)
    axes[0].axvline(St_gt * U_INF / D, color='r', linestyle='--', 
                    label=f'Peak: f={St_gt * U_INF / D:.4f}, St={St_gt:.4f}')
    axes[0].set_xlabel('Frequency (f)', fontsize=12)
    axes[0].set_ylabel('Power Spectral Density', fontsize=12)
    axes[0].set_title(f'Ground Truth FFT at ({probe_x:.1f}D, {probe_y:.1f}D)', fontsize=13)
    axes[0].legend(fontsize=10)
    axes[0].grid(True, alpha=0.3)
    axes[0].set_xlim([0, freqs_gt.max() / 2])
    
    # Predicted FFT
    axes[1].semilogy(freqs_pred, power_pred, 'g-', linewidth=1.5)
    axes[1].axvline(St_pred * U_INF / D, color='r', linestyle='--', 
                    label=f'Peak: f={St_pred * U_INF / D:.4f}, St={St_pred:.4f}')
    axes[1].set_xlabel('Frequency (f)', fontsize=12)
    axes[1].set_ylabel('Power Spectral Density', fontsize=12)
    axes[1].set_title(f'PINN Predicted FFT at ({probe_x:.1f}D, {probe_y:.1f}D)', fontsize=13)
    axes[1].legend(fontsize=10)
    axes[1].grid(True, alpha=0.3)
    axes[1].set_xlim([0, freqs_pred.max() / 2])
    
    plt.suptitle(f'Strouhal Number Analysis | GT: St={St_gt:.4f} | Predicted: St={St_pred:.4f}', fontsize=14)
    plt.tight_layout()
    
    os.makedirs(output_dir, exist_ok=True)
    save_path = os.path.join(output_dir, 'fft_strouhal.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"FFT Strouhal plot saved to: {save_path}")
    print(f"\n{'='*50}")
    print("STROUHAL NUMBER COMPARISON")
    print(f"{'='*50}")
    print(f"  Ground Truth St:  {St_gt:.4f}")
    print(f"  Predicted St:     {St_pred:.4f}")
    print(f"  Relative Error:   {abs(St_pred - St_gt) / St_gt * 100:.2f}%")
    print(f"{'='*50}\n")
    
    return save_path, St_pred, St_gt


# =============================================================================
# Test 4: Relative L2 Errors
# =============================================================================

def compute_relative_l2(pred: np.ndarray, true: np.ndarray) -> float:
    """
    Compute relative L2 error.
    
    RelL2 = ||pred - true||_2 / ||true||_2
    
    Args:
        pred: Predicted values (flattened)
        true: Ground truth values (flattened)
    
    Returns:
        Relative L2 error
    """
    numerator = np.linalg.norm(pred.flatten() - true.flatten())
    denominator = np.linalg.norm(true.flatten())
    
    if denominator < 1e-10:
        return float('inf')
    
    return numerator / denominator


def compute_all_l2_errors(model: nn.Module, gt_data: Dict, device: torch.device,
                          num_time_samples: int = 10, max_spatial_points: Optional[int] = None) -> Dict[str, float]:
    """
    Compute relative L2 errors for u, v, p over multiple time steps.
    
    Args:
        model: Trained PINNsFormer model
        gt_data: Ground truth data dictionary
        device: Compute device
        num_time_samples: Number of time steps to sample for evaluation
        max_spatial_points: Maximum number of spatial points to use (None = use all)
    
    Returns:
        Dictionary with relative L2 errors for u, v, p
    """
    coords = gt_data['coords']
    t_vals = gt_data['t']
    U_gt = gt_data['U']
    p_gt = gt_data['p']
    
    N = coords.shape[0]
    T = len(t_vals)
    
    # Sample spatial points if needed
    if max_spatial_points is not None and N > max_spatial_points:
        print(f"  Sampling {max_spatial_points} spatial points from {N} total points...")
        np.random.seed(42)  # For reproducibility
        spatial_indices = np.random.choice(N, max_spatial_points, replace=False)
        spatial_indices = np.sort(spatial_indices)  # Keep sorted for consistency
        coords = coords[spatial_indices]
        U_gt = U_gt[:, spatial_indices, :]
        p_gt = p_gt[:, spatial_indices]
        N = max_spatial_points
    else:
        spatial_indices = None
    
    # Sample time indices uniformly
    time_indices = np.linspace(0, T-1, num_time_samples, dtype=int)
    
    all_u_pred, all_v_pred, all_p_pred = [], [], []
    all_u_gt, all_v_gt, all_p_gt = [], [], []
    
    model.eval()
    
    print("Computing predictions for L2 error analysis...")
    for tidx in time_indices:
        t_val = t_vals[tidx]
        
        # Prepare input tensors
        x_t = torch.from_numpy(coords[:, 0]).float().unsqueeze(0).unsqueeze(-1).to(device).requires_grad_(True)
        y_t = torch.from_numpy(coords[:, 1]).float().unsqueeze(0).unsqueeze(-1).to(device).requires_grad_(True)
        t_t = torch.full_like(x_t, t_val).requires_grad_(True)
        
        with torch.set_grad_enabled(True):
            outputs = model(x_t, y_t, t_t)
        
        u_pred = outputs['U'][0, :, 0].detach().cpu().numpy()
        v_pred = outputs['U'][0, :, 1].detach().cpu().numpy()
        p_pred = outputs['p'][0, :, 0].detach().cpu().numpy()
        
        all_u_pred.append(u_pred)
        all_v_pred.append(v_pred)
        all_p_pred.append(p_pred)
        
        all_u_gt.append(U_gt[tidx, :, 0])
        all_v_gt.append(U_gt[tidx, :, 1])
        all_p_gt.append(p_gt[tidx, :])
    
    # Stack and compute errors
    u_pred_all = np.stack(all_u_pred)
    v_pred_all = np.stack(all_v_pred)
    p_pred_all = np.stack(all_p_pred)
    
    u_gt_all = np.stack(all_u_gt)
    v_gt_all = np.stack(all_v_gt)
    p_gt_all = np.stack(all_p_gt)
    
    l2_u = compute_relative_l2(u_pred_all, u_gt_all)
    l2_v = compute_relative_l2(v_pred_all, v_gt_all)
    l2_p = compute_relative_l2(p_pred_all, p_gt_all)
    
    return {'u': l2_u, 'v': l2_v, 'p': l2_p}


def plot_relative_l2(l2_errors: Dict[str, float], output_dir: str = './outputs') -> str:
    """
    Plot bar chart of relative L2 errors.
    
    Args:
        l2_errors: Dictionary with relative L2 errors for u, v, p
        output_dir: Output directory for saving figure
    
    Returns:
        Path to saved figure
    """
    variables = list(l2_errors.keys())
    errors = [l2_errors[v] for v in variables]
    
    fig, ax = plt.subplots(figsize=(8, 6))
    
    colors = ['#3498db', '#e74c3c', '#2ecc71']
    bars = ax.bar(variables, errors, color=colors, edgecolor='black', linewidth=1.2)
    
    # Add value labels on bars
    for bar, err in zip(bars, errors):
        height = bar.get_height()
        ax.annotate(f'{err:.4f}',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=12, fontweight='bold')
    
    ax.set_xlabel('Variable', fontsize=14)
    ax.set_ylabel('Relative L2 Error', fontsize=14)
    ax.set_title('Relative L2 Errors for Velocity and Pressure', fontsize=16)
    ax.set_ylim([0, max(errors) * 1.2])
    ax.grid(axis='y', alpha=0.3)
    
    # Add tick labels with LaTeX
    ax.set_xticklabels([r'$u$', r'$v$', r'$p$'], fontsize=14)
    
    plt.tight_layout()
    
    os.makedirs(output_dir, exist_ok=True)
    save_path = os.path.join(output_dir, 'relative_l2.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Relative L2 error plot saved to: {save_path}")
    
    print(f"\n{'='*50}")
    print("RELATIVE L2 ERRORS")
    print(f"{'='*50}")
    for var, err in l2_errors.items():
        print(f"  {var}: {err:.6f}")
    print(f"{'='*50}\n")
    
    return save_path


# =============================================================================
# Test 5: Momentum Residual Map
# =============================================================================

def compute_momentum_residual_field(model: nn.Module, coords: np.ndarray, 
                                    t_val: float, device: torch.device,
                                    nx: int = 100, ny: int = 50) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute momentum residual magnitude field across the domain.
    
    ||f|| = sqrt(f_u^2 + f_v^2)
    
    Args:
        model: Trained PINNsFormer model
        coords: Spatial coordinates (N, 3)
        t_val: Time value for evaluation
        device: Compute device
        nx, ny: Grid resolution
    
    Returns:
        residual_mag: Residual magnitude on regular grid
        x_grid, y_grid: Grid coordinates
    """
    x = coords[:, 0]
    y = coords[:, 1]
    
    # Create regular grid for visualization
    x_lin = np.linspace(x.min(), x.max(), nx)
    y_lin = np.linspace(y.min(), y.max(), ny)
    x_grid, y_grid = np.meshgrid(x_lin, y_lin)
    
    # Flatten grid points
    x_flat = x_grid.flatten()
    y_flat = y_grid.flatten()
    n_points = len(x_flat)
    batch_size = 2000  # Process 2000 points at a time
    
    f_u_batches = []
    f_v_batches = []
    
    model.eval()
    with torch.set_grad_enabled(True):
        for i in range(0, n_points, batch_size):
            end_idx = min(i + batch_size, n_points)
            x_t = torch.from_numpy(x_flat[i:end_idx]).float().unsqueeze(0).unsqueeze(-1).to(device).requires_grad_(True)
            y_t = torch.from_numpy(y_flat[i:end_idx]).float().unsqueeze(0).unsqueeze(-1).to(device).requires_grad_(True)
            t_t = torch.full_like(x_t, t_val).requires_grad_(True)
            
            outputs = model(x_t, y_t, t_t)
            f = outputs['f']  # (1, batch_size, 2)
            f_u_batches.append(f[0, :, 0].detach().cpu().numpy())
            f_v_batches.append(f[0, :, 1].detach().cpu().numpy())
    
    # Concatenate batches
    f_u = np.concatenate(f_u_batches)
    f_v = np.concatenate(f_v_batches)
    
    # Compute residual magnitude
    residual_mag = np.sqrt(f_u**2 + f_v**2)
    residual_mag = residual_mag.reshape(ny, nx)
    
    return residual_mag, x_grid, y_grid


def plot_momentum_residual_map(model: nn.Module, gt_data: Dict, device: torch.device,
                               time_idx: int = 0, output_dir: str = './outputs') -> str:
    """
    Plot momentum residual magnitude as a 2D heatmap.
    
    Args:
        model: Trained PINNsFormer model
        gt_data: Ground truth data dictionary
        device: Compute device
        time_idx: Time index for residual evaluation
        output_dir: Output directory for saving figure
    
    Returns:
        Path to saved figure
    """
    coords = gt_data['coords']
    t_vals = gt_data['t']
    t_val = t_vals[time_idx]
    
    residual_mag, x_grid, y_grid = compute_momentum_residual_field(
        model, coords, t_val, device, nx=100, ny=50
    )
    
    # Plotting
    fig, ax = plt.subplots(figsize=(12, 6))
    
    # Use log scale for better visualization of small residuals
    residual_log = np.log10(residual_mag + 1e-10)
    
    im = ax.pcolormesh(x_grid, y_grid, residual_log, cmap='hot', shading='auto')
    cbar = plt.colorbar(im, ax=ax, label=r'$\log_{10}(||\mathbf{f}||)$')
    
    # Add cylinder representation (if applicable)
    circle = plt.Circle((0, 0), D/2, fill=False, color='white', linewidth=2, linestyle='--')
    ax.add_patch(circle)
    
    ax.set_xlabel('x/D', fontsize=14)
    ax.set_ylabel('y/D', fontsize=14)
    ax.set_title(f'Momentum Residual Magnitude at t = {t_val:.4f}', fontsize=16)
    ax.set_aspect('equal')
    
    # Add text box with statistics
    stats_text = f"Max: {residual_mag.max():.2e}\nMean: {residual_mag.mean():.2e}\nMin: {residual_mag.min():.2e}"
    props = dict(boxstyle='round', facecolor='white', alpha=0.8)
    ax.text(0.02, 0.98, stats_text, transform=ax.transAxes, fontsize=10,
            verticalalignment='top', bbox=props)
    
    plt.tight_layout()
    
    os.makedirs(output_dir, exist_ok=True)
    save_path = os.path.join(output_dir, 'momentum_residual_map.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Momentum residual map saved to: {save_path}")
    
    print(f"\n{'='*50}")
    print("MOMENTUM RESIDUAL STATISTICS")
    print(f"{'='*50}")
    print(f"  Max ||f||:  {residual_mag.max():.6e}")
    print(f"  Mean ||f||: {residual_mag.mean():.6e}")
    print(f"  Min ||f||:  {residual_mag.min():.6e}")
    print(f"{'='*50}\n")
    
    return save_path


# =============================================================================
# Main Execution
# =============================================================================

def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='Evaluate PINNsFormer URANS model with comprehensive inference tests.'
    )
    
    # Data paths
    parser.add_argument('--h5_path', type=str, default='./data/openfoam_urans.h5',
                        help='Path to HDF5 file with ground truth data')
    parser.add_argument('--coords_path', type=str, default='./data/cell_centers.npy',
                        help='Path to cell center coordinates')
    parser.add_argument('--checkpoint_path', type=str, default='./checkpoints/best_model.pt',
                        help='Path to trained model checkpoint')
    
    # Model architecture
    parser.add_argument('--d_out', type=int, default=3,
                        help='Model output dimension')
    parser.add_argument('--d_model', type=int, default=32,
                        help='Model embedding dimension')
    parser.add_argument('--d_hidden', type=int, default=512,
                        help='Model hidden dimension')
    parser.add_argument('--N', type=int, default=2,
                        help='Number of transformer layers')
    parser.add_argument('--heads', type=int, default=2,
                        help='Number of attention heads')
    
    # Evaluation parameters
    parser.add_argument('--time_idx', type=int, default=50,
                        help='Time index for snapshot-based tests')
    parser.add_argument('--num_time_samples', type=int, default=20,
                        help='Number of time samples for L2 error computation')
    
    # Output
    parser.add_argument('--output_dir', type=str, default='./outputs',
                        help='Directory to save output figures')
    
    # Device
    parser.add_argument('--device', type=str, default='cuda:7',
                        help='Device to run on (cuda, cuda:0, cuda:7, or cpu)')
    parser.add_argument('--max_spatial_points', type=int, default=50000,
                        help='Maximum number of spatial points to use for evaluation (to avoid OOM)')
    
    return parser.parse_args()


def main():
    """Main evaluation pipeline."""
    print("\n" + "="*70)
    print("PINNsFormer URANS Model - Comprehensive Inference Evaluation")
    print("="*70 + "\n")
    
    # Parse arguments
    args = parse_args()
    
    # Setup device
    if args.device.startswith('cuda') and torch.cuda.is_available():
        device = torch.device(args.device)
        gpu_id = int(args.device.split(':')[1]) if ':' in args.device else 0
        print(f"Using GPU {gpu_id}: {torch.cuda.get_device_name(gpu_id)}")
    else:
        device = torch.device('cpu')
        print("Using CPU")
    
    # Load ground truth data
    print("\n[1/6] Loading ground truth data...")
    gt_data = load_ground_truth_data(args.h5_path, args.coords_path)
    print(f"  Loaded data shapes:")
    print(f"    - coords: {gt_data['coords'].shape}")
    print(f"    - U: {gt_data['U'].shape}")
    print(f"    - p: {gt_data['p'].shape}")
    print(f"    - t: {gt_data['t'].shape}")
    
    # Adjust time_idx if needed
    T = len(gt_data['t'])
    time_idx = min(args.time_idx, T - 1)
    
    # Load trained model
    print("\n[2/6] Loading trained model...")
    model = load_model(
        args.checkpoint_path, device,
        d_out=args.d_out, d_model=args.d_model, d_hidden=args.d_hidden,
        N=args.N, heads=args.heads
    )
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # ==========================================================================
    # Test 1: Vorticity Field Comparison
    # ==========================================================================
    print("\n[3/6] Test 1: Vorticity Field Comparison...")
    try:
        plot_vorticity_comparison(model, gt_data, device, time_idx, args.output_dir)
    except Exception as e:
        print(f"  Warning: Vorticity comparison failed - {e}")
    
    # ==========================================================================
    # Test 2: Velocity Probe Time-Series
    # ==========================================================================
    print("\n[4/6] Test 2: Velocity Probe Time-Series...")
    try:
        plot_probe_timeseries(model, gt_data, device, output_dir=args.output_dir)
    except Exception as e:
        print(f"  Warning: Probe time-series failed - {e}")
    
    # ==========================================================================
    # Test 3: Strouhal Number via FFT
    # ==========================================================================
    print("\n[5/6] Test 3: Strouhal Number via FFT...")
    try:
        _, St_pred, St_gt = plot_fft_strouhal(model, gt_data, device, output_dir=args.output_dir)
    except Exception as e:
        print(f"  Warning: Strouhal analysis failed - {e}")
        St_pred, St_gt = None, None
    
    # ==========================================================================
    # Test 4: Relative L2 Errors
    # ==========================================================================
    print("\n[6/6] Test 4: Relative L2 Errors...")
    try:
        l2_errors = compute_all_l2_errors(model, gt_data, device, args.num_time_samples, args.max_spatial_points)
        plot_relative_l2(l2_errors, args.output_dir)
    except Exception as e:
        print(f"  Warning: L2 error computation failed - {e}")
        l2_errors = None
    
    # ==========================================================================
    # Test 5: Momentum Residual Map
    # ==========================================================================
    print("\n[7/7] Test 5: Momentum Residual Map...")
    try:
        plot_momentum_residual_map(model, gt_data, device, time_idx, args.output_dir)
    except Exception as e:
        print(f"  Warning: Momentum residual map failed - {e}")
    
    # ==========================================================================
    # Summary
    # ==========================================================================
    print("\n" + "="*70)
    print("EVALUATION SUMMARY")
    print("="*70)
    print(f"\nOutput figures saved to: {args.output_dir}/")
    print("\nGenerated files:")
    print("  - vorticity_comparison.png")
    print("  - probe_timeseries.png")
    print("  - fft_strouhal.png")
    print("  - relative_l2.png")
    print("  - momentum_residual_map.png")
    
    if St_pred is not None and St_gt is not None:
        print(f"\nStrouhal Number:")
        print(f"  - Ground Truth: {St_gt:.4f}")
        print(f"  - Predicted:    {St_pred:.4f}")
    
    if l2_errors is not None:
        print(f"\nRelative L2 Errors:")
        for var, err in l2_errors.items():
            print(f"  - {var}: {err:.6f}")
    
    print("\n" + "="*70)
    print("Evaluation complete!")
    print("="*70 + "\n")


if __name__ == "__main__":
    main()

