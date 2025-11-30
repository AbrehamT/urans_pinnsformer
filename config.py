"""
This module defines hyperparameters and command-line arguments for URANS PINNSformer training.

It uses Python's `argparse.ArgumentParser` to provide a structured interface for 
configuring runtime parameters such as training epochs, model architecture, dataset paths,
physics-informed loss weights, and other customizable options. These arguments are parsed 
from the command line and used throughout the training pipeline.

Example:
    To train a model with custom settings:
        python main.py --num_epochs 100 --batch_size 32 --device_name 0 --seq_len 10
"""

import argparse

config_args = argparse.ArgumentParser()

#----------------------------------- Dataset Configs -----------------------------------#
config_args.add_argument('--h5_path', type=str, default='./data/openfoam_urans.h5', 
                        help='Path to HDF5 file containing URANS fields (U, p, nut, Q)')
config_args.add_argument('--coords_path', type=str, default='./data/cell_centers.npy', 
                        help='Path to .npy file containing mesh cell center coordinates')
config_args.add_argument('--seq_len', type=int, default=10, 
                        help='Number of time steps in input sequence')
config_args.add_argument('--pred_len', type=int, default=1, 
                        help='Number of time steps to predict')
config_args.add_argument('--residual_points', type=int, default=0, 
                        help='Number of random collocation points for physics residual (0=disabled)')

#----------------------------------- Data Split Configs -----------------------------------#
config_args.add_argument('--train_split', type=float, default=0.7, 
                        help='Fraction of data for training')
config_args.add_argument('--val_split', type=float, default=0.15, 
                        help='Fraction of data for validation')
config_args.add_argument('--test_split', type=float, default=0.15, 
                        help='Fraction of data for testing')
config_args.add_argument('--seed', type=int, default=42, 
                        help='Random seed for reproducibility')

#----------------------------------- Model Architecture Configs -----------------------------------#
config_args.add_argument('--d_out', type=int, default=2, 
                        help='Output dimension (e.g., 2 for stream function psi and pressure p)')
config_args.add_argument('--d_model', type=int, default=32, 
                        help='Embedding dimension for transformer')
config_args.add_argument('--d_hidden', type=int, default=512, 
                        help='Hidden dimension for feedforward layers')
config_args.add_argument('--N', type=int, default=1, 
                        help='Number of encoder/decoder layers')
config_args.add_argument('--heads', type=int, default=2, 
                        help='Number of attention heads in multi-head attention')
config_args.add_argument('--d_ff', type=int, default=256, 
                        help='Feedforward network dimension')

#----------------------------------- Training Configs -----------------------------------#
config_args.add_argument('--num_epochs', type=int, default=100, 
                        help='Number of training epochs')
config_args.add_argument('--batch_size', type=int, default=16, 
                        help='Batch size for training')
config_args.add_argument('--lr', type=float, default=1e-3, 
                        help='Learning rate for optimizer')
config_args.add_argument('--optimizer', type=str, default='LBFGS', 
                        choices=['Adam', 'LBFGS', 'AdamW'], 
                        help='Optimizer type')
config_args.add_argument('--weight_decay', type=float, default=0.0, 
                        help='Weight decay (L2 regularization)')
config_args.add_argument('--patience', type=int, default=10, 
                        help='Number of epochs with no improvement for early stopping')
config_args.add_argument('--gradient_clip', type=float, default=1.0, 
                        help='Gradient clipping threshold (0=disabled)')

#----------------------------------- Loss Weights -----------------------------------#
config_args.add_argument('--supervised_weight', type=float, default=1.0, 
                        help='Weight for supervised loss (data fitting)')
config_args.add_argument('--physics_weight', type=float, default=1.0, 
                        help='Weight for physics-informed loss (PDE residual)')
config_args.add_argument('--boundary_weight', type=float, default=0.0, 
                        help='Weight for boundary condition loss')

#----------------------------------- Physics Configs -----------------------------------#
config_args.add_argument('--viscosity', type=float, default=0.01, 
                        help='Kinematic viscosity (nu) for Navier-Stokes equations')
config_args.add_argument('--use_turbulent_viscosity', action='store_true', 
                        help='Whether to use turbulent viscosity (nut) from data')

#----------------------------------- Device & Performance -----------------------------------#
config_args.add_argument('--device_name', type=str, default='7', 
                        help='GPU device ID (use "cpu" for CPU training)')
config_args.add_argument('--num_workers', type=int, default=4, 
                        help='Number of workers for data loading')
config_args.add_argument('--pin_memory', action='store_true', 
                        help='Pin memory for faster data transfer to GPU')
config_args.add_argument('--distributed', action='store_true',
                        help='Enable distributed training across all available GPUs')
config_args.add_argument('--max_spatial_points', type=int, default=None,
                        help='Maximum spatial points per batch (None = no limit, useful for memory management)')

#----------------------------------- Output & Logging -----------------------------------#
config_args.add_argument('--output_dir', type=str, default='./outputs', 
                        help='Root directory for saving outputs')
config_args.add_argument('--checkpoint_dir', type=str, default='./checkpoints', 
                        help='Directory for saving model checkpoints')
config_args.add_argument('--log_dir', type=str, default='./logs', 
                        help='Directory for saving training logs')
config_args.add_argument('--experiment_name', type=str, default='urans_pinnsformer', 
                        help='Name of the experiment (creates subdirectories)')
config_args.add_argument('--save_every', type=int, default=10, 
                        help='Save checkpoint every N epochs')
config_args.add_argument('--log_every', type=int, default=1, 
                        help='Log training metrics every N batches')

#----------------------------------- Resume & Testing -----------------------------------#
config_args.add_argument('--resume', type=str, default=None, 
                        help='Path to checkpoint to resume training from')
config_args.add_argument('--test_only', action='store_true', 
                        help='Only run testing (requires --resume)')
config_args.add_argument('--save_predictions', action='store_true', 
                        help='Save model predictions during testing')

#----------------------------------- Debugging -----------------------------------#
config_args.add_argument('--debug', action='store_true', 
                        help='Enable debug mode (smaller dataset, more verbose)')
config_args.add_argument('--profile', action='store_true', 
                        help='Enable profiling to measure performance')

