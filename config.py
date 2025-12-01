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
config_args.add_argument('--log_every', type=int, default=1, 
                        help='Log training metrics every N batches')

#----------------------------------- Training Configs -----------------------------------#
config_args.add_argument('--num_epochs', type=int, default=100, 
                        help='Number of training epochs')
config_args.add_argument('--batch_size', type=int, default=4, 
                        help='Batch size for training')
config_args.add_argument('--lr', type=float, default=1e-3, 
                        help='Learning rate for optimizer')

#----------------------------------- K-Fold Cross Validation -----------------------------------#
config_args.add_argument('--use_kfold', action='store_true',
                        help='Enable K-fold cross validation')
config_args.add_argument('--n_folds', type=int, default=5, 
                        help='Number of folds for K-fold cross validation')
config_args.add_argument('--fold_to_run', type=int, default=None,
                        help='Specific fold to run (0 to n_folds-1), None=run all folds')
