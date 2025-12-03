import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.distributed as dist
from torch import nn
from torch.optim import LBFGS, Adam
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torch.nn.parallel import DistributedDataParallel as DDP
from sklearn.model_selection import KFold, train_test_split
from torch.utils.data import Subset
from tqdm import tqdm

from dataset import URANSDataset
from model import PINNsformer
from train import train_one_epoch, validate_one_epoch, test
from config import config_args
from typing import Any

# exclude GPU 3
def setup_gpu_visibility():
    # Get total number of GPUs available on the system  
    import subprocess
    try:
        result = subprocess.run(['nvidia-smi', '-L'], capture_output=True, text=True)
        num_gpus = len(result.stdout.strip().split('\n'))
    except:
        if not torch.cuda.is_available():
            return
        num_gpus = torch.cuda.device_count()
    
    available_gpus = [str(i) for i in range(num_gpus) if i != 3]
    
    if available_gpus:
        os.environ['CUDA_VISIBLE_DEVICES'] = ','.join(available_gpus)
        print(f"GPU Configuration: Using GPUs {','.join(available_gpus)}")
    else:
        print("Warning: No GPUs available")

if 'CUDA_VISIBLE_DEVICES' not in os.environ:
    setup_gpu_visibility()

def init_weights(m):
    if isinstance(m, nn.Linear):
        torch.nn.init.xavier_uniform_(m.weight)
        m.bias.data.fill_(0.01)


def save_training_history(history: dict, output_dir: str, experiment_name: str, fold_num: int = None) -> str:
    """Save training history to CSV file
    
    Args:
        history: Dictionary containing loss history
        output_dir: Output directory path
        experiment_name: Name of the experiment
        fold_num: Fold number for K-fold (None if not using K-fold)
    
    Returns:
        Path to the saved CSV file
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Create DataFrame from history
    epochs = list(range(1, len(history['train_loss']) + 1))
    df = pd.DataFrame({
        'epoch': epochs,
        'train_total_loss': history['train_loss'],
        'train_supervised_loss': history['train_supervised_loss'],
        'train_physics_loss': history['train_physics_loss'],
        'val_total_loss': history['val_loss'],
        'val_supervised_loss': history['val_supervised_loss'],
        'val_physics_loss': history['val_physics_loss']
    })
    
    # Generate filename
    fold_suffix = f"_fold{fold_num+1}" if fold_num is not None else ""
    csv_path = os.path.join(output_dir, f"{experiment_name}{fold_suffix}_training_history.csv")
    
    df.to_csv(csv_path, index=False)
    print(f"Training history saved to: {csv_path}")
    
    return csv_path


def plot_training_curves(history: dict, output_dir: str, experiment_name: str, fold_num: int = None) -> str:
    """Plot and save training loss curves
    
    Args:
        history: Dictionary containing loss history
        output_dir: Output directory path
        experiment_name: Name of the experiment
        fold_num: Fold number for K-fold (None if not using K-fold)
    
    Returns:
        Path to the saved plot
    """
    os.makedirs(output_dir, exist_ok=True)
    
    epochs = list(range(1, len(history['train_loss']) + 1))
    fold_suffix = f" (Fold {fold_num+1})" if fold_num is not None else ""
    
    # Create figure with 3 subplots
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # Plot 1: Total Loss
    axes[0].plot(epochs, history['train_loss'], 'b-', label='Train', linewidth=2)
    axes[0].plot(epochs, history['val_loss'], 'r--', label='Validation', linewidth=2)
    axes[0].set_xlabel('Epoch', fontsize=12)
    axes[0].set_ylabel('Loss', fontsize=12)
    axes[0].set_title(f'Total Loss{fold_suffix}', fontsize=14)
    axes[0].legend(fontsize=10)
    axes[0].grid(True, alpha=0.3)
    axes[0].set_yscale('log')
    
    # Plot 2: Supervised Loss
    axes[1].plot(epochs, history['train_supervised_loss'], 'b-', label='Train', linewidth=2)
    axes[1].plot(epochs, history['val_supervised_loss'], 'r--', label='Validation', linewidth=2)
    axes[1].set_xlabel('Epoch', fontsize=12)
    axes[1].set_ylabel('Loss', fontsize=12)
    axes[1].set_title(f'Supervised Loss{fold_suffix}', fontsize=14)
    axes[1].legend(fontsize=10)
    axes[1].grid(True, alpha=0.3)
    axes[1].set_yscale('log')
    
    # Plot 3: Physics Loss
    axes[2].plot(epochs, history['train_physics_loss'], 'b-', label='Train', linewidth=2)
    axes[2].plot(epochs, history['val_physics_loss'], 'r--', label='Validation', linewidth=2)
    axes[2].set_xlabel('Epoch', fontsize=12)
    axes[2].set_ylabel('Loss', fontsize=12)
    axes[2].set_title(f'Physics Loss{fold_suffix}', fontsize=14)
    axes[2].legend(fontsize=10)
    axes[2].grid(True, alpha=0.3)
    axes[2].set_yscale('log')
    
    plt.tight_layout()
    
    # Save figure
    fold_file_suffix = f"_fold{fold_num+1}" if fold_num is not None else ""
    plot_path = os.path.join(output_dir, f"{experiment_name}{fold_file_suffix}_loss_curves.png")
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Loss curves saved to: {plot_path}")
    
    return plot_path


def setup_distributed(rank, world_size, backend='nccl'):
    """Initialize distributed training"""
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '12356'
    dist.init_process_group(backend=backend, rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)

def cleanup_distributed():
    """Cleanup distributed training"""
    dist.destroy_process_group()

def _run_training_impl(rank: int, world_size: int, args: Any, is_distributed: bool, 
                       train_indices=None, val_indices=None, fold_num: int = None) -> dict:
    """Internal implementation of training loop
    
    Args:
        rank: Process rank for distributed training
        world_size: Total number of processes
        args: Training arguments
        is_distributed: Whether distributed training is enabled
        train_indices: Indices for training set (for K-fold)
        val_indices: Indices for validation set (for K-fold)
        fold_num: Current fold number (for logging)
    
    Returns:
        Dictionary with training results
    """
    # Determine if distributed training
    
    if is_distributed:
        try:
            setup_distributed(rank, world_size)
            device = torch.device(f'cuda:{rank}')
            torch.cuda.set_device(rank)
            if rank == 0:
                print(f"Rank {rank}: Distributed setup complete")
        except Exception as e:
            print(f"Rank {rank}: Error in distributed setup: {e}")
            raise
    else:
        if args.device_name.lower() == 'cpu':
            device = torch.device('cpu')
        else:
            gpu_id = int(args.device_name)
            if torch.cuda.is_available() and gpu_id < torch.cuda.device_count():
                device = torch.device(f'cuda:{gpu_id}')
            else:
                print(f"Warning: GPU {gpu_id} not available, using CPU")
                device = torch.device('cpu')
    
    if rank is None or rank == 0:
        fold_str = f" (Fold {fold_num+1}/{args.n_folds})" if fold_num is not None else ""
        print(f"Model running on {device}..{fold_str}\n")
        if is_distributed:
            print(f"Distributed training with {world_size} GPUs\n")

    model = PINNsformer(
        d_out=args.d_out,
        d_hidden=args.d_hidden,
        d_model=args.d_model,
        N=args.N,
        heads=args.heads
    ).to(device)
    model.apply(init_weights)
    
    # Wrap model with DDP if distributed
    if is_distributed:
        model = DDP(model, device_ids=[rank], output_device=rank, find_unused_parameters=False)
        model_module = model.module  
    else:
        model_module = model
    
    # optimizer = LBFGS(model_module.parameters(), line_search_fn='strong_wolfe', max_iter=20)
    optimizer = Adam(model_module.parameters(), lr=args.lr)


    # Load dataset
    if rank is None or rank == 0:
        print(f"Loading dataset from {args.h5_path}...")
    
    full_dataset = URANSDataset(
        h5_path=args.h5_path,
        coords_path=args.coords_path,
        seq_len=args.seq_len,
        pred_len=args.pred_len,
        residual_points=args.residual_points
    )
    
    # Create train and val datasets using indices if provided (K-fold)
    if train_indices is not None and val_indices is not None:
        train_dataset = Subset(full_dataset, train_indices)
        val_dataset = Subset(full_dataset, val_indices)
        if rank is None or rank == 0:
            print(f"K-Fold Split - Train: {len(train_dataset)} samples, Val: {len(val_dataset)} samples")
    else:
        # Use full dataset for both train and val (legacy behavior)
        train_dataset = full_dataset
        val_dataset = full_dataset
        if rank is None or rank == 0:
            print(f"Dataset loaded: {len(full_dataset)} samples")


    if is_distributed:
        num_workers = 0
        if args.num_workers > 0:
            if rank == 0:
                print(f"Warning: num_workers={args.num_workers} requested but using 0 for distributed training")
                print("         Set num_workers=0 in config to suppress this warning")
    else:
        num_workers = args.num_workers
    
    # Use DistributedSampler for distributed training
    if is_distributed:
        train_sampler = DistributedSampler(
            train_dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=True
        )
        val_sampler = DistributedSampler(
            val_dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=False
        )
        
        if rank == 0:
            print(f"Creating DataLoaders with {num_workers} workers per GPU...")
        
        train_loader = DataLoader(
            train_dataset,
            batch_size=args.batch_size,
            sampler=train_sampler,
            num_workers=num_workers,
            pin_memory=args.pin_memory if num_workers == 0 else False,  # pin_memory requires num_workers=0
            persistent_workers=False
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=args.batch_size,
            sampler=val_sampler,
            num_workers=num_workers,
            pin_memory=args.pin_memory if num_workers == 0 else False,
            persistent_workers=False
        )
    else:
        train_loader = DataLoader(
            train_dataset,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            pin_memory=args.pin_memory
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=args.pin_memory
        )
    
    if rank is None or rank == 0:
        print(f"DataLoaders created. Starting training...\n")

    # Get max_spatial_points from args (None = no limit)
    max_spatial_points = getattr(args, 'max_spatial_points', None)

    # Synchronize all processes before starting training
    if is_distributed:
        dist.barrier()
        if rank == 0:
            print("All processes synchronized. Starting training loop...\n")
    
    epoch_pbar = range(args.num_epochs)
    if (not is_distributed or rank == 0):
        epoch_pbar = tqdm(epoch_pbar, desc='Training Progress')
    
    best_val_loss = float('inf')
    training_history = {
        'train_loss': [],
        'train_supervised_loss': [],
        'train_physics_loss': [],
        'val_loss': [],
        'val_supervised_loss': [],
        'val_physics_loss': []
    }
    continuity_history = []  # Track continuity residual per epoch
    
    for epoch in epoch_pbar:
        if is_distributed:
            train_sampler.set_epoch(epoch)  # Important for shuffling
        
        if rank is None or rank == 0:
            print(f"Starting epoch {epoch+1}...")
        
        train_results = train_one_epoch(
            model,
            train_loader,
            optimizer,
            device,
            epoch=epoch+1,
            max_spatial_points=max_spatial_points,
            is_distributed=is_distributed
        )
        validate_results = validate_one_epoch(
            model,
            val_loader,
            device,
            epoch=epoch+1,
            max_spatial_points=max_spatial_points,
            is_distributed=is_distributed
        )
        
        # Store training history
        training_history['train_loss'].append(train_results['loss'])
        training_history['train_supervised_loss'].append(train_results['supervised_loss'])
        training_history['train_physics_loss'].append(train_results['physics_loss'])
        training_history['val_loss'].append(validate_results['total_loss'])
        training_history['val_supervised_loss'].append(validate_results['supervised_loss'])
        training_history['val_physics_loss'].append(validate_results['physics_loss'])
        
        # Store continuity residual
        cont_residual = train_results['continuity_residual']
        continuity_history.append(cont_residual)
        
        # Track best validation loss
        if validate_results['total_loss'] < best_val_loss:
            best_val_loss = validate_results['total_loss']

        # Update epoch progress bar with metrics (only on rank 0)
        if not is_distributed or rank == 0:
            if isinstance(epoch_pbar, tqdm):
                epoch_pbar.set_postfix({
                    'train_loss': f"{train_results['loss']:.4f}",
                    'val_loss': f"{validate_results['total_loss']:.4f}"
                })
            
            # Print detailed metrics
            print(f"\nEpoch {epoch+1}/{args.num_epochs}")
            print(f"  Train - Loss: {train_results['loss']:.4f}, Supervised: {train_results['supervised_loss']:.4f}, Physics: {train_results['physics_loss']:.4f}")
            print(f"  Val   - Loss: {validate_results['total_loss']:.4f}, Supervised: {validate_results['supervised_loss']:.4f}, Physics: {validate_results['physics_loss']:.4f}")
            print(f"Epoch {epoch+1}: continuity residual = {cont_residual:.6e}")
    
    # Save training history and plots (only on main process)
    if (rank is None or rank == 0) and training_history['train_loss']:
        output_dir = getattr(args, 'output_dir', './outputs')
        experiment_name = getattr(args, 'experiment_name', 'urans_pinnsformer')
        
        # Save training history to CSV
        save_training_history(training_history, output_dir, experiment_name, fold_num)
        
        # Plot and save loss curves
        plot_training_curves(training_history, output_dir, experiment_name, fold_num)
        
        # Save continuity residual history to .npy file
        os.makedirs(output_dir, exist_ok=True)
        fold_suffix = f"_fold{fold_num+1}" if fold_num is not None else ""
        cont_residual_path = os.path.join(output_dir, f"{experiment_name}{fold_suffix}_continuity_residual.npy")
        np.save(cont_residual_path, np.array(continuity_history))
        print(f"Continuity residual history saved to: {cont_residual_path}")
        
        # Save model checkpoint
        checkpoint_dir = getattr(args, 'checkpoint_dir', './checkpoints')
        os.makedirs(checkpoint_dir, exist_ok=True)
        checkpoint_path = os.path.join(checkpoint_dir, f"{experiment_name}{fold_suffix}_model.pt")
        torch.save({
            'model_state': model_module.state_dict(),
            'epoch': args.num_epochs,
            'best_val_loss': best_val_loss,
        }, checkpoint_path)
        print(f"Model checkpoint saved to: {checkpoint_path}")
    
    # Return training results
    results =  {
        'best_val_loss': best_val_loss,
        'final_train_loss': training_history['train_loss'][-1] if training_history['train_loss'] else None,
        'final_val_loss': training_history['val_loss'][-1] if training_history['val_loss'] else None,
        'history': training_history,
        'model_state': model_module.state_dict() if (rank is None or rank == 0) else None
    }

    if is_distributed:
        dist.barrier()
        cleanup_distributed()

    return results


def run_training(rank: int, world_size: int, args: Any, train_indices=None, val_indices=None, fold_num: int = None) -> None:
    """Training function for distributed training (called by spawn)"""
    return _run_training_impl(rank, world_size, args, is_distributed=True, 
                             train_indices=train_indices, val_indices=val_indices, fold_num=fold_num)


def run_single_training(args: Any, train_indices=None, val_indices=None, fold_num: int = None) -> dict:
    """Training function for single GPU/CPU training"""
    return _run_training_impl(rank=None, world_size=None, args=args, is_distributed=False,
                             train_indices=train_indices, val_indices=val_indices, fold_num=fold_num)


def run_distributed_training(args: Any):
    """Launch distributed training across multiple GPUs"""
    world_size = torch.cuda.device_count()
    if world_size == 0:
        raise RuntimeError("No GPUs available for distributed training")
    
    print(f"Launching distributed training on {world_size} GPUs")
    torch.multiprocessing.spawn(
        run_training,
        args=(world_size, args),
        nprocs=world_size,
        join=True
    )


def run_kfold_training(args: Any, is_distributed: bool = False):
    """Run K-fold cross-validation training
    
    Args:
        args: Training arguments
        is_distributed: Whether to use distributed training
    """
    print(f"\n{'='*80}")
    print(f"Starting {args.n_folds}-Fold Cross-Validation")
    print(f"{'='*80}\n")
    
    # Load dataset to get indices
    temp_dataset = URANSDataset(
        h5_path=args.h5_path,
        coords_path=args.coords_path,
        seq_len=args.seq_len,
        pred_len=args.pred_len,
        residual_points=args.residual_points
    )
    
    n_samples = len(temp_dataset)
    indices = np.arange(n_samples)
    
    np.random.seed(args.seed)
    np.random.shuffle(indices)
    
    kfold = KFold(n_splits=args.n_folds, shuffle=False)  # Already shuffled above
    
    fold_results = []
    
    # Determine which folds to run
    if args.fold_to_run is not None:
        if args.fold_to_run < 0 or args.fold_to_run >= args.n_folds:
            raise ValueError(f"fold_to_run must be between 0 and {args.n_folds-1}")
        folds_to_run = [args.fold_to_run]
        print(f"Running only fold {args.fold_to_run + 1}/{args.n_folds}")
    else:
        folds_to_run = range(args.n_folds)
        print(f"Running all {args.n_folds} folds")
    
    # Run training for each fold
    for fold_idx, (train_idx, val_idx) in enumerate(kfold.split(indices)):
        if fold_idx not in folds_to_run:
            continue
            
        print(f"\n{'='*80}")
        print(f"Fold {fold_idx + 1}/{args.n_folds}")
        print(f"{'='*80}")
        print(f"Train samples: {len(train_idx)}, Validation samples: {len(val_idx)}\n")
        
        train_indices = indices[train_idx].tolist()
        val_indices = indices[val_idx].tolist()
        
        # Run training for this fold
        if is_distributed:
            world_size = torch.cuda.device_count()
            torch.multiprocessing.spawn(
                run_training,
                args=(world_size, args, train_indices, val_indices, fold_idx),
                nprocs=world_size,
                join=True
            )
            fold_result = {'fold': fold_idx, 'best_val_loss': None}
        else:
            fold_result = run_single_training(args, train_indices, val_indices, fold_idx)
            fold_result['fold'] = fold_idx
        
        fold_results.append(fold_result)
        
        print(f"\nFold {fold_idx + 1} Complete - Best Val Loss: {fold_result.get('best_val_loss', 'N/A')}")
    
    if len(folds_to_run) == args.n_folds:
        print(f"\n{'='*80}")
        print("K-Fold Cross-Validation Summary")
        print(f"{'='*80}")
        
        valid_losses = [r['best_val_loss'] for r in fold_results if r['best_val_loss'] is not None]
        if valid_losses:
            mean_loss = np.mean(valid_losses)
            std_loss = np.std(valid_losses)
            print(f"Mean Best Val Loss: {mean_loss:.4f} ± {std_loss:.4f}")
            print(f"\nFold Details:")
            for result in fold_results:
                if result['best_val_loss'] is not None:
                    print(f"  Fold {result['fold'] + 1}: {result['best_val_loss']:.4f}")
    
    return fold_results



if __name__ == "__main__":
    args = config_args.parse_args()
    
    # Set random seeds for reproducibility
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    
    use_distributed = getattr(args, 'distributed', False)
    
    if args.use_kfold:
        run_kfold_training(args, is_distributed=use_distributed)
    elif use_distributed:
        run_distributed_training(args)
    else:
        # Single GPU/CPU training without K-fold
        run_single_training(args)