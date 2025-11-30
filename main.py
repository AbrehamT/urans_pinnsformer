import os
import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
from torch import nn
from torch.optim import LBFGS, Adam
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torch.nn.parallel import DistributedDataParallel as DDP
from sklearn.model_selection import KFold, train_test_split
from tqdm import tqdm

from dataset import URANSDataset
from model import PINNsformer
from train import train_one_epoch, validate_one_epoch, test
from config import config_args
from typing import Any

# Configure which GPUs to use (exclude GPU 3)
def setup_gpu_visibility():
    """Set CUDA_VISIBLE_DEVICES to exclude GPU 3"""
    # Get total number of GPUs available on the system
    import subprocess
    try:
        result = subprocess.run(['nvidia-smi', '-L'], capture_output=True, text=True)
        num_gpus = len(result.stdout.strip().split('\n'))
    except:
        # Fallback: assume we can check with PyTorch
        if not torch.cuda.is_available():
            return
        num_gpus = torch.cuda.device_count()
    
    # Create list of GPUs excluding GPU 3
    available_gpus = [str(i) for i in range(num_gpus) if i != 3]
    
    if available_gpus:
        os.environ['CUDA_VISIBLE_DEVICES'] = ','.join(available_gpus)
        print(f"GPU Configuration: Using GPUs {','.join(available_gpus)} (excluding GPU 3)")
    else:
        print("Warning: No GPUs available after excluding GPU 3")

# Call this before any CUDA operations
if 'CUDA_VISIBLE_DEVICES' not in os.environ:
    setup_gpu_visibility()

def init_weights(m):
    if isinstance(m, nn.Linear):
        torch.nn.init.xavier_uniform_(m.weight)
        m.bias.data.fill_(0.01)

def setup_distributed(rank, world_size, backend='nccl'):
    """Initialize distributed training"""
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '12355'
    dist.init_process_group(backend=backend, rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)

def cleanup_distributed():
    """Cleanup distributed training"""
    dist.destroy_process_group()

def _run_training_impl(rank: int, world_size: int, args: Any, is_distributed: bool) -> None:
    """Internal implementation of training loop"""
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
        # Handle device selection properly for single GPU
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
        print(f"Model running on {device}..\n")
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
        model_module = model.module  # Access underlying model
    else:
        model_module = model
    
    optimizer = LBFGS(model_module.parameters(), line_search_fn='strong_wolfe', max_iter=20)
    # optimizer = Adam(model_module.parameters(), lr=args.lr)


    # Load dataset
    if rank is None or rank == 0:
        print(f"Loading dataset from {args.h5_path}...")
    
    train_dataset = URANSDataset(
        h5_path=args.h5_path,
        coords_path=args.coords_path,
        seq_len=args.seq_len,
        pred_len=args.pred_len,
        residual_points=args.residual_points
    )
    
    if rank is None or rank == 0:
        print(f"Dataset loaded: {len(train_dataset)} samples")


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
            train_dataset,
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
            train_dataset,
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
            train_dataset,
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

    # if is_distributed:
        # cleanup_distributed()


def run_training(rank: int, world_size: int, args: Any) -> None:
    """Training function for distributed training (called by spawn)"""
    _run_training_impl(rank, world_size, args, is_distributed=True)


def run_single_training(args: Any) -> None:
    """Training function for single GPU/CPU training"""
    _run_training_impl(rank=None, world_size=None, args=args, is_distributed=False)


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


if __name__ == "__main__":
    args = config_args.parse_args()
    
    # Check if distributed training is requested
    use_distributed = getattr(args, 'distributed', False) or os.environ.get('WORLD_SIZE') is not None
    
    if use_distributed:
        run_distributed_training(args)
    else:
        # Single GPU/CPU training
        run_single_training(args)