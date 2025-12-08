import numpy as np
import torch
from torch import nn, optim
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score
from typing import Tuple, Optional
from tqdm import tqdm

def train_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: optim.Optimizer,
    device: torch.device,
    epoch: int = 0,
    max_spatial_points: Optional[int] = None,
    is_distributed: bool = False,
):
    model.train()
    total_train_loss = 0.0
    total_supervised_loss = 0.0
    total_physics_loss = 0.0
    total_continuity_residual = 0.0
    
    is_lbfgs = isinstance(optimizer, optim.LBFGS)
    
    # Only show progress bar on rank 0 for distributed training
    if is_distributed:
        try:
            rank = torch.distributed.get_rank()
            pbar = tqdm(dataloader, desc=f'Epoch {epoch} [Train]', leave=False) if rank == 0 else dataloader
        except RuntimeError:
            # Not in distributed mode
            pbar = tqdm(dataloader, desc=f'Epoch {epoch} [Train]', leave=False)
    else:
        pbar = tqdm(dataloader, desc=f'Epoch {epoch} [Train]', leave=False)
    
    for batch_idx, (input, targets, residuals) in enumerate(pbar):
        # print(f"Batch {batch_idx} of {len(dataloader)}")
        for key, value in input.items():
            input[key] = value.to(device)
        for key, value in targets.items():
            targets[key] = value.to(device)

        coords = input['coords']
        times = input['times']
        batch_size = times.shape[0]
        seq_len = times.shape[1]
        N = coords.shape[1]

        if max_spatial_points is not None and N > max_spatial_points:
            # print(f"Sampling {max_spatial_points} spatial points")
            if is_distributed:
                torch.manual_seed(batch_idx)
            indices = torch.randperm(N)[:max_spatial_points]
            if is_distributed:
                torch.manual_seed(torch.initial_seed())
            # indices = torch.randperm(N)[:max_spatial_points]
            coords = coords[:, indices, :]
            targets['U'] = targets['U'][:, :, indices, :]
            targets['p'] = targets['p'][:, :, indices, :]
            N = max_spatial_points

        x_flat = coords[:, :, 0].unsqueeze(-1).repeat(1, seq_len, 1).reshape(batch_size, -1, 1).requires_grad_(True)
        y_flat = coords[:, :, 1].unsqueeze(-1).repeat(1, seq_len, 1).reshape(batch_size, -1, 1).requires_grad_(True)
        t_flat = times.unsqueeze(-1).repeat(1, 1, N).reshape(batch_size, -1, 1).requires_grad_(True)
        nut_flat = residuals['nut'].repeat(1, 1, N).reshape(batch_size, -1, 1).requires_grad_(True)

        loss_dict = {}
        batch_cont_residual = 0.0
        
        if is_lbfgs:
            def closure():
                optimizer.zero_grad()
                outputs = model(x_flat, y_flat, t_flat)
                targets_U_flat = targets['U'].reshape(batch_size, -1, 3).repeat(1, seq_len, 1)
                targets_p_flat = targets['p'].reshape(batch_size, -1, 1).repeat(1, seq_len, 1)
                
                supervised_loss = torch.mean((outputs['U'] - targets_U_flat)**2) + torch.mean((outputs['p'] - targets_p_flat)**2)
                
                # Separate residual pass for physics loss
                if residuals is not None:
                    for key, value in residuals.items():
                        residuals[key] = value.to(device)
                    
                    res_coords = residuals['coords']
                    res_times = residuals['t']
                    
                    x_res = res_coords[:, :, 0].unsqueeze(-1).requires_grad_(True)
                    y_res = res_coords[:, :, 1].unsqueeze(-1).requires_grad_(True)
                    t_res = res_times.requires_grad_(True)
                    nut_res = residuals['nut'].requires_grad_(True)

                    res_outputs = model(x_res, y_res, t_res)    
                    physics_loss = torch.mean(res_outputs['f']**2)
                else:
                    physics_loss = torch.mean(outputs['f']**2)
                
                loss = supervised_loss + physics_loss
                loss_dict['supervised'] = supervised_loss.item()
                loss_dict['physics'] = physics_loss.item()
                loss_dict['total'] = loss.item()
                
                # Compute continuity residual from model outputs
                u = outputs['U'][:, :, 0]  # Extract u component
                v = outputs['U'][:, :, 1]  # Extract v component

                loss.backward()
                return loss
            loss = optimizer.step(closure)
        else:
            optimizer.zero_grad()
            outputs = model(x_flat, y_flat, t_flat)
            targets_U_flat = targets['U'].reshape(batch_size, -1, 3).repeat(1, seq_len, 1)
            targets_p_flat = targets['p'].reshape(batch_size, -1, 1).repeat(1, seq_len, 1)
            supervised_loss = torch.mean((outputs['U'] - targets_U_flat)**2) + torch.mean((outputs['p'] - targets_p_flat)**2)
            
            # Compute continuity residual from model outputs
            u = outputs['U'][:, :, 0]  # Extract u component
            v = outputs['U'][:, :, 1]  # Extract v component
            
            if residuals is not None:
                for key, value in residuals.items():
                    residuals[key] = value.to(device)
                    
                res_coords = residuals['coords']
                res_times = residuals['t']
                    
                x_res = res_coords[:, :, 0].unsqueeze(-1).requires_grad_(True)
                y_res = res_coords[:, :, 1].unsqueeze(-1).requires_grad_(True)
                t_res = res_times.requires_grad_(True)
                nut_res = residuals['nut'].requires_grad_(True)

                res_outputs = model(x_res, y_res, t_res)    
                physics_loss = torch.mean(res_outputs['f']**2)

            else:
                physics_loss = torch.mean(outputs['f']**2)
            
            loss = supervised_loss / supervised_loss.detach() + physics_loss / physics_loss.detach()
            
            loss_dict['supervised'] = supervised_loss.item()
            loss_dict['physics'] = physics_loss.item()
            loss_dict['total'] = supervised_loss.item() + physics_loss.item()  # Raw total for logging
            loss_dict['cont_residual'] = batch_cont_residual
            loss.backward()
            optimizer.step()
        
        # Update running totals
        total_train_loss += loss_dict['total']
        total_supervised_loss += loss_dict['supervised']
        total_physics_loss += loss_dict['physics']
        total_continuity_residual += loss_dict['cont_residual']
        
        # Update progress bar (only on rank 0 for distributed training)
        if isinstance(pbar, tqdm):
            avg_loss = total_train_loss / (batch_idx + 1)
            sup = loss_dict['supervised']
            phy = loss_dict['physics']
            pbar.set_postfix({
                'loss': f'{avg_loss:.4f}',
                'sup': f'{sup:.4f}',
                'phy': f'{phy:.4f}'
            })
    
    # Average continuity residual over all batches for the epoch
    avg_continuity_residual = total_continuity_residual / len(dataloader)
    
    return {
        'loss': total_train_loss / len(dataloader),
        'supervised_loss': total_supervised_loss / len(dataloader),
        'physics_loss': total_physics_loss / len(dataloader),
        'continuity_residual': avg_continuity_residual
    }



def validate_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    epoch: int = 0,
    max_spatial_points: Optional[int] = None,
    is_distributed: bool = False,
):
    model.eval()
    total_val_loss = 0.0
    total_supervised_loss = 0.0
    total_physics_loss = 0.0
    
    # Only show progress bar on rank 0 for distributed training
    if is_distributed:
        try:
            rank = torch.distributed.get_rank()
            pbar = tqdm(dataloader, desc=f'Epoch {epoch} [Val]', leave=False) if rank == 0 else dataloader
        except RuntimeError:
            pbar = tqdm(dataloader, desc=f'Epoch {epoch} [Val]', leave=False)
    else:
        pbar = tqdm(dataloader, desc=f'Epoch {epoch} [Val]', leave=False)
    
    for batch_idx, (input, targets, residuals) in enumerate(pbar):
        for key, value in input.items():
            input[key] = value.to(device)
        for key, value in targets.items():
            targets[key] = value.to(device)

        coords = input['coords']
        times = input['times']
        batch_size = times.shape[0]
        seq_len = times.shape[1]
        N = coords.shape[1]

        if max_spatial_points is not None and N > max_spatial_points:
            indices = torch.randperm(N)[:max_spatial_points]
            coords = coords[:, indices, :]
            targets['U'] = targets['U'][:, :, indices, :]
            targets['p'] = targets['p'][:, :, indices, :]
            N = max_spatial_points

        with torch.set_grad_enabled(True):
            x_flat = coords[:, :, 0].unsqueeze(-1).repeat(1, seq_len, 1).reshape(batch_size, -1, 1).requires_grad_(True)
            y_flat = coords[:, :, 1].unsqueeze(-1).repeat(1, seq_len, 1).reshape(batch_size, -1, 1).requires_grad_(True)
            t_flat = times.unsqueeze(-1).repeat(1, 1, N).reshape(batch_size, -1, 1).requires_grad_(True)
            nut_flat = residuals['nut'].repeat(1, 1, N).reshape(batch_size, -1, 1).requires_grad_(True)
            outputs = model(x_flat, y_flat, t_flat)
            
            targets_U_flat = targets['U'].reshape(batch_size, -1, 3).repeat(1, seq_len, 1)
            targets_p_flat = targets['p'].reshape(batch_size, -1, 1).repeat(1, seq_len, 1)

            
            supervised_loss = torch.mean((outputs['U'] - targets_U_flat)**2) + torch.mean((outputs['p'] - targets_p_flat)**2)
            physics_loss = torch.mean(outputs['f']**2)
            
            if residuals is not None:
                for key, value in residuals.items():
                    residuals[key] = value.to(device)
                
                res_coords = residuals['coords']
                res_times = residuals['t']
                
                x_res = res_coords[:, :, 0].unsqueeze(-1).requires_grad_(True)
                y_res = res_coords[:, :, 1].unsqueeze(-1).requires_grad_(True)
                t_res = res_times.requires_grad_(True)

                res_outputs = model(x_res, y_res, t_res)    
                # physics_loss = physics_loss + torch.mean(res_outputs['f']**2)
                physics_loss = torch.mean(res_outputs['f']**2)
            else:
                physics_loss = torch.mean(outputs['f']**2)
            # loss = supervised_loss + physics_loss
            loss = supervised_loss / supervised_loss.detach() + physics_loss / physics_loss.detach()

        # Extract scalar values and clear computational graph
        total_val_loss += supervised_loss.item() + physics_loss.item()  # Raw total for logging
        total_supervised_loss += supervised_loss.item()
        total_physics_loss += physics_loss.item()
        
        # Clear cache to free memory
        del x_flat, y_flat, t_flat, outputs, loss, supervised_loss, physics_loss
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        if isinstance(pbar, tqdm):
            avg_loss = total_val_loss / (batch_idx + 1)
            pbar.set_postfix({
                'loss': f'{avg_loss:.4f}',
                'sup': f'{total_supervised_loss / (batch_idx + 1):.4f}',
                'phy': f'{total_physics_loss / (batch_idx + 1):.4f}'
            })
    
    return {
        'total_loss': total_val_loss / len(dataloader),
        'supervised_loss': total_supervised_loss / len(dataloader),
        'physics_loss': total_physics_loss / len(dataloader)
    }


def test(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    max_spatial_points: Optional[int] = None,
    is_distributed: bool = False,
):
    model.eval()
    total_test_loss = 0.0
    total_supervised_loss = 0.0
    total_physics_loss = 0.0
    all_predictions = []
    all_targets = []
    
    if is_distributed:
        try:
            rank = torch.distributed.get_rank()
            pbar = tqdm(dataloader, desc='Testing', leave=True) if rank == 0 else dataloader
        except RuntimeError:
            pbar = tqdm(dataloader, desc='Testing', leave=True)
    else:
        pbar = tqdm(dataloader, desc='Testing', leave=True)
    
    for batch_idx, (input, targets, residuals) in enumerate(pbar):
        for key, value in input.items():
            input[key] = value.to(device)
        for key, value in targets.items():
            targets[key] = value.to(device)

        coords = input['coords']
        times = input['times']
        batch_size = times.shape[0]
        seq_len = times.shape[1]
        N = coords.shape[1]
        
        if max_spatial_points is not None and N > max_spatial_points:
            indices = torch.randperm(N)[:max_spatial_points]
            coords = coords[:, indices, :]
            targets['U'] = targets['U'][:, :, indices, :]
            targets['p'] = targets['p'][:, :, indices, :]
            N = max_spatial_points

        # Using torch.set_grad_enabled(True) to enable gradients only for physics loss computation
        with torch.set_grad_enabled(True):
            x_flat = coords[:, :, 0].unsqueeze(-1).repeat(1, seq_len, 1).reshape(batch_size, -1, 1).requires_grad_(True)
            y_flat = coords[:, :, 1].unsqueeze(-1).repeat(1, seq_len, 1).reshape(batch_size, -1, 1).requires_grad_(True)
            t_flat = times.unsqueeze(-1).repeat(1, 1, N).reshape(batch_size, -1, 1).requires_grad_(True)
            nut_flat = residuals['nut'].repeat(1, 1, N).reshape(batch_size, -1, 1).requires_grad_(True) 
            outputs = model(x_flat, y_flat, t_flat)
            
            targets_U_flat = targets['U'].reshape(batch_size, -1, 3).repeat(1, seq_len, 1)
            targets_p_flat = targets['p'].reshape(batch_size, -1, 1).repeat(1, seq_len, 1)

            
            supervised_loss = torch.mean((outputs['U'] - targets_U_flat)**2) + torch.mean((outputs['p'] - targets_p_flat)**2)
            physics_loss = torch.mean(outputs['f']**2)
            
            if residuals is not None:
                for key, value in residuals.items():
                    residuals[key] = value.to(device)
                
                res_coords = residuals['coords']
                res_times = residuals['t']
                
                x_res = res_coords[:, :, 0].unsqueeze(-1).requires_grad_(True)
                y_res = res_coords[:, :, 1].unsqueeze(-1).requires_grad_(True)
                t_res = res_times.requires_grad_(True)

                res_outputs = model(x_res, y_res, t_res)    
                physics_loss = torch.mean(res_outputs['f']**2)
                # physics_loss = physics_loss + torch.mean(res_outputs['f']**2)
            else:
                physics_loss = torch.mean(outputs['f']**2)
            # loss = supervised_loss + physics_loss
            loss = supervised_loss / supervised_loss.detach() + physics_loss / physics_loss.detach()
        
        total_test_loss += supervised_loss.item() + physics_loss.item()  # Raw total for logging
        total_supervised_loss += supervised_loss.item()
        total_physics_loss += physics_loss.item()
        
        all_predictions.append({
            'U': outputs['U'].detach().cpu(),
            'p': outputs['p'].detach().cpu(),
            'f': outputs['f'].detach().cpu()
        })
        all_targets.append({
            'U': targets['U'].cpu(),
            'p': targets['p'].cpu()
        })
        
        del x_flat, y_flat, t_flat, outputs, loss, supervised_loss, physics_loss
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        if isinstance(pbar, tqdm):
            avg_loss = total_test_loss / (batch_idx + 1)
            pbar.set_postfix({
                'loss': f'{avg_loss:.4f}',
                'sup': f'{total_supervised_loss / (batch_idx + 1):.4f}',
                'phy': f'{total_physics_loss / (batch_idx + 1):.4f}'
            })
    
    return {
        'total_loss': total_test_loss / len(dataloader),
        'supervised_loss': total_supervised_loss / len(dataloader),
        'physics_loss': total_physics_loss / len(dataloader),
        'predictions': all_predictions,
        'targets': all_targets
    }