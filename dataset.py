import torch
from torch.utils.data import Dataset
import h5py
import numpy as np
import os


class URANSDataset(Dataset):
    """
    Dataset for URANS fields stored in openfoam_urans.h5 and cell_centers.npy.
    
    Supports:
      - auto sequence slicing (seq_len → pred_len)
      - returns coords aligned with U/p/nut/Q
      - optionally returns physics residual sample points
      - all data loaded into memory (no h5py multiprocessing issues)
    """
    
    def __init__(self,
                 h5_path,
                 coords_path,
                 seq_len=1,
                 pred_len=1,
                 residual_points=0):
        
        # Load coordinates
        self.coords = torch.from_numpy(np.load(coords_path)).float()  # (N, 3)

        # Load ALL data into memory at initialization
        print(f"Loading h5 data into memory from {h5_path}...")
        with h5py.File(h5_path, "r") as f:
            self.U = torch.from_numpy(f["U/data"][:]).float()  # (T, N, 3)
            self.p = torch.from_numpy(f["p/data"][:]).float()  # (T, N)
            self.nut = torch.from_numpy(f["nut/data"][:]).float()  # (T, N)
            self.Q = torch.from_numpy(f["Q/data"][:]).float()  # (T, N, ?)
            self.t = torch.from_numpy(f["metadata/timesteps"][:]).float()  # (T,)
            
            self.T = self.U.shape[0]
            self.N = self.U.shape[1]
        
        print(f"Loaded data shapes: U={self.U.shape}, p={self.p.shape}, nut={self.nut.shape}, Q={self.Q.shape}, t={self.t.shape}")

        self.seq_len = seq_len
        self.pred_len = pred_len

        # Physics residual samplings
        self.N_residual = residual_points

    def __len__(self):
        return self.T - self.seq_len - self.pred_len

    def _sample_residual_points(self, start_t, end_t):
        """
        Samples random spatio-temporal points for physics-informed residual loss:
           ∂u/∂t + ∇·(u⊗u) + ∇p − ∇·(ν_eff ∇u) REWRITTEN AS: u_t + u*u_x + p_x - nabla*(v_ff u_x)
        """
        if self.N_residual == 0:
            return None

        # Generate random indices
        t_idx = torch.randint(start_t, end_t, (self.N_residual,))
        x_idx = torch.randint(0, self.N, (self.N_residual,))

        coords = self.coords[x_idx]  # (N_residual, 3)
        tvals = self.t[t_idx]  # (N_residual,)
        Uvals = self.U[t_idx, x_idx]  # (N_residual, 3)
        pvals = self.p[t_idx, x_idx]  # (N_residual,)
        nutvals = self.nut[t_idx, x_idx]  # (N_residual,)

        return {
            "coords": coords,
            "t": tvals.unsqueeze(-1),
            "U": Uvals,
            "p": pvals.unsqueeze(-1),
            "nut": nutvals.unsqueeze(-1),
        }

    def __getitem__(self, idx):
        s = idx
        e = idx + self.seq_len
        p_end = e + self.pred_len

        # Extract time slices - all from in-memory tensors
        U_seq   = self.U[s:e]       # (seq_len, N, 3)
        p_seq   = self.p[s:e].unsqueeze(-1)  # (seq_len, N, 1)
        nut_seq = self.nut[s:e].unsqueeze(-1)  # (seq_len, N, 1)
        Q_seq   = self.Q[s:e]       # (seq_len, N, ?)
        t_seq   = self.t[s:e]       # (seq_len,)

        # Target fields
        U_target   = self.U[e:p_end]  # (pred_len, N, 3)
        p_target   = self.p[e:p_end].unsqueeze(-1)  # (pred_len, N, 1)
        nut_target = self.nut[e:p_end].unsqueeze(-1)  # (pred_len, N, 1)

        # Residual samples
        residuals = self._sample_residual_points(s, e)

        return {
            "coords": self.coords,      # (N, 3)
            "U": U_seq,                 # (seq_len, N, 3)
            "p": p_seq,                 # (seq_len, N, 1)
            "nut": nut_seq,             # (seq_len, N, 1)
            "Q": Q_seq,                 # (seq_len, N, ?)
            "times": t_seq,             # (seq_len,)
        }, {
            "U": U_target,              # (pred_len, N, 3)
            "p": p_target,              # (pred_len, N, 1)
            "nut": nut_target           # (pred_len, N, 1)
        }, residuals