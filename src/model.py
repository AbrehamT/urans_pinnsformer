# implementation of PINNsformer
# paper: PINNsFormer: A Transformer-Based Framework For Physics-Informed Neural Networks
# link: https://arxiv.org/abs/2307.11833

import torch
import torch.nn as nn
import pdb

from util import get_clones

class WaveAct(nn.Module):
    def __init__(self):
        super(WaveAct, self).__init__() 
        self.w1 = nn.Parameter(torch.ones(1), requires_grad=True)
        self.w2 = nn.Parameter(torch.ones(1), requires_grad=True)

    def forward(self, x):
        return self.w1 * torch.sin(x) + self.w2 * torch.cos(x)

class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff=256):
        super(FeedForward, self).__init__() 
        self.linear = nn.Sequential(*[
            nn.Linear(d_model, d_ff),
            WaveAct(),
            nn.Linear(d_ff, d_ff),
            WaveAct(),
            nn.Linear(d_ff, d_model)
        ])

    def forward(self, x):
        return self.linear(x)


class EncoderLayer(nn.Module):
    def __init__(self, d_model, heads):
        super(EncoderLayer, self).__init__()

        self.attn = nn.MultiheadAttention(embed_dim=d_model, num_heads=heads, batch_first=True)
        self.ff = FeedForward(d_model)
        self.act1 = WaveAct()
        self.act2 = WaveAct()
        
    def forward(self, x):
        x2 = self.act1(x)
        x = x + self.attn(x2,x2,x2)[0]
        x2 = self.act2(x)
        x = x + self.ff(x2)
        return x


class DecoderLayer(nn.Module):
    def __init__(self, d_model, heads):
        super(DecoderLayer, self).__init__()

        self.attn = nn.MultiheadAttention(embed_dim=d_model, num_heads=heads, batch_first=True)
        self.ff = FeedForward(d_model)
        self.act1 = WaveAct()
        self.act2 = WaveAct()

    def forward(self, x, e_outputs): 
        x2 = self.act1(x)
        x = x + self.attn(x2, e_outputs, e_outputs)[0]
        x2 = self.act2(x)
        x = x + self.ff(x2)
        return x


class Encoder(nn.Module):
    def __init__(self, d_model, N, heads):
        super(Encoder, self).__init__()
        self.N = N
        self.layers = get_clones(EncoderLayer(d_model, heads), N)
        self.act = WaveAct()

    def forward(self, x):
        for i in range(self.N):
            x = self.layers[i](x)
        return self.act(x)


class Decoder(nn.Module):
    def __init__(self, d_model, N, heads):
        super(Decoder, self).__init__()
        self.N = N
        self.layers = get_clones(DecoderLayer(d_model, heads), N)
        self.act = WaveAct()
        
    def forward(self, x, e_outputs):
        for i in range(self.N):
            x = self.layers[i](x, e_outputs)
        return self.act(x)



class PINNsformer(nn.Module):
    def __init__(self, d_out, d_model, d_hidden, N, heads):
        super(PINNsformer, self).__init__()

        self.linear_emb = nn.Linear(3, d_model)

        self.encoder = Encoder(d_model, N, heads)
        self.decoder = Decoder(d_model, N, heads)
        self.linear_out = nn.Sequential(*[
            nn.Linear(d_model, d_hidden),
            WaveAct(),
            nn.Linear(d_hidden, d_hidden),
            WaveAct(),
            nn.Linear(d_hidden, d_out)
        ])

    def forward(self, x, y, t):
        src = torch.cat((x,y,t), dim=-1)
        src = self.linear_emb(src)
        e_outputs = self.encoder(src)
        d_output = self.decoder(src, e_outputs)
        output = self.linear_out(d_output)
        psi = output[:, :, 0]
        p = output[:, :, 1]
        nut = output[:, :, 2]
        nut = torch.nn.functional.softplus(nut)
        
        u = torch.autograd.grad(outputs=psi, inputs = y,   grad_outputs=torch.ones_like(psi), create_graph = True, retain_graph = True)[0]
        v = - torch.autograd.grad(outputs=psi, inputs = x, grad_outputs=torch.ones_like(psi), create_graph = True, retain_graph = True)[0]
        
        u_t = torch.autograd.grad(outputs=u, inputs = t, grad_outputs=torch.ones_like(u), create_graph=True, retain_graph=True)[0] 
        u_x = torch.autograd.grad(outputs=u, inputs = x, grad_outputs=torch.ones_like(u), create_graph=True, retain_graph=True)[0] 
        u_y = torch.autograd.grad(outputs=u, inputs = y, grad_outputs=torch.ones_like(u), create_graph=True, retain_graph=True)[0] 
        
        u_xx = torch.autograd.grad(outputs=u_x, inputs = x, grad_outputs=torch.ones_like(u_x), create_graph=True, retain_graph=True)[0] 
        u_yy = torch.autograd.grad(outputs=u_y, inputs = y, grad_outputs=torch.ones_like(u_y), create_graph=True, retain_graph=True)[0] 

        v_t = torch.autograd.grad(outputs=v, inputs = t, grad_outputs=torch.ones_like(v), create_graph=True, retain_graph=True)[0]
        v_x = torch.autograd.grad(outputs=v, inputs = x, grad_outputs=torch.ones_like(v), create_graph=True, retain_graph=True)[0]
        v_y = torch.autograd.grad(outputs=v, inputs = y, grad_outputs=torch.ones_like(v), create_graph=True, retain_graph=True)[0]

        v_xx = torch.autograd.grad(outputs=v_x, inputs = x, grad_outputs=torch.ones_like(v_x), create_graph=True, retain_graph=True)[0]
        v_yy = torch.autograd.grad(outputs=v_y, inputs = y, grad_outputs=torch.ones_like(v_y), create_graph=True, retain_graph=True)[0]

        p_x = torch.autograd.grad(outputs=p, inputs=x, grad_outputs=torch.ones_like(p), create_graph=True, retain_graph=True)[0]
        p_y = torch.autograd.grad(outputs=p, inputs=y, grad_outputs=torch.ones_like(p), create_graph=True, retain_graph=True)[0]

        nu = 1.0 / 3900.0      # molecular viscosity
        nu_eff = nu + nut      # (batch, N, 1)

        # gradients of effective viscosity
        nu_x = torch.autograd.grad(nu_eff, x,
                                grad_outputs=torch.ones_like(nu_eff),
                                create_graph=True, retain_graph=True)[0]

        nu_y = torch.autograd.grad(nu_eff, y,
                                grad_outputs=torch.ones_like(nu_eff),
                                create_graph=True, retain_graph=True)[0]

        # Variable-coefficient diffusion (Not sure if this is correct, might be wrong)

        diff_u = nu_eff * (u_xx + u_yy) + nu_x * u_x + nu_y * u_y
        diff_v = nu_eff * (v_xx + v_yy) + nu_x * v_x + nu_y * v_y

        # diff_u = nu_eff * (u_xx + u_yy)
        # diff_v = nu_eff * (v_xx + v_yy)

        # URANS residuals (Using the Eddy Viscosity Model as a constatn, might replace with a models predicition of nut later)
            # Did replace with models prediction of nut. Disable this and other stuff if u wanna just use the nut provided from the dataset

        f_u = u_t + u*u_x + v*u_y + p_x - diff_u
        f_v = v_t + u*v_x + v*v_y + p_y - diff_v


        # f_u = u_t + (u*u_x + v*u_y) + p_x - 0.01*(u_xx + u_yy) 
        # f_v = v_t + (u*v_x + v*v_y) + p_y - 0.01*(v_xx + v_yy)

        batch_size = x.shape[0]
        seq_len_flat = x.shape[1]
        
        U_stacked = torch.stack([u.squeeze(-1), v.squeeze(-1)], dim=-1)
        U_stacked = torch.cat([U_stacked, torch.zeros_like(U_stacked[:, :, :1])], dim=-1)
        
        p_out = p.unsqueeze(-1)
        
        f_stacked = torch.stack([f_u, f_v], dim=-1)

        output = {
            'f': f_stacked,
            'U': U_stacked,
            'p': p_out,
            'nut': nut
        }

        return output
