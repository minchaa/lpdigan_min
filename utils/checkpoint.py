import os
import torch


def save_checkpoint(G, D, opt_G, opt_D, epoch, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({
        'epoch': epoch,
        'G_state_dict': G.state_dict(),
        'D_state_dict': D.state_dict(),
        'opt_G_state_dict': opt_G.state_dict(),
        'opt_D_state_dict': opt_D.state_dict(),
    }, path)


def load_checkpoint(path, G, D=None, opt_G=None, opt_D=None):
    ckpt = torch.load(path, map_location='cpu', weights_only=False)
    G.load_state_dict(ckpt['G_state_dict'])
    if D is not None and 'D_state_dict' in ckpt:
        D.load_state_dict(ckpt['D_state_dict'])
    if opt_G is not None and 'opt_G_state_dict' in ckpt:
        opt_G.load_state_dict(ckpt['opt_G_state_dict'])
    if opt_D is not None and 'opt_D_state_dict' in ckpt:
        opt_D.load_state_dict(ckpt['opt_D_state_dict'])
    return ckpt.get('epoch', 0)
