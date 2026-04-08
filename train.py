import argparse
import os
import yaml
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from models import Generator, Discriminator
from data import CCPDDataset
from losses import GANLoss
from utils.checkpoint import save_checkpoint, load_checkpoint
from utils.visualize import make_grid_images


def init_weights(m):
    if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
        nn.init.normal_(m.weight, 0.0, 0.02)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)
    elif isinstance(m, nn.BatchNorm2d):
        nn.init.normal_(m.weight, 1.0, 0.02)
        nn.init.constant_(m.bias, 0)


def train(cfg):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Dataset
    dataset = CCPDDataset(
        root_dir=cfg['data']['root_dir'],
        image_size=cfg['data']['image_size'],
        max_h_tilt=cfg['data']['max_h_tilt'],
        max_v_tilt=cfg['data']['max_v_tilt'],
    )

    val_size = int(len(dataset) * cfg['data'].get('val_split', 0.1))
    train_size = len(dataset) - val_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg['data']['batch_size'],
        shuffle=True,
        num_workers=cfg['data']['num_workers'],
        pin_memory=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg['data']['batch_size'],
        shuffle=False,
        num_workers=cfg['data']['num_workers'],
        pin_memory=True,
    )

    # Models
    G = Generator(ngf=cfg['model']['ngf']).to(device)
    D = Discriminator(ndf=cfg['model']['ndf']).to(device)
    G.apply(init_weights)
    D.apply(init_weights)

    # Optimizers
    opt_G = torch.optim.Adam(
        G.parameters(),
        lr=cfg['training']['lr_g'],
        betas=(cfg['training']['beta1'], cfg['training']['beta2']),
    )
    opt_D = torch.optim.Adam(
        D.parameters(),
        lr=cfg['training']['lr_d'],
        betas=(cfg['training']['beta1'], cfg['training']['beta2']),
    )

    # Loss
    criterion = GANLoss(lambda_l1=cfg['training']['lambda_l1']).to(device)

    # Logging
    os.makedirs(cfg['training']['checkpoint_dir'], exist_ok=True)
    writer = SummaryWriter(cfg['training']['log_dir'])

    # Resume
    start_epoch = 0
    resume = cfg['training'].get('resume', None)
    if resume and os.path.isfile(resume):
        start_epoch = load_checkpoint(resume, G, D, opt_G, opt_D)
        print(f"Resumed from epoch {start_epoch}")

    # Training loop
    global_step = start_epoch * len(train_loader)
    for epoch in range(start_epoch, cfg['training']['epochs']):
        G.train()
        D.train()

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{cfg['training']['epochs']}")
        for batch_idx, (x1, x2, x3, y) in enumerate(pbar):
            x1, x2, x3, y = x1.to(device), x2.to(device), x3.to(device), y.to(device)

            # Generate fake images
            fake = G(x1, x2, x3)

            # --- Update Discriminator ---
            opt_D.zero_grad()
            loss_D = criterion.discriminator_loss(D, y, fake)
            loss_D.backward()
            opt_D.step()

            # --- Update Generator ---
            opt_G.zero_grad()
            loss_G, loss_G_adv, loss_G_l1 = criterion.generator_loss(D, fake, y)
            loss_G.backward()
            opt_G.step()

            # Logging
            global_step += 1
            if batch_idx % cfg['training']['log_interval'] == 0:
                pbar.set_postfix(
                    D=f"{loss_D.item():.4f}",
                    G_adv=f"{loss_G_adv.item():.4f}",
                    G_l1=f"{loss_G_l1.item():.4f}",
                )
                writer.add_scalar('Loss/D', loss_D.item(), global_step)
                writer.add_scalar('Loss/G_adv', loss_G_adv.item(), global_step)
                writer.add_scalar('Loss/G_l1', loss_G_l1.item(), global_step)
                writer.add_scalar('Loss/G_total', loss_G.item(), global_step)

            if global_step % (cfg['training']['log_interval'] * 10) == 0:
                with torch.no_grad():
                    grid = make_grid_images(x1, x2, x3, y, fake.detach())
                    writer.add_image('Train/comparison', grid, global_step)

        # Save checkpoint
        if (epoch + 1) % cfg['training']['save_interval'] == 0:
            ckpt_path = os.path.join(
                cfg['training']['checkpoint_dir'], f"epoch_{epoch+1}.pth"
            )
            save_checkpoint(G, D, opt_G, opt_D, epoch + 1, ckpt_path)
            print(f"Saved checkpoint: {ckpt_path}")

    # Save final
    final_path = os.path.join(cfg['training']['checkpoint_dir'], "final.pth")
    save_checkpoint(G, D, opt_G, opt_D, cfg['training']['epochs'], final_path)
    writer.close()
    print("Training complete.")


def main():
    parser = argparse.ArgumentParser(description='Train LPDi GAN')
    parser.add_argument('--config', type=str, default='configs/default.yaml')
    parser.add_argument('--data_root', type=str, default=None)
    parser.add_argument('--resume', type=str, default=None)
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    if args.data_root:
        cfg['data']['root_dir'] = args.data_root
    if args.resume:
        cfg['training']['resume'] = args.resume

    train(cfg)


if __name__ == '__main__':
    main()
