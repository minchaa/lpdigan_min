import argparse
import yaml
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from models import Generator
from data import CCPDDataset
from utils.checkpoint import load_checkpoint


def evaluate(cfg, checkpoint_path):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Lazy import to allow running without lpips installed
    import lpips

    dataset = CCPDDataset(
        root_dir=cfg['data']['root_dir'],
        image_size=cfg['data']['image_size'],
        max_h_tilt=cfg['data']['max_h_tilt'],
        max_v_tilt=cfg['data']['max_v_tilt'],
    )
    loader = DataLoader(
        dataset,
        batch_size=cfg['data']['batch_size'],
        shuffle=False,
        num_workers=cfg['data']['num_workers'],
    )

    G = Generator(ngf=cfg['model']['ngf']).to(device)
    load_checkpoint(checkpoint_path, G)
    G.eval()

    lpips_fn = lpips.LPIPS(net=cfg['evaluation']['lpips_net']).to(device)

    total_lpips = 0.0
    count = 0

    with torch.no_grad():
        for x1, x2, x3, y in tqdm(loader, desc="Evaluating LPIPS"):
            x1, x2, x3, y = x1.to(device), x2.to(device), x3.to(device), y.to(device)
            fake = G(x1, x2, x3)

            # LPIPS expects [-1, 1] range
            scores = lpips_fn(fake, y)
            total_lpips += scores.sum().item()
            count += y.size(0)

    mean_lpips = total_lpips / count
    print(f"Mean LPIPS: {mean_lpips:.4f} (target: 0.25)")
    return mean_lpips


def main():
    parser = argparse.ArgumentParser(description='Evaluate LPDi GAN')
    parser.add_argument('--config', type=str, default='configs/default.yaml')
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--data_root', type=str, default=None)
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    if args.data_root:
        cfg['data']['root_dir'] = args.data_root

    evaluate(cfg, args.checkpoint)


if __name__ == '__main__':
    main()
