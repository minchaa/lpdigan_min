import argparse
import os
import yaml
import numpy as np
import cv2
import torch
from tqdm import tqdm

from models import Generator
from data.ccpd_dataset import CCPDDataset
from data.lp_template import generate_random_template, render_lp_template, decode_lp_chars
from utils.checkpoint import load_checkpoint


def composite_lp(original_img, synthetic_lp, vertices):
    """Paste synthetic LP back into the original image using inverse perspective transform.

    Args:
        original_img: original full image (H, W, 3) BGR
        synthetic_lp: generated LP image (256, 256, 3) BGR
        vertices: 4 vertices of LP region in original image
    Returns:
        composited image (H, W, 3)
    """
    s = synthetic_lp.shape[0]
    src = np.array([[0, 0], [s, 0], [s, s], [0, s]], dtype=np.float32)
    dst = vertices.astype(np.float32)
    M = cv2.getPerspectiveTransform(src, dst)

    h, w = original_img.shape[:2]
    warped = cv2.warpPerspective(synthetic_lp, M, (w, h))

    # Create mask for blending
    mask = np.zeros((h, w), dtype=np.uint8)
    pts = vertices.astype(np.int32).reshape((-1, 1, 2))
    cv2.fillPoly(mask, [pts], 255)

    result = original_img.copy()
    result[mask == 255] = warped[mask == 255]
    return result


def tensor_to_cv2(tensor):
    """Convert tensor [-1,1] CHW RGB to numpy [0,255] HWC BGR."""
    img = tensor.cpu().numpy()
    img = np.transpose(img, (1, 2, 0))  # CHW -> HWC
    img = (img * 0.5 + 0.5) * 255.0     # [-1,1] -> [0,255]
    img = img.clip(0, 255).astype(np.uint8)
    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    return img


def inference(cfg, checkpoint_path, input_dir, output_dir):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    G = Generator(ngf=cfg['model']['ngf']).to(device)
    load_checkpoint(checkpoint_path, G)
    G.eval()

    dataset = CCPDDataset(
        root_dir=input_dir,
        image_size=cfg['data']['image_size'],
        max_h_tilt=cfg['data']['max_h_tilt'],
        max_v_tilt=cfg['data']['max_v_tilt'],
    )

    os.makedirs(output_dir, exist_ok=True)

    with torch.no_grad():
        for idx in tqdm(range(len(dataset)), desc="De-identifying"):
            sample = dataset.samples[idx]
            x1, x2, x3, y = dataset[idx]

            # Use random template for de-identification
            # generate_random_template returns BGR; _to_tensor handles BGR->RGB
            random_template = generate_random_template(cfg['data']['image_size'])
            random_template = dataset._to_tensor(random_template)

            x1_rand = random_template.unsqueeze(0).to(device)
            x2_in = x2.unsqueeze(0).to(device)
            x3_in = x3.unsqueeze(0).to(device)

            fake = G(x1_rand, x2_in, x3_in)
            fake_cv2 = tensor_to_cv2(fake[0])

            # Composite into original image
            original = cv2.imread(sample['path'])
            vertices = np.array(sample['vertices'], dtype=np.float32)
            result = composite_lp(original, fake_cv2, vertices)

            fname = os.path.basename(sample['path'])
            cv2.imwrite(os.path.join(output_dir, fname), result)

    print(f"De-identified {len(dataset)} images -> {output_dir}")


def main():
    parser = argparse.ArgumentParser(description='LPDi GAN Inference')
    parser.add_argument('--config', type=str, default='configs/default.yaml')
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--input_dir', type=str, required=True)
    parser.add_argument('--output_dir', type=str, default='./results')
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    inference(cfg, args.checkpoint, args.input_dir, args.output_dir)


if __name__ == '__main__':
    main()
