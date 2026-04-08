import os
import random
import numpy as np
import cv2
import torch
from torch.utils.data import Dataset
from .lp_template import decode_lp_chars, render_lp_template, PROVINCES


class CCPDDataset(Dataset):
    """CCPD2019 dataset for LPDi GAN training.

    Parses CCPD filename annotations to produce:
    - x1: LP template (standard character images)
    - x2: Non-LP background (LP region masked black)
    - x3: LP style (pixel rows from original LP)
    - y: Real LP image (ground truth)
    """

    def __init__(self, root_dir, image_size=256, max_h_tilt=24, max_v_tilt=24,
                 filter_province=0, deterministic=False):
        """
        Args:
            root_dir: path to ccpd_base directory
            image_size: output size (square)
            max_h_tilt: max horizontal tilt angle to include
            max_v_tilt: max vertical tilt angle to include
            filter_province: province index to keep (0='wan')
        """
        self.root_dir = root_dir
        self.image_size = image_size
        self.deterministic = deterministic
        self.samples = []

        # Resolve province filter: string name → index
        if isinstance(filter_province, str):
            province_names = [p.lower() for p in ["wan", "hu", "jin", "yu", "ji", "jin2", "meng", "liao", "ji2", "hei",
                                                    "su", "zhe", "jing", "min", "gan", "lu", "yu2", "e", "xiang", "yue",
                                                    "gui", "qiong", "chuan", "gui2", "yun", "zang", "shan", "gan2", "qing", "ning", "xin"]]
            filter_province = province_names.index(filter_province.lower()) if filter_province.lower() in province_names else 0

        if not os.path.isdir(root_dir):
            print(f"Warning: data root {root_dir} not found. Using empty dataset.")
            return

        for fname in os.listdir(root_dir):
            if not fname.endswith('.jpg'):
                continue
            try:
                info = self._parse_filename(fname)
            except (ValueError, IndexError):
                continue

            # Filter by tilt angles
            if info['h_tilt'] > max_h_tilt or info['v_tilt'] > max_v_tilt:
                continue

            # Filter by province
            if info['lp_chars'][0] != filter_province:
                continue

            self.samples.append({
                'path': os.path.join(root_dir, fname),
                **info,
            })

        print(f"Loaded {len(self.samples)} samples from {root_dir}")

    def _parse_filename(self, fname):
        """Parse CCPD filename format:
        <area>-<tilt>-<bbox>-<vertices>-<lp_number>-<brightness>-<blur>.jpg
        """
        parts = fname.replace('.jpg', '').split('-')

        # Tilt angles (CCPD uses 90 as baseline, actual tilt = |angle - 90|)
        tilt = parts[1].split('_')
        h_tilt, v_tilt = abs(int(tilt[0]) - 90), abs(int(tilt[1]) - 90)

        # Four vertices (x&y format)
        verts_str = parts[3].split('_')
        vertices = []
        for v in verts_str:
            xy = v.split('&')
            vertices.append((int(xy[0]), int(xy[1])))

        # LP characters (7 indices)
        lp_str = parts[4].split('_')
        lp_chars = [int(c) for c in lp_str]

        return {
            'h_tilt': h_tilt,
            'v_tilt': v_tilt,
            'vertices': vertices,
            'lp_chars': lp_chars,
        }

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        img = cv2.imread(sample['path'])
        if img is None:
            raise RuntimeError(f"Failed to load {sample['path']}")

        h, w = img.shape[:2]
        vertices = np.array(sample['vertices'], dtype=np.float32)

        # 1. Extract real LP region (y) using perspective transform
        y = self._extract_lp(img, vertices)

        # 2. Create LP template (x1)
        chars = decode_lp_chars(sample['lp_chars'])
        x1 = render_lp_template(chars, self.image_size)

        # 3. Create masked background (x2)
        x2 = self._create_masked_background(img, vertices)

        # 4. Extract LP style (x3)
        x3 = self._extract_lp_style(img, vertices)

        # Convert to tensors and normalize to [-1, 1]
        x1 = self._to_tensor(x1)
        x2 = self._to_tensor(x2)
        x3 = self._to_tensor(x3)
        y = self._to_tensor(y)

        return x1, x2, x3, y

    def _extract_lp(self, img, vertices):
        """Extract LP region via perspective transform, resize to image_size."""
        s = self.image_size
        dst = np.array([[0, 0], [s, 0], [s, s], [0, s]], dtype=np.float32)
        M = cv2.getPerspectiveTransform(vertices, dst)
        lp = cv2.warpPerspective(img, M, (s, s))
        return lp

    def _create_masked_background(self, img, vertices):
        """Black out the LP region in the original image."""
        masked = img.copy()
        pts = vertices.astype(np.int32).reshape((-1, 1, 2))
        cv2.fillPoly(masked, [pts], (0, 0, 0))
        masked = cv2.resize(masked, (self.image_size, self.image_size))
        return masked

    def _extract_lp_style(self, img, vertices):
        """Extract pixel rows from original LP as style reference."""
        s = self.image_size
        dst = np.array([[0, 0], [s, 0], [s, s], [0, s]], dtype=np.float32)
        M = cv2.getPerspectiveTransform(vertices, dst)
        lp_crop = cv2.warpPerspective(img, M, (s, s))

        h = lp_crop.shape[0]
        num_rows = max(1, h // 5)
        if self.deterministic:
            # Evenly spaced rows for reproducible evaluation
            row_indices = np.linspace(0, h - 1, num_rows, dtype=int).tolist()
        else:
            row_indices = sorted(random.sample(range(h), num_rows))
        selected_rows = lp_crop[row_indices]  # (num_rows, s, 3)

        # Resize selected rows to fill (s, s, 3)
        style = cv2.resize(selected_rows, (s, s), interpolation=cv2.INTER_LINEAR)
        return style

    def _to_tensor(self, img):
        """Convert BGR numpy image to normalized tensor [-1, 1]."""
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = img.astype(np.float32) / 255.0
        img = (img - 0.5) / 0.5  # normalize to [-1, 1]
        img = np.transpose(img, (2, 0, 1))  # HWC -> CHW
        return torch.from_numpy(img)
