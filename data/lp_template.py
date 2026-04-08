import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont
import os

# CCPD character mappings
PROVINCES = [
    "皖", "沪", "津", "渝", "冀", "晋", "蒙", "辽", "吉", "黑",
    "苏", "浙", "京", "闽", "赣", "鲁", "豫", "鄂", "湘", "粤",
    "桂", "琼", "川", "贵", "云", "藏", "陕", "甘", "青", "宁", "新",
]

LETTERS = [
    "A", "B", "C", "D", "E", "F", "G", "H", "J", "K",
    "L", "M", "N", "P", "Q", "R", "S", "T", "U", "V",
    "W", "X", "Y", "Z",
]

ADS = [
    "A", "B", "C", "D", "E", "F", "G", "H", "J", "K",
    "L", "M", "N", "P", "Q", "R", "S", "T", "U", "V",
    "W", "X", "Y", "Z",
    "0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
]


def decode_lp_chars(lp_indices):
    """Decode CCPD LP character indices to characters.

    Args:
        lp_indices: list of 7 integers from CCPD filename
    Returns:
        list of 7 character strings
    """
    chars = []
    chars.append(PROVINCES[lp_indices[0]])
    chars.append(LETTERS[lp_indices[1]])
    for idx in lp_indices[2:]:
        chars.append(ADS[idx])
    return chars


def _get_font(size=60):
    """Get a font that supports Chinese characters."""
    # Try common Chinese font paths
    font_paths = [
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
        "/System/Library/Fonts/PingFang.ttc",  # macOS
        "C:/Windows/Fonts/msyh.ttc",  # Windows
    ]
    for path in font_paths:
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    # Fallback to default (won't support Chinese but won't crash)
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except (IOError, OSError):
        return ImageFont.load_default()


def render_lp_template(lp_chars, size=256):
    """Render a standard LP template image with the given characters.

    Uses PIL for proper Chinese character rendering.

    Args:
        lp_chars: list of 7 character strings
        size: output image size (square)
    Returns:
        numpy array (size, size, 3) BGR
    """
    # Standard LP aspect ratio ~3.14:1 (440mm x 140mm)
    lp_w, lp_h = 440, 140
    # Blue background (RGB for PIL)
    img = Image.new('RGB', (lp_w, lp_h), (0, 89, 168))
    draw = ImageDraw.Draw(img)

    font = _get_font(80)
    small_font = _get_font(60)

    # Character positions (approximate standard layout)
    x_positions = [15, 60, 125, 170, 220, 270, 320]
    y_pos = 15

    for i, (char, x_pos) in enumerate(zip(lp_chars, x_positions)):
        # Draw separator dot after 2nd character
        if i == 2:
            draw.ellipse([103, 60, 117, 74], fill=(255, 255, 255))

        # Use larger font for province character
        f = font if i == 0 else small_font
        draw.text((x_pos, y_pos), char, fill=(255, 255, 255), font=f)

    # Convert PIL (RGB) to numpy BGR for consistency with OpenCV pipeline
    img_np = np.array(img)
    img_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
    template = cv2.resize(img_bgr, (size, size), interpolation=cv2.INTER_LINEAR)
    return template


def generate_random_lp_chars():
    """Generate random LP characters (province='wan' + 6 random chars)."""
    chars = [PROVINCES[0]]  # "wan" = index 0
    chars.append(LETTERS[np.random.randint(0, len(LETTERS))])
    for _ in range(5):
        chars.append(ADS[np.random.randint(0, len(ADS))])
    return chars


def generate_random_template(size=256):
    """Generate a random LP template image."""
    chars = generate_random_lp_chars()
    return render_lp_template(chars, size)
