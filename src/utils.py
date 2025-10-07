"""
Utility functions for seeding, visualization, and timing.
"""

import random
import numpy as np
import torch
import cv2
import time
from pathlib import Path
import matplotlib.pyplot as plt


def set_global_seed(seed=42):
    """
    Set random seed for reproducibility across all libraries.

    Args:
        seed: Random seed value
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # Make CUDA deterministic (may impact performance)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def overlay_heatmap(image, heatmap, alpha=0.4, colormap=cv2.COLORMAP_JET):
    """
    Overlay a heatmap on an image.

    Args:
        image: Input image (H, W) or (H, W, 3), uint8
        heatmap: Heatmap (H, W), float32 in [0, 1]
        alpha: Opacity of heatmap overlay (0=transparent, 1=opaque)
        colormap: OpenCV colormap to apply

    Returns:
        overlay: RGB image with heatmap overlay (H, W, 3), uint8
    """
    # Ensure image is RGB
    if len(image.shape) == 2:
        image_rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    else:
        image_rgb = image.copy()

    # Normalize heatmap to 0-255
    heatmap_norm = (heatmap * 255).astype(np.uint8)

    # Apply colormap
    heatmap_color = cv2.applyColorMap(heatmap_norm, colormap)

    # Blend
    overlay = cv2.addWeighted(image_rgb, 1 - alpha, heatmap_color, alpha, 0)

    return overlay


def time_function(func):
    """
    Decorator to time function execution.

    Usage:
        @time_function
        def my_function():
            ...
    """
    def wrapper(*args, **kwargs):
        start = time.time()
        result = func(*args, **kwargs)
        elapsed = time.time() - start
        print(f"  ⏱ {func.__name__} took {elapsed:.3f}s")
        return result
    return wrapper


def save_figure(fig, output_path, dpi=150, bbox_inches='tight'):
    """
    Save matplotlib figure with consistent settings.

    Args:
        fig: Matplotlib figure object
        output_path: Output file path
        dpi: Resolution
        bbox_inches: Bounding box setting
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi, bbox_inches=bbox_inches)
    plt.close(fig)
    print(f"  ✓ Saved figure to {output_path}")


def get_device():
    """
    Get the best available PyTorch device.

    Returns:
        device: torch.device (cuda, mps, or cpu)
    """
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif torch.backends.mps.is_available():
        return torch.device("mps")
    else:
        return torch.device("cpu")


def print_banner(title, width=60):
    """Print a formatted banner."""
    print("\n" + "=" * width)
    print(title.center(width))
    print("=" * width + "\n")
