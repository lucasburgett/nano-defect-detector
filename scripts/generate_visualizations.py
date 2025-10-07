"""
Generate sanity check visualizations for data verification.
"""

import random
from pathlib import Path
import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec


def create_raw_vs_clean_comparison(project_root, n_samples=3):
    """Create comparison figure showing raw vs cleaned images."""
    project_root = Path(project_root)
    raw_dir = project_root / "data" / "raw"
    interim_dir = project_root / "data" / "interim"

    # Find matching pairs
    raw_images = list(raw_dir.rglob("*.png"))
    random.seed(42)
    random.shuffle(raw_images)

    fig, axes = plt.subplots(2, n_samples, figsize=(15, 8))
    fig.suptitle('Raw vs Cleaned Images', fontsize=16, fontweight='bold')

    for i, raw_path in enumerate(raw_images[:n_samples]):
        # Find corresponding interim image
        relative_path = raw_path.relative_to(raw_dir)
        interim_path = interim_dir / relative_path

        if not interim_path.exists():
            continue

        # Load images
        raw_img = cv2.imread(str(raw_path), cv2.IMREAD_GRAYSCALE)
        clean_img = cv2.imread(str(interim_path), cv2.IMREAD_GRAYSCALE)

        # Plot raw
        axes[0, i].imshow(raw_img, cmap='gray')
        axes[0, i].set_title(f'Raw: {raw_path.stem}', fontsize=10)
        axes[0, i].axis('off')

        # Plot cleaned
        axes[1, i].imshow(clean_img, cmap='gray')
        axes[1, i].set_title(f'Cleaned: {interim_path.stem}', fontsize=10)
        axes[1, i].axis('off')

    # Add row labels
    axes[0, 0].set_ylabel('Raw\n(with scale bar)', fontsize=12, fontweight='bold')
    axes[1, 0].set_ylabel('Cleaned\n(scale bar cropped)', fontsize=12, fontweight='bold')

    plt.tight_layout()

    # Save
    output_path = project_root / "reports" / "figures" / "clean_vs_raw_examples.png"
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()

    print(f"✓ Saved raw vs clean comparison to {output_path}")
    return output_path


def create_tile_montage(project_root, grid_size=5):
    """Create montage of random tiles."""
    project_root = Path(project_root)
    tiles_dir = project_root / "data" / "tiles"

    # Get sample tiles
    ok_tiles = list((tiles_dir / "ok").glob("*.png"))
    defect_tiles = list((tiles_dir / "defect").glob("*.png"))

    random.seed(42)
    n_samples = grid_size * grid_size

    # Mix OK and defect tiles
    n_ok = min(len(ok_tiles), n_samples // 2)
    n_defect = min(len(defect_tiles), n_samples - n_ok)

    selected_tiles = (
        random.sample(ok_tiles, n_ok) +
        random.sample(defect_tiles, n_defect)
    )
    random.shuffle(selected_tiles)

    # Create figure
    fig = plt.figure(figsize=(15, 15))
    fig.suptitle(f'{grid_size}×{grid_size} Tile Montage (512×512 tiles)',
                 fontsize=16, fontweight='bold')

    gs = GridSpec(grid_size, grid_size, figure=fig, hspace=0.05, wspace=0.05)

    for idx, tile_path in enumerate(selected_tiles):
        if idx >= grid_size * grid_size:
            break

        row = idx // grid_size
        col = idx % grid_size

        # Load tile
        img = cv2.imread(str(tile_path), cv2.IMREAD_GRAYSCALE)

        # Determine class
        cls = 'OK' if 'ok' in str(tile_path) else 'Defect'
        color = 'green' if cls == 'OK' else 'red'

        # Plot
        ax = fig.add_subplot(gs[row, col])
        ax.imshow(img, cmap='gray')
        ax.set_title(cls, fontsize=8, color=color, fontweight='bold')
        ax.axis('off')

    plt.tight_layout()

    # Save
    output_path = project_root / "reports" / "figures" / "tile_montage_5x5.png"
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()

    print(f"✓ Saved tile montage to {output_path}")
    return output_path


def verify_sample_tiles_exists(project_root):
    """Check if sample_tiles.png exists from data pipeline."""
    project_root = Path(project_root)
    sample_tiles_path = project_root / "reports" / "figures" / "sample_tiles.png"

    if sample_tiles_path.exists():
        print(f"✓ sample_tiles.png already exists at {sample_tiles_path}")
        return True
    else:
        print(f"✗ sample_tiles.png not found at {sample_tiles_path}")
        return False


if __name__ == "__main__":
    import sys

    # Get project root
    project_root = Path(__file__).parent.parent

    print("=" * 60)
    print("GENERATING SANITY VISUALIZATIONS")
    print("=" * 60)

    # Check if sample_tiles.png exists
    print("\n1. Checking for sample_tiles.png from data pipeline...")
    verify_sample_tiles_exists(project_root)

    # Generate raw vs clean comparison
    print("\n2. Generating raw vs clean comparison...")
    create_raw_vs_clean_comparison(project_root, n_samples=3)

    # Generate tile montage
    print("\n3. Generating 5×5 tile montage...")
    create_tile_montage(project_root, grid_size=5)

    print("\n" + "=" * 60)
    print("VISUALIZATION GENERATION COMPLETE")
    print("=" * 60)
