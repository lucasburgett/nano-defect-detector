"""
Data loading, cleaning, tiling, and augmentation utilities.
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple
import cv2
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt

from src.utils import set_global_seed, print_banner


def crop_scale_bar(image, bar_fraction=0.12):
    """
    Crop scale bar from the bottom of the image.

    Args:
        image: Input image (H, W) or (H, W, C)
        bar_fraction: Fraction of image height to crop from bottom

    Returns:
        cropped: Image with scale bar removed
    """
    h = image.shape[0]
    crop_height = int(h * (1 - bar_fraction))
    return image[:crop_height, :]


def normalize_image(image):
    """
    Normalize image intensity to [0, 255].

    Args:
        image: Input image (H, W), any dtype

    Returns:
        normalized: uint8 image in [0, 255]
    """
    img_float = image.astype(np.float32)
    img_norm = (img_float - img_float.min()) / (img_float.max() - img_float.min() + 1e-8)
    return (img_norm * 255).astype(np.uint8)


def denoise_image(image, method='median', kernel_size=3):
    """
    Apply denoising to image.

    Args:
        image: Input image (H, W), uint8
        method: 'median' or 'bilateral'
        kernel_size: Kernel size for median filter

    Returns:
        denoised: Denoised image
    """
    if method == 'median':
        return cv2.medianBlur(image, kernel_size)
    elif method == 'bilateral':
        return cv2.bilateralFilter(image, 9, 75, 75)
    else:
        return image


def process_image(image_path, output_dir, crop_bar=True, denoise=True):
    """
    Process a single image: load, crop, grayscale, normalize, denoise.

    Args:
        image_path: Path to input image
        output_dir: Directory to save processed image
        crop_bar: Whether to crop scale bar
        denoise: Whether to apply denoising

    Returns:
        success: True if processing succeeded
    """
    try:
        # Load image
        img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            print(f"  ✗ Failed to load {image_path}")
            return False

        # Crop scale bar
        if crop_bar:
            img = crop_scale_bar(img)

        # Normalize
        img = normalize_image(img)

        # Denoise
        if denoise:
            img = denoise_image(img, method='median', kernel_size=3)

        # Save
        output_path = Path(output_dir) / Path(image_path).name
        output_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(output_path), img)

        return True

    except Exception as e:
        print(f"  ✗ Error processing {image_path}: {e}")
        return False


def clean_dataset(raw_dir, interim_dir, crop_bar=True, denoise=True):
    """
    Clean all images in the raw dataset.

    Args:
        raw_dir: Directory with raw images
        interim_dir: Directory to save cleaned images
        crop_bar: Whether to crop scale bars
        denoise: Whether to apply denoising

    Returns:
        stats: Dictionary with processing statistics
    """
    raw_path = Path(raw_dir)
    interim_path = Path(interim_dir)

    # Find all image files
    image_files = []
    for ext in ['*.png', '*.jpg', '*.jpeg', '*.tif', '*.tiff']:
        image_files.extend(raw_path.rglob(ext))

    print(f"Found {len(image_files)} images in {raw_dir}")

    # Process each image
    stats = {'total': len(image_files), 'success': 0, 'failed': 0, 'by_source': {}}

    for img_path in tqdm(image_files, desc="Cleaning images"):
        # Determine source from path
        relative_path = img_path.relative_to(raw_path)
        source = relative_path.parts[0] if len(relative_path.parts) > 1 else 'unknown'

        # Create output directory maintaining structure
        output_dir = interim_path / relative_path.parent

        # Process
        success = process_image(img_path, output_dir, crop_bar, denoise)

        if success:
            stats['success'] += 1
            stats['by_source'][source] = stats['by_source'].get(source, 0) + 1
        else:
            stats['failed'] += 1

    return stats


def tile_image(image, tile_size=512, stride=256):
    """
    Split image into overlapping tiles.

    Args:
        image: Input image (H, W) or (H, W, C)
        tile_size: Size of square tiles
        stride: Step size between tiles (stride < tile_size gives overlap)

    Returns:
        tiles: List of (tile_array, x_offset, y_offset) tuples
    """
    h, w = image.shape[:2]
    tiles = []

    for y in range(0, h - tile_size + 1, stride):
        for x in range(0, w - tile_size + 1, stride):
            tile = image[y:y + tile_size, x:x + tile_size]
            tiles.append((tile, x, y))

    return tiles


def tile_dataset(interim_dir, tiles_dir, labels_dir, tile_size=512, stride=256):
    """
    Tile all images in the interim dataset.

    Args:
        interim_dir: Directory with cleaned images
        tiles_dir: Directory to save tiles
        labels_dir: Directory with label masks (if available)
        tile_size: Size of square tiles
        stride: Step size between tiles

    Returns:
        metadata: List of dicts with tile information
    """
    interim_path = Path(interim_dir)
    tiles_path = Path(tiles_dir)
    labels_path = Path(labels_dir)

    # Find all images
    image_files = []
    for ext in ['*.png', '*.jpg', '*.jpeg']:
        image_files.extend(interim_path.rglob(ext))

    print(f"\nTiling {len(image_files)} images...")
    print(f"  Tile size: {tile_size}x{tile_size}")
    print(f"  Stride: {stride} (overlap: {tile_size - stride}px)")

    metadata = []
    tile_count = 0

    for img_path in tqdm(image_files, desc="Tiling images"):
        # Load image
        img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue

        # Determine source and class
        relative_path = img_path.relative_to(interim_path)
        source = relative_path.parts[0] if len(relative_path.parts) > 1 else 'unknown'
        # Check if in ok or defect subfolder
        class_label = relative_path.parts[1] if len(relative_path.parts) > 1 else 'ok'

        # Check for corresponding mask
        mask_path = None
        if labels_path.exists():
            # Look for mask with same name
            possible_mask = labels_path / source / f"{img_path.stem}_mask.png"
            if possible_mask.exists():
                mask_path = possible_mask

        # Load mask if available
        mask = None
        if mask_path and mask_path.exists():
            mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

        # Generate tiles
        tiles = tile_image(img, tile_size, stride)

        # Save tiles
        for idx, (tile, x, y) in enumerate(tiles):
            # Create tile filename
            tile_name = f"{img_path.stem}_tile_{idx:04d}.png"

            # Determine output directory
            output_dir = tiles_path / class_label
            output_dir.mkdir(parents=True, exist_ok=True)

            # Save tile
            tile_path = output_dir / tile_name
            cv2.imwrite(str(tile_path), tile)

            # Save mask tile if available
            mask_tile = None
            if mask is not None:
                mask_tile = mask[y:y + tile_size, x:x + tile_size]
                mask_dir = tiles_path.parent / "labels" / class_label
                mask_dir.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(mask_dir / tile_name), mask_tile)

            # Record metadata
            metadata.append({
                'tile_id': tile_count,
                'tile_path': str(tile_path.relative_to(tiles_path.parent)),
                'source_image': str(img_path.relative_to(interim_path)),
                'source': source,
                'class': class_label,
                'x_offset': int(x),
                'y_offset': int(y),
                'tile_size': tile_size,
                'has_mask': mask is not None
            })

            tile_count += 1

    print(f"\n  ✓ Created {tile_count} tiles")
    return metadata


def split_dataset(metadata, test_fraction=0.15, val_fraction=0.15, seed=42):
    """
    Split tiles by source (not random) into train/val/test sets.

    Args:
        metadata: List of tile metadata dicts
        test_fraction: Fraction of sources for test set
        val_fraction: Fraction of sources for validation set
        seed: Random seed

    Returns:
        splits: Dict with 'train', 'val', 'test' keys containing tile IDs
    """
    set_global_seed(seed)

    # Group tiles by source
    sources = {}
    for tile in metadata:
        source = tile['source']
        if source not in sources:
            sources[source] = []
        sources[source].append(tile['tile_id'])

    # Split sources
    source_names = list(sources.keys())
    np.random.shuffle(source_names)

    n_sources = len(source_names)
    n_test = max(1, int(n_sources * test_fraction))
    n_val = max(1, int(n_sources * val_fraction))

    test_sources = source_names[:n_test]
    val_sources = source_names[n_test:n_test + n_val]
    train_sources = source_names[n_test + n_val:]

    # Assign tiles
    splits = {'train': [], 'val': [], 'test': []}

    for tile in metadata:
        source = tile['source']
        if source in train_sources:
            splits['train'].append(tile['tile_id'])
        elif source in val_sources:
            splits['val'].append(tile['tile_id'])
        else:
            splits['test'].append(tile['tile_id'])

    return splits, {'train': train_sources, 'val': val_sources, 'test': test_sources}


def generate_annotation_summary(metadata, output_path):
    """
    Generate CSV summary of annotations.

    Args:
        metadata: List of tile metadata dicts
        output_path: Path to save CSV
    """
    import csv

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Count by class and source
    summary = {}
    for tile in metadata:
        source = tile['source']
        cls = tile['class']
        key = f"{source}_{cls}"

        if key not in summary:
            summary[key] = {'source': source, 'class': cls, 'count': 0, 'has_mask': 0}

        summary[key]['count'] += 1
        if tile['has_mask']:
            summary[key]['has_mask'] += 1

    # Write CSV
    with open(output_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['source', 'class', 'count', 'has_mask'])
        writer.writeheader()
        for row in summary.values():
            writer.writerow(row)

    print(f"  ✓ Saved annotation summary to {output_path}")


def visualize_samples(tiles_dir, metadata, splits, output_path, n_samples=6):
    """
    Visualize sample tiles from each split.

    Args:
        tiles_dir: Directory with tiles
        metadata: List of tile metadata dicts
        splits: Dict with train/val/test splits
        output_path: Path to save figure
        n_samples: Number of samples per split
    """
    tiles_path = Path(tiles_dir)
    output_path = Path(output_path)

    # Select random samples from each split
    set_global_seed(42)
    samples = {}
    for split_name in ['train', 'val', 'test']:
        tile_ids = splits[split_name][:n_samples]
        samples[split_name] = [metadata[tid] for tid in tile_ids]

    # Create figure
    fig, axes = plt.subplots(3, n_samples, figsize=(15, 7))
    fig.suptitle('Sample Tiles from Dataset Splits', fontsize=14, fontweight='bold')

    for row, split_name in enumerate(['train', 'val', 'test']):
        for col, tile_info in enumerate(samples[split_name]):
            # Load tile
            tile_path = tiles_path.parent / tile_info['tile_path']
            img = cv2.imread(str(tile_path), cv2.IMREAD_GRAYSCALE)

            # Plot
            ax = axes[row, col]
            ax.imshow(img, cmap='gray')
            ax.axis('off')

            # Title on first column
            if col == 0:
                ax.set_ylabel(split_name.upper(), fontsize=12, fontweight='bold')

            # Add class label
            cls = tile_info['class']
            color = 'red' if cls == 'defect' else 'green'
            ax.set_title(f"{cls}", fontsize=9, color=color)

    plt.tight_layout()

    # Save
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()

    print(f"  ✓ Saved sample visualization to {output_path}")


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(description="Data cleaning and tiling pipeline")
    parser.add_argument('--stage', choices=['clean', 'tile', 'all'], default='all',
                        help='Which stage to run')
    parser.add_argument('--tile-size', type=int, default=512,
                        help='Tile size (default: 512)')
    parser.add_argument('--stride', type=int, default=256,
                        help='Stride for tiling (default: 256)')
    parser.add_argument('--crop-bar', action='store_true', default=True,
                        help='Crop scale bars (default: True)')
    parser.add_argument('--denoise', action='store_true', default=True,
                        help='Apply denoising (default: True)')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed (default: 42)')

    args = parser.parse_args()

    # Set seed
    set_global_seed(args.seed)

    # Get paths
    project_root = Path(__file__).parent.parent
    raw_dir = project_root / "data" / "raw"
    interim_dir = project_root / "data" / "interim"
    tiles_dir = project_root / "data" / "tiles"
    labels_dir = project_root / "data" / "labels"
    reports_dir = project_root / "reports"

    # Stage 1: Clean
    if args.stage in ['clean', 'all']:
        print_banner("STAGE 1: DATA CLEANING")
        stats = clean_dataset(raw_dir, interim_dir, args.crop_bar, args.denoise)

        print("\nCleaning Summary:")
        print(f"  Total images: {stats['total']}")
        print(f"  Successfully processed: {stats['success']}")
        print(f"  Failed: {stats['failed']}")
        print("\n  By source:")
        for source, count in stats['by_source'].items():
            print(f"    - {source}: {count} images")

    # Stage 2: Tile
    if args.stage in ['tile', 'all']:
        print_banner("STAGE 2: TILING")
        metadata = tile_dataset(interim_dir, tiles_dir, labels_dir,
                                args.tile_size, args.stride)

        # Save tile metadata
        tiles_json = reports_dir / "metrics" / "tiles.json"
        tiles_json.parent.mkdir(parents=True, exist_ok=True)
        with open(tiles_json, 'w') as f:
            json.dump(metadata, f, indent=2)
        print(f"  ✓ Saved tile metadata to {tiles_json}")

        # Create splits
        print_banner("STAGE 3: DATASET SPLITTING")
        splits, source_splits = split_dataset(metadata, seed=args.seed)

        print(f"Split by source (prevents leakage):")
        print(f"  Train sources: {source_splits['train']}")
        print(f"  Val sources:   {source_splits['val']}")
        print(f"  Test sources:  {source_splits['test']}")
        print(f"\nTile counts:")
        print(f"  Train: {len(splits['train'])} tiles")
        print(f"  Val:   {len(splits['val'])} tiles")
        print(f"  Test:  {len(splits['test'])} tiles")

        # Save splits
        splits_json = reports_dir / "metrics" / "splits.json"
        with open(splits_json, 'w') as f:
            json.dump({
                'splits': splits,
                'source_splits': source_splits,
                'tile_size': args.tile_size,
                'stride': args.stride,
                'seed': args.seed
            }, f, indent=2)
        print(f"  ✓ Saved splits to {splits_json}")

        # Generate annotation summary
        print_banner("STAGE 4: ANNOTATION SUMMARY")
        summary_csv = reports_dir / "metrics" / "annotation_summary.csv"
        generate_annotation_summary(metadata, summary_csv)

        # Visualize samples
        print_banner("STAGE 5: SAMPLE VISUALIZATION")
        samples_fig = reports_dir / "figures" / "sample_tiles.png"
        visualize_samples(tiles_dir, metadata, splits, samples_fig)

        # Print final stats
        print_banner("DATA PIPELINE COMPLETE")
        print(f"Total tiles created: {len(metadata)}")
        print(f"  - OK tiles: {sum(1 for t in metadata if t['class'] == 'ok')}")
        print(f"  - Defect tiles: {sum(1 for t in metadata if t['class'] == 'defect')}")
        print(f"  - With masks: {sum(1 for t in metadata if t['has_mask'])}")
        print(f"\nOutputs:")
        print(f"  - Cleaned images: {interim_dir}")
        print(f"  - Tiles: {tiles_dir}")
        print(f"  - Metadata: {tiles_json}")
        print(f"  - Splits: {splits_json}")
        print(f"  - Summary: {summary_csv}")
        print(f"  - Samples: {samples_fig}")


if __name__ == "__main__":
    main()
