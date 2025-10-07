"""
Compute dataset statistics for verification.
"""

import json
import random
from pathlib import Path
import cv2
import numpy as np


def compute_statistics(project_root):
    """Compute comprehensive dataset statistics."""
    project_root = Path(project_root)

    stats = {
        'raw_images': {},
        'interim_images': {},
        'tiles': {},
        'grayscale_stats': {}
    }

    # Count raw images by source
    raw_dir = project_root / "data" / "raw"
    for source_dir in raw_dir.iterdir():
        if source_dir.is_dir():
            count = len(list(source_dir.rglob("*.png")))
            stats['raw_images'][source_dir.name] = count

    stats['raw_images']['total'] = sum(stats['raw_images'].values())

    # Count interim images
    interim_dir = project_root / "data" / "interim"
    for source_dir in interim_dir.iterdir():
        if source_dir.is_dir():
            count = len(list(source_dir.rglob("*.png")))
            stats['interim_images'][source_dir.name] = count

    stats['interim_images']['total'] = sum(stats['interim_images'].values())

    # Count tiles
    tiles_dir = project_root / "data" / "tiles"
    ok_tiles = list((tiles_dir / "ok").glob("*.png"))
    defect_tiles = list((tiles_dir / "defect").glob("*.png"))

    stats['tiles']['ok'] = len(ok_tiles)
    stats['tiles']['defect'] = len(defect_tiles)
    stats['tiles']['total'] = len(ok_tiles) + len(defect_tiles)

    # Sample grayscale statistics
    all_tiles = ok_tiles + defect_tiles
    sample_size = min(50, len(all_tiles))
    sample_tiles = random.sample(all_tiles, sample_size)

    means = []
    stds = []

    for tile_path in sample_tiles:
        img = cv2.imread(str(tile_path), cv2.IMREAD_GRAYSCALE)
        if img is not None:
            means.append(float(np.mean(img)))
            stds.append(float(np.std(img)))

    stats['grayscale_stats'] = {
        'sample_size': len(means),
        'mean_intensity': {
            'mean': float(np.mean(means)),
            'std': float(np.std(means)),
            'min': float(np.min(means)),
            'max': float(np.max(means))
        },
        'std_intensity': {
            'mean': float(np.mean(stds)),
            'std': float(np.std(stds)),
            'min': float(np.min(stds)),
            'max': float(np.max(stds))
        }
    }

    # Add split information if available
    splits_file = project_root / "reports" / "metrics" / "splits.json"
    if splits_file.exists():
        with open(splits_file) as f:
            split_data = json.load(f)

        stats['splits'] = {
            'train': len(split_data['splits']['train']),
            'val': len(split_data['splits']['val']),
            'test': len(split_data['splits']['test']),
            'train_sources': split_data['source_splits']['train'],
            'val_sources': split_data['source_splits']['val'],
            'test_sources': split_data['source_splits']['test']
        }

    return stats


if __name__ == "__main__":
    import sys

    # Get project root
    project_root = Path(__file__).parent.parent

    print("=" * 60)
    print("COMPUTING DATASET STATISTICS")
    print("=" * 60)

    # Set seed for reproducibility
    random.seed(42)
    np.random.seed(42)

    # Compute statistics
    stats = compute_statistics(project_root)

    # Save to JSON
    output_file = project_root / "reports" / "metrics" / "data_summary.json"
    output_file.parent.mkdir(parents=True, exist_ok=True)

    with open(output_file, 'w') as f:
        json.dump(stats, f, indent=2)

    print(f"\n✓ Statistics saved to {output_file}")

    # Print summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)

    print("\nRaw Images by Source:")
    for source, count in stats['raw_images'].items():
        if source != 'total':
            print(f"  {source}: {count}")
    print(f"  Total: {stats['raw_images']['total']}")

    print("\nInterim Images by Source:")
    for source, count in stats['interim_images'].items():
        if source != 'total':
            print(f"  {source}: {count}")
    print(f"  Total: {stats['interim_images']['total']}")

    print("\nTiles:")
    print(f"  OK: {stats['tiles']['ok']}")
    print(f"  Defect: {stats['tiles']['defect']}")
    print(f"  Total: {stats['tiles']['total']}")

    if 'splits' in stats:
        print("\nDataset Splits:")
        print(f"  Train: {stats['splits']['train']} tiles (sources: {stats['splits']['train_sources']})")
        print(f"  Val:   {stats['splits']['val']} tiles (sources: {stats['splits']['val_sources']})")
        print(f"  Test:  {stats['splits']['test']} tiles (sources: {stats['splits']['test_sources']})")

    gs = stats['grayscale_stats']
    print(f"\nGrayscale Statistics (n={gs['sample_size']} tiles):")
    print(f"  Mean intensity: {gs['mean_intensity']['mean']:.2f} ± {gs['mean_intensity']['std']:.2f}")
    print(f"    Range: [{gs['mean_intensity']['min']:.2f}, {gs['mean_intensity']['max']:.2f}]")
    print(f"  Std intensity: {gs['std_intensity']['mean']:.2f} ± {gs['std_intensity']['std']:.2f}")
    print(f"    Range: [{gs['std_intensity']['min']:.2f}, {gs['std_intensity']['max']:.2f}]")

    print("\n" + "=" * 60)
    print("STATISTICS COMPUTATION COMPLETE")
    print("=" * 60)
