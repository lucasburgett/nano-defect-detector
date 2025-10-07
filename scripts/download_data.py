"""
Download or generate mock SEM/TEM datasets for defect detection.

Since we cannot download actual datasets in this environment, we generate
realistic mock SEM/TEM images with synthetic defects for development.
"""

import os
import sys
import numpy as np
from pathlib import Path
import cv2

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


def generate_sem_texture(height, width, seed):
    """Generate realistic SEM-like texture using Perlin-like noise."""
    np.random.seed(seed)

    # Base noise
    noise = np.random.randn(height // 8, width // 8)

    # Upsample with smoothing to create texture
    texture = cv2.resize(noise, (width, height), interpolation=cv2.INTER_CUBIC)

    # Add multiple scales of noise
    for scale in [4, 16, 32]:
        h_scaled = height // scale
        w_scaled = width // scale
        if h_scaled > 0 and w_scaled > 0:
            noise_scale = np.random.randn(h_scaled, w_scaled)
            noise_scale = cv2.resize(noise_scale, (width, height), interpolation=cv2.INTER_CUBIC)
            texture += noise_scale * 0.3

    # Normalize to 0-255
    texture = (texture - texture.min()) / (texture.max() - texture.min()) * 255
    texture = texture.astype(np.uint8)

    # Add grain structure
    grain = cv2.GaussianBlur(texture, (3, 3), 0.5)

    return grain


def add_scale_bar(image, bar_height=80):
    """Add a mock scale bar at the bottom of the image."""
    h, w = image.shape[:2]

    # Create dark bar region
    image[-bar_height:, :] = np.random.randint(20, 40, (bar_height, w), dtype=np.uint8)

    # Add scale bar line
    bar_length = w // 4
    bar_x_start = w // 10
    bar_y = h - bar_height // 2
    cv2.line(image, (bar_x_start, bar_y), (bar_x_start + bar_length, bar_y), 255, 3)

    # Add tick marks
    cv2.line(image, (bar_x_start, bar_y - 5), (bar_x_start, bar_y + 5), 255, 2)
    cv2.line(image, (bar_x_start + bar_length, bar_y - 5), (bar_x_start + bar_length, bar_y + 5), 255, 2)

    # Add text (simplified)
    cv2.putText(image, "100 nm", (bar_x_start, bar_y + 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, 255, 1)

    return image


def add_defect(image, defect_type="scratch", seed=None):
    """Add synthetic defect to the image."""
    if seed is not None:
        np.random.seed(seed)

    h, w = image.shape[:2]
    defect_mask = np.zeros((h, w), dtype=np.uint8)

    if defect_type == "scratch":
        # Add scratch/line defect
        x1, y1 = np.random.randint(0, w), np.random.randint(0, h // 2)
        x2, y2 = np.random.randint(0, w), np.random.randint(h // 2, h - 100)
        thickness = np.random.randint(2, 6)
        cv2.line(image, (x1, y1), (x2, y2), 0, thickness)
        cv2.line(defect_mask, (x1, y1), (x2, y2), 255, thickness + 2)

    elif defect_type == "particle":
        # Add particle defect
        n_particles = np.random.randint(2, 5)
        for _ in range(n_particles):
            cx, cy = np.random.randint(50, w - 50), np.random.randint(50, h - 150)
            radius = np.random.randint(10, 30)
            cv2.circle(image, (cx, cy), radius, 200, -1)
            cv2.circle(defect_mask, (cx, cy), radius + 3, 255, -1)

    elif defect_type == "crack":
        # Add crack pattern
        points = []
        x, y = np.random.randint(0, w), np.random.randint(0, h // 3)
        points.append([x, y])

        for _ in range(8):
            x += np.random.randint(-50, 50)
            y += np.random.randint(30, 80)
            x = np.clip(x, 0, w - 1)
            y = np.clip(y, 0, h - 100)
            points.append([x, y])

        points = np.array(points, dtype=np.int32)
        cv2.polylines(image, [points], False, 30, 2)
        cv2.polylines(defect_mask, [points], False, 255, 4)

    return image, defect_mask


def generate_mock_dataset(output_dir, n_ok=40, n_defect=30, image_size=(2048, 2048)):
    """Generate mock SEM/TEM dataset with OK and defect samples."""
    output_path = Path(output_dir)

    # Create subdirectories
    nanosem_ok = output_path / "NanoSEM" / "ok"
    nanosem_defect = output_path / "NanoSEM" / "defect"
    nanoparticle_ok = output_path / "NanoParticleSEM" / "ok"
    nanoparticle_defect = output_path / "NanoParticleSEM" / "defect"

    for path in [nanosem_ok, nanosem_defect, nanoparticle_ok, nanoparticle_defect]:
        path.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("GENERATING MOCK SEM/TEM DATASET")
    print("=" * 60)

    # Generate NanoSEM OK images
    print(f"\nGenerating NanoSEM OK images...")
    for i in range(n_ok // 2):
        img = generate_sem_texture(image_size[0], image_size[1], seed=1000 + i)
        img = add_scale_bar(img)
        cv2.imwrite(str(nanosem_ok / f"nanosem_ok_{i:04d}.png"), img)
    print(f"  ✓ Created {n_ok // 2} OK images in {nanosem_ok}")

    # Generate NanoSEM defect images
    print(f"\nGenerating NanoSEM defect images...")
    defect_types = ["scratch", "particle", "crack"]
    labels_dir = output_path.parent / "labels" / "NanoSEM"
    labels_dir.mkdir(parents=True, exist_ok=True)

    for i in range(n_defect // 2):
        img = generate_sem_texture(image_size[0], image_size[1], seed=2000 + i)
        defect_type = defect_types[i % len(defect_types)]
        img, mask = add_defect(img, defect_type, seed=2000 + i)
        img = add_scale_bar(img)

        cv2.imwrite(str(nanosem_defect / f"nanosem_defect_{i:04d}.png"), img)
        cv2.imwrite(str(labels_dir / f"nanosem_defect_{i:04d}_mask.png"), mask)
    print(f"  ✓ Created {n_defect // 2} defect images in {nanosem_defect}")
    print(f"  ✓ Created {n_defect // 2} label masks in {labels_dir}")

    # Generate NanoParticleSEM OK images
    print(f"\nGenerating NanoParticleSEM OK images...")
    for i in range(n_ok // 2):
        img = generate_sem_texture(image_size[0], image_size[1], seed=3000 + i)
        # Add some particles (normal structure)
        for _ in range(np.random.randint(5, 10)):
            cx = np.random.randint(100, image_size[1] - 100)
            cy = np.random.randint(100, image_size[0] - 150)
            radius = np.random.randint(15, 35)
            intensity = np.random.randint(180, 220)
            cv2.circle(img, (cx, cy), radius, int(intensity), -1)

        img = add_scale_bar(img)
        cv2.imwrite(str(nanoparticle_ok / f"nanopart_ok_{i:04d}.png"), img)
    print(f"  ✓ Created {n_ok // 2} OK images in {nanoparticle_ok}")

    # Generate NanoParticleSEM defect images
    print(f"\nGenerating NanoParticleSEM defect images...")
    labels_dir = output_path.parent / "labels" / "NanoParticleSEM"
    labels_dir.mkdir(parents=True, exist_ok=True)

    for i in range(n_defect // 2):
        img = generate_sem_texture(image_size[0], image_size[1], seed=4000 + i)
        # Add normal particles
        for _ in range(np.random.randint(5, 10)):
            cx = np.random.randint(100, image_size[1] - 100)
            cy = np.random.randint(100, image_size[0] - 150)
            radius = np.random.randint(15, 35)
            intensity = np.random.randint(180, 220)
            cv2.circle(img, (cx, cy), radius, int(intensity), -1)

        # Add defect
        defect_type = defect_types[i % len(defect_types)]
        img, mask = add_defect(img, defect_type, seed=4000 + i)
        img = add_scale_bar(img)

        cv2.imwrite(str(nanoparticle_defect / f"nanopart_defect_{i:04d}.png"), img)
        cv2.imwrite(str(labels_dir / f"nanopart_defect_{i:04d}_mask.png"), mask)
    print(f"  ✓ Created {n_defect // 2} defect images in {nanoparticle_defect}")
    print(f"  ✓ Created {n_defect // 2} label masks in {labels_dir}")

    # Summary
    print("\n" + "=" * 60)
    print("DATASET GENERATION COMPLETE")
    print("=" * 60)
    print(f"\nTotal images created: {n_ok + n_defect}")
    print(f"  - NanoSEM OK: {n_ok // 2}")
    print(f"  - NanoSEM defect: {n_defect // 2}")
    print(f"  - NanoParticleSEM OK: {n_ok // 2}")
    print(f"  - NanoParticleSEM defect: {n_defect // 2}")
    print(f"\nOutput directory: {output_path}")
    print(f"Labels directory: {output_path.parent / 'labels'}")


if __name__ == "__main__":
    # Get project root
    project_root = Path(__file__).parent.parent
    data_raw = project_root / "data" / "raw"

    print(f"Project root: {project_root}")
    print(f"Output directory: {data_raw}\n")

    # Generate mock dataset
    generate_mock_dataset(
        output_dir=data_raw,
        n_ok=40,
        n_defect=30,
        image_size=(2048, 2048)
    )
