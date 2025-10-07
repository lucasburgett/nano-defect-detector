"""
Smoke test to verify all key dependencies are installed correctly.
"""

import sys

def test_imports():
    """Import all key libraries and print their versions."""
    print("=" * 60)
    print("SMOKE TEST: Verifying Key Dependencies")
    print("=" * 60)
    print()

    # PyTorch
    try:
        import torch
        print(f"✓ PyTorch: {torch.__version__}")
        print(f"  - CUDA available: {torch.cuda.is_available()}")
        print(f"  - MPS available: {torch.backends.mps.is_available()}")
    except ImportError as e:
        print(f"✗ PyTorch import failed: {e}")
        sys.exit(1)

    # TorchVision
    try:
        import torchvision
        print(f"✓ TorchVision: {torchvision.__version__}")
    except ImportError as e:
        print(f"✗ TorchVision import failed: {e}")
        sys.exit(1)

    # OpenCV
    try:
        import cv2
        print(f"✓ OpenCV: {cv2.__version__}")
    except ImportError as e:
        print(f"✗ OpenCV import failed: {e}")
        sys.exit(1)

    # Scikit-Image
    try:
        import skimage
        print(f"✓ Scikit-Image: {skimage.__version__}")
    except ImportError as e:
        print(f"✗ Scikit-Image import failed: {e}")
        sys.exit(1)

    # Albumentations
    try:
        import albumentations
        print(f"✓ Albumentations: {albumentations.__version__}")
    except ImportError as e:
        print(f"✗ Albumentations import failed: {e}")
        sys.exit(1)

    # FastAPI
    try:
        import fastapi
        print(f"✓ FastAPI: {fastapi.__version__}")
    except ImportError as e:
        print(f"✗ FastAPI import failed: {e}")
        sys.exit(1)

    # Gradio
    try:
        import gradio
        print(f"✓ Gradio: {gradio.__version__}")
    except ImportError as e:
        print(f"✗ Gradio import failed: {e}")
        sys.exit(1)

    # ONNX Runtime
    try:
        import onnxruntime
        print(f"✓ ONNX Runtime: {onnxruntime.__version__}")
    except ImportError as e:
        print(f"✗ ONNX Runtime import failed: {e}")
        sys.exit(1)

    # FAISS
    try:
        import faiss
        print(f"✓ FAISS: (version N/A)")
    except ImportError as e:
        print(f"✗ FAISS import failed: {e}")
        sys.exit(1)

    # NumPy
    try:
        import numpy
        print(f"✓ NumPy: {numpy.__version__}")
    except ImportError as e:
        print(f"✗ NumPy import failed: {e}")
        sys.exit(1)

    # Matplotlib
    try:
        import matplotlib
        print(f"✓ Matplotlib: {matplotlib.__version__}")
    except ImportError as e:
        print(f"✗ Matplotlib import failed: {e}")
        sys.exit(1)

    # Optional: Hydra
    try:
        import hydra
        print(f"✓ Hydra: {hydra.__version__}")
    except ImportError:
        print("○ Hydra: Not installed (optional)")

    # Optional: Rich
    try:
        import rich
        try:
            print(f"✓ Rich: {rich.__version__}")
        except AttributeError:
            print("✓ Rich: (installed)")
    except ImportError:
        print("○ Rich: Not installed (optional)")

    print()
    print("=" * 60)
    print("✓ ALL CORE DEPENDENCIES VERIFIED SUCCESSFULLY")
    print("=" * 60)

if __name__ == "__main__":
    test_imports()
