#!/usr/bin/env python3
"""
Kaggle Environment Setup Script for SPAR-Det.

Run this once at the beginning of the Kaggle session to install all
required packages and apply compatibility patches automatically.

Usage:
    python tools/kaggle_setup.py
"""
import os
import re
import site
import subprocess
import sys


def run(cmd: str) -> None:
    """Run a shell command and stream output in real-time."""
    print(f"\n>>> {cmd}")
    result = subprocess.run(cmd, shell=True, check=False)
    if result.returncode != 0:
        print(f"[WARNING] Command exited with code {result.returncode}: {cmd}")


def install_packages() -> None:
    """Install all required packages via pip and mim."""
    print("=" * 60)
    print("STEP 1: Installing base packages")
    print("=" * 60)

    run(f"{sys.executable} -m pip install -U openmim")
    run(f"{sys.executable} -m mim install 'mmengine>=0.7.0'")
    run(f"{sys.executable} -m mim install 'mmcv>=2.0.0'")

    print("\n" + "=" * 60)
    print("STEP 2: Installing additional dependencies")
    print("=" * 60)
    run(f"{sys.executable} -m pip install segmentation-models-pytorch albumentations cython pyyaml tqdm gdown")


def install_cocoapi_aitod() -> None:
    """Install cocoapi-aitod and patch the np.float deprecation."""
    print("\n" + "=" * 60)
    print("STEP 3: Installing cocoapi-aitod")
    print("=" * 60)
    run(f"{sys.executable} -m pip install 'git+https://github.com/jwwangchn/cocoapi-aitod.git#subdirectory=aitodpycocotools'")

    print("\n" + "=" * 60)
    print("STEP 4: Patching np.float -> np.float64 in aitodpycocotools")
    print("=" * 60)
    # Reload site packages so the newly installed package path is visible
    import importlib
    importlib.reload(site)

    site_pkgs = site.getsitepackages()
    cocoeval_file = None
    for sp in site_pkgs:
        candidate = os.path.join(sp, "aitodpycocotools", "cocoeval.py")
        if os.path.exists(candidate):
            cocoeval_file = candidate
            break

    if cocoeval_file:
        with open(cocoeval_file, "r", encoding="utf-8") as f:
            content = f.read()
        patched = re.sub(r"\bnp\.float\b", "np.float64", content)
        with open(cocoeval_file, "w", encoding="utf-8") as f:
            f.write(patched)
        print(f"[OK] Patch applied to: {cocoeval_file}")
    else:
        print("[WARNING] cocoeval.py not found — skipping patch.")


def install_project() -> None:
    """Install the SPAR-Det project itself in editable mode."""
    print("\n" + "=" * 60)
    print("STEP 5: Installing SPAR-Det project (editable mode)")
    print("=" * 60)
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    requirements_txt = os.path.join(project_root, "requirements.txt")
    if os.path.exists(requirements_txt):
        run(f"{sys.executable} -m pip install -r {requirements_txt}")
    run(f"{sys.executable} -m pip install -v -e {project_root}")


def download_pretrained_weights() -> None:
    """Download pretrained segmentation backbone weights."""
    print("\n" + "=" * 60)
    print("STEP 6: Downloading pretrained segmentation weights")
    print("=" * 60)
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    pretrained_dir = os.path.join(project_root, "pretrained")
    os.makedirs(pretrained_dir, exist_ok=True)

    weights_path = os.path.join(pretrained_dir, "segmentation_aitod.pth")
    if os.path.exists(weights_path):
        print(f"[OK] Pretrained weights already exist at: {weights_path}")
    else:
        run(f"{sys.executable} -m gdown 1-QPhbeCt6XFGpwq97XQa0Q593SW_2jkx -O {weights_path}")
        if os.path.exists(weights_path):
            print(f"[OK] Weights downloaded to: {weights_path}")
        else:
            print("[WARNING] Download may have failed. Check the gdown link.")


if __name__ == "__main__":
    print("\n🚀 SPAR-Det Kaggle Environment Setup\n")
    install_packages()
    install_cocoapi_aitod()
    install_project()
    download_pretrained_weights()
    print("\n✅ Setup complete! You can now run the training pipeline.")
