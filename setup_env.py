"""
Environment setup & verification script for Offline Clinical SLM (clinical-slm).

Works across:
  - Windows / macOS / Linux laptops (NVIDIA CUDA, Apple Silicon MPS, or CPU)
  - Google Colab
  - Kaggle Notebooks

Usage:
  python setup_env.py                    # Check hardware, packages, and project files
  python setup_env.py --install          # Install missing packages with live progress
  python setup_env.py --download-model   # Pre-cache Qwen2.5-1.5B-Instruct for 100% offline runs
"""

import argparse
import importlib.util
import os
import platform
import shutil
import subprocess
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"

CORE_PACKAGES = [
    ("torch", "torch>=2.1.0"),
    ("transformers", "transformers>=4.45.0"),
    ("peft", "peft>=0.13.0"),
    ("accelerate", "accelerate>=0.34.0"),
    ("safetensors", "safetensors>=0.4.0"),
    ("gradio", "gradio>=4.44.0"),
    ("datasets", "datasets>=3.0.0"),
    ("textstat", "textstat>=0.7.4"),
]

REQUIRED_ASSETS = [
    "healthcare_slm_adapter/adapter_model.safetensors",
    "healthcare_slm_adapter/adapter_config.json",
    "healthcare_slm_adapter/train_history.json",
    "data/train.jsonl",
    "data/val.jsonl",
    "data/medal_test_50.jsonl",
    "indian_clinical_100.jsonl",
    "INDIAN_TESTSET_LABELING_NOTES.md",
    "eval_results.json",
    "loss_curve.png",
    "precision_coverage.png",
]


def detect_platform() -> str:
    if os.path.exists("/kaggle/working"):
        return "Kaggle Notebook"
    if "COLAB_RELEASE_TAG" in os.environ or os.path.exists("/content"):
        return "Google Colab"
    return f"Local Machine ({platform.system()} {platform.release()})"


def detect_nvidia_smi():
    """Detect NVIDIA GPU via nvidia-smi even before PyTorch is installed."""
    if shutil.which("nvidia-smi") is None:
        return None
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        ).strip()
        if out:
            return out.splitlines()[0]
    except Exception:
        pass
    return None


def detect_hardware() -> dict:
    info = {
        "device": "CPU",
        "details": f"{platform.machine()} ({os.cpu_count()} threads)",
        "has_cuda": False,
        "has_nvidia_gpu": False,
        "has_mps": False,
    }

    nvidia_gpu = detect_nvidia_smi()
    if nvidia_gpu:
        info["has_nvidia_gpu"] = True

    if importlib.util.find_spec("torch") is None:
        if nvidia_gpu:
            info["device"] = "NVIDIA GPU detected (PyTorch not installed yet)"
            info["details"] = nvidia_gpu
        return info

    import torch

    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
        info["device"] = "CUDA GPU"
        info["details"] = f"{gpu_name} ({vram_gb:.2f} GB VRAM)"
        info["has_cuda"] = True
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        info["device"] = "Apple Silicon MPS"
        info["details"] = "Metal Performance Shaders (FP16)"
        info["has_mps"] = True
    elif nvidia_gpu:
        info["device"] = "CPU (PyTorch CPU-only build; NVIDIA GPU present)"
        info["details"] = f"{nvidia_gpu} — optional: install CUDA PyTorch for GPU acceleration"
    return info


def check_packages(has_cuda: bool) -> list:
    missing = []
    print("\n--- 2. Python Dependencies ---", flush=True)
    for mod_name, pip_spec in CORE_PACKAGES:
        found = importlib.util.find_spec(mod_name) is not None
        status = "OK" if found else "MISSING"
        print(f"  [{status:7s}] {mod_name}", flush=True)
        if not found:
            missing.append((mod_name, pip_spec))

    if has_cuda:
        bnb_found = importlib.util.find_spec("bitsandbytes") is not None
        status = "OK" if bnb_found else "OPTIONAL (4-bit 1.39 GB VRAM mode)"
        print(f"  [{status}] bitsandbytes", flush=True)
        if not bnb_found:
            missing.append(("bitsandbytes", "bitsandbytes>=0.44.0"))
    return missing


def install_packages(missing_items: list):
    if not missing_items:
        print("All required packages are already installed.", flush=True)
        return

    total = len(missing_items)
    print(f"\nInstalling {total} missing package(s) with live progress (using --prefer-binary)...", flush=True)
    if sys.version_info >= (3, 14):
        print(
            "  [Note] Python 3.14 detected. If any ML package fails to find a prebuilt wheel,\n"
            "         use a Python 3.11 or 3.12 virtual environment for guaranteed wheel support.",
            flush=True,
        )

    for idx, (mod_name, pip_spec) in enumerate(missing_items, 1):
        print(f"\n[{idx}/{total}] Installing {pip_spec} ...", flush=True)
        cmd = [sys.executable, "-m", "pip", "install", "--prefer-binary", pip_spec]
        try:
            subprocess.check_call(cmd)
        except subprocess.CalledProcessError:
            print(f"\n[ERROR] Failed to install {pip_spec}.", flush=True)
            print("Tip: Check your internet connection or use Python 3.11 / 3.12 if a prebuilt wheel is unavailable.", flush=True)
            sys.exit(1)

    print("\nAll packages installed successfully!", flush=True)


def format_size(num_bytes: int) -> str:
    if num_bytes >= 1024 * 1024:
        return f"{num_bytes / (1024 * 1024):.2f} MB"
    return f"{num_bytes / 1024:.1f} KB"


def check_assets() -> list:
    missing = []
    print("\n--- 3. Project Assets & Trained Adapter ---", flush=True)
    for rel in REQUIRED_ASSETS:
        full_path = os.path.join(BASE_DIR, rel)
        ok = os.path.isfile(full_path) and os.path.getsize(full_path) > 0
        status = f"OK ({format_size(os.path.getsize(full_path))})" if ok else "MISSING"
        print(f"  [{status:15s}] {rel}", flush=True)
        if not ok:
            missing.append(rel)
    return missing


def download_base_model():
    print(f"\n--- Downloading Base Model ({BASE_MODEL_ID}) for Offline Use ---", flush=True)
    from huggingface_hub import snapshot_download

    cache_path = snapshot_download(repo_id=BASE_MODEL_ID)
    print(f"Base model cached locally at: {cache_path}", flush=True)
    print("Offline inference is now ready (no internet needed during demo).", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Setup & verify clinical-slm environment.")
    parser.add_argument("--install", action="store_true", help="Install missing Python packages with live progress.")
    parser.add_argument("--download-model", action="store_true", help="Pre-cache Qwen2.5-1.5B-Instruct for offline runs.")
    args = parser.parse_args()

    print("=" * 68, flush=True)
    print("  Offline Clinical SLM — Environment Setup & Verification", flush=True)
    print("=" * 68, flush=True)
    print(f"Project Root : {BASE_DIR}", flush=True)
    print(f"Environment  : {detect_platform()}", flush=True)
    print(f"Python       : {sys.version.split()[0]}", flush=True)

    hw = detect_hardware()
    print(f"Hardware     : {hw['device']} — {hw['details']}", flush=True)

    missing_pkgs = check_packages(hw["has_cuda"])
    if args.install and missing_pkgs:
        install_packages(missing_pkgs)
        hw = detect_hardware()
        print(f"\nUpdated Hardware : {hw['device']} — {hw['details']}", flush=True)
        missing_pkgs = check_packages(hw["has_cuda"])

    missing_assets = check_assets()

    if args.download_model:
        download_base_model()

    print("\n" + "=" * 68, flush=True)
    if not missing_pkgs and not missing_assets:
        print("STATUS: READY! Next commands:", flush=True)
        print("  1. python guard.py             # Run fast safety unit tests (<1s)", flush=True)
        print("  2. python demo.py --offline    # Run offline CLI / custom prompt demo", flush=True)
        print("  3. python demo.py               # Launch interactive Gradio web UI", flush=True)
    else:
        print("STATUS: ACTION NEEDED", flush=True)
        if missing_pkgs:
            print("  -> Run: python setup_env.py --install", flush=True)
        if missing_assets:
            print(f"  -> Missing assets ({len(missing_assets)}): {', '.join(missing_assets)}", flush=True)
    print("=" * 68, flush=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nCancelled by user.", flush=True)
        sys.exit(130)