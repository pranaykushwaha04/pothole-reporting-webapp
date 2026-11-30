import os
from pathlib import Path
import torch
import kagglehub

project_dir = Path(r"D:\bharatpot hole")
cache_dir = project_dir / "cache"
cache_dir.mkdir(parents=True, exist_ok=True)
os.environ["KAGGLEHUB_CACHE"] = str(cache_dir)

print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

print("Downloading surbhisaswatimohanty/bharatpothole...")
path = kagglehub.dataset_download("surbhisaswatimohanty/bharatpothole")
print("Dataset downloaded to:", path)
