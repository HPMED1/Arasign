#!/usr/bin/env python3
"""
train_yolo_4gb.py
Optimized YOLO training script for laptops with 4GB VRAM (e.g., RTX 3050 Ti).

Key optimizations:
- Model: YOLO11n (nano) - safest for 4GB.
- Image Size: starts at 640, auto-reduces to 512/416 on OOM.
- Physical Batch Size: starts at 4, auto-halves on OOM.
- AMP (Automatic Mixed Precision): Enabled to halve activation memory.
- Cache: 'disk' to offload image caching from VRAM to system RAM.
- Gradient accumulation: via Ultralytics 'nbs' parameter (optional).
"""

import os
import torch
from ultralytics import YOLO

# ============================================================
# USER CONFIGURATION - ADJUST THESE PATHS
# ============================================================
DATA_YAML = "data.yaml"          # Path to your dataset configuration
MODEL_VARIANT = "yolo11s.pt"     # "yolo11n.pt" (safest) or "yolo11s.pt" (if it fits)
EPOCHS = 50                     # Total training epochs
INITIAL_BATCH = 12               # Starting physical batch size
INITIAL_IMG_SIZE = 640           # Starting image size (640 max for 4GB)
MIN_IMG_SIZE = 416               # Lower bound for image size reduction
PATIENCE = 20                    # Early stopping patience
DEVICE = 0                       # GPU device ID (0 for first GPU)


# ============================================================
# HELPERS
# ============================================================
def check_gpu():
    """Check GPU availability and print VRAM info."""
    if not torch.cuda.is_available():
        print("ERROR: CUDA is not available. Training on CPU will be extremely slow.")
        print("Please check your PyTorch and CUDA installation.")
        return False

    gpu_name = torch.cuda.get_device_name(0)
    total_vram = torch.cuda.get_device_properties(0).total_memory / 1024**3
    print(f"[OK] GPU Detected: {gpu_name}")
    print(f"     Total VRAM: {total_vram:.1f} GB")

    if total_vram < 3.5:
        print("[WARN] Very low VRAM. Consider using an even smaller image size (e.g., 416).")
    return True


# ============================================================
# VRAM-AWARE TRAINING FUNCTION
# ============================================================
def train_with_oom_handling():
    """Train the model, automatically reducing batch size / image size if OOM occurs."""
    if not check_gpu():
        return

    if not os.path.exists(DATA_YAML):
        print(f"ERROR: Dataset configuration file not found at: {DATA_YAML}")
        return

    print(f"\nLoading model: {MODEL_VARIANT}")
    model = YOLO(MODEL_VARIANT)

    # Local mutable state - avoids the global-scope pitfall
    current_batch = INITIAL_BATCH
    current_img_size = INITIAL_IMG_SIZE
    max_retries = 5

    for attempt in range(max_retries):
        try:
            print(f"\n[Attempt {attempt + 1}] batch={current_batch}, imgsz={current_img_size}")

            results = model.train(
                data=DATA_YAML,
                epochs=EPOCHS,
                imgsz=current_img_size,
                batch=current_batch,
                device=DEVICE,
                patience=PATIENCE,
                amp=True,                 # FP16 mixed precision - critical for 4GB
                cache='disk',             # Keep images on disk, not VRAM
                workers=2,                # Low worker count reduces overhead
                optimizer='AdamW',
                lr0=0.001,
                cos_lr=True,
                close_mosaic=10,
                # Uncomment below to simulate a larger batch via gradient accumulation:
                # nbs=64,
            )

            print("\n[OK] Training completed successfully!")
            print("     Best model: runs/detect/train/weights/best.pt")
            return results

        except torch.cuda.OutOfMemoryError:
            print(f"\n[OOM] Ran out of VRAM at batch={current_batch}, imgsz={current_img_size}.")
            torch.cuda.empty_cache()

            # Prefer shrinking batch first, then image size, then batch again
            if current_batch > 1:
                current_batch = max(1, current_batch // 2)
                print(f"      -> Halving batch size to {current_batch}")
            elif current_img_size > MIN_IMG_SIZE:
                current_img_size = max(MIN_IMG_SIZE, current_img_size - 128)
                current_batch = 2  # give a small batch another go at the lower resolution
                print(f"      -> Batch at minimum. Reducing imgsz to {current_img_size}, resetting batch to 2")
            else:
                print("      -> Already at minimum batch and image size. Aborting.")
                break

        except Exception as e:
            print(f"\n[ERROR] Unexpected error: {e}")
            raise

    print("\n[FAIL] Training could not complete. Try 'yolo11n' and MIN_IMG_SIZE=416.")


# ============================================================
# MAIN ENTRY POINT
# ============================================================
if __name__ == "__main__":
    train_with_oom_handling()