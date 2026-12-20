from ultralytics import YOLO

# Load your trained model
model = YOLO("runs/detect/train/weights/best.pt")

# Export to TensorRT
model.export(
    format="engine",   # This specifies TensorRT
    quantize=16,         # Enables FP16 (crucial for speed on RTX GPUs)
    workspace=4,       # Sets the maximum workspace in GiB for TensorRT optimization
    device=0,          # Use GPU 0
    simplify=True,     # Simplifies the model graph (often helps with performance)
    dynamic=False      # Fixed batch size is faster for single-image inference
)
