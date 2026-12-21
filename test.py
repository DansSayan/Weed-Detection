'''
import torch

print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    print("CUDA version:", torch.version.cuda)

    x = torch.rand(3000, 3000, device="cuda")
    print("GPU tensor test:", x.device)
'''

from ultralytics import YOLO
import torch

model = YOLO("yolov8n.pt")

print("GPU:", torch.cuda.get_device_name(0))
print("CUDA available:", torch.cuda.is_available())

model.info()

