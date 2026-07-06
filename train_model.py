from ultralytics import YOLO

# Load YOLOv8 nano (smallest, fastest for CPU)
model = YOLO('yolov8n.pt')

# Fine-tune on Indian traffic dataset
results = model.train(
    data='Indian-traffic-objects-1/data.yaml',
    epochs=20,          # reduced from 50 → faster on CPU
    imgsz=416,          # smaller image size → faster on CPU
    batch=8,
    name='SmartTraffic_YOLO',
    device='cpu',
    patience=5,         # stop early if not improving
    workers=2
)

print("✅ Training complete!")
print("📁 Your model saved in: runs/detect/SmartTraffic_YOLO/weights/best.pt")
