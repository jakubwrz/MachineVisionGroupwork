"""invoke ultralytics to train modle"""
from pathlib import Path
from ultralytics import YOLO
ROOT = Path(__file__).resolve().parents[2]

if __name__ == "__main__":  # required on Windows for dataloader workers
    m=YOLO(str(ROOT / "models/pretrained/yolo11n-cls.pt"))
    m.train(data=str(ROOT / "datasets/20261126_091625_yolo_cls/cls"), imgsz=96, epochs=15, batch=256, workers=4, seed=42, deterministic=True,
            optimizer="AdamW", lr0=5e-4, cos_lr=True, warmup_epochs=1,
            scale=0.0, auto_augment="", erasing=0.0, fliplr=0.5, flipud=0.5, hsv_h=0.0, hsv_s=0.0, hsv_v=0.2,
            project=str(ROOT / "models"), name="yolo11n_cls", exist_ok=False, plots=False, device=0)
