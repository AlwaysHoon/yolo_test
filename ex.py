from pathlib import Path

import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from ultralytics import YOLO


MODEL_PATH = "yolov8s.pt"
DATA_PATH = "datasets/VisDrone2019-DET-val/images"

model = YOLO(MODEL_PATH)

# Warm-up
dummy = np.zeros((640, 640, 3), dtype=np.uint8)

for _ in range(10):
    model.predict(
        dummy,
        device=0,
        imgsz=640,
        half=True,
        rect=False,
        verbose=False
    )

torch.cuda.synchronize()
torch.cuda.reset_peak_memory_stats()

image_records = []
object_records = []

results = model.predict(
    source=DATA_PATH,
    device=0,
    imgsz=640,
    conf=0.25,
    iou=0.7,
    batch=1,
    half=True,
    rect=False,
    stream=True,
    verbose=False,
    save=False,
    show=False
)

for image_id, result in enumerate(results):

    height, width = result.orig_shape

    # ==========================
    # 1. 이미지 단위 데이터
    # ==========================

    speed = result.speed

    total_ms = (
        speed["preprocess"]
        + speed["inference"]
        + speed["postprocess"]
    )

    image_records.append({
        "image_id": image_id,
        "filename": Path(result.path).name,
        "width": width,
        "height": height,
        "object_count": len(result.boxes),
        "preprocess_ms": speed["preprocess"],
        "inference_ms": speed["inference"],
        "postprocess_ms": speed["postprocess"],
        "total_ms": total_ms,
        "fps": 1000 / total_ms
    })

    # ==========================
    # 2. 객체 단위 데이터
    # ==========================

    boxes = result.boxes.xyxy.cpu().numpy()
    scores = result.boxes.conf.cpu().numpy()
    classes = result.boxes.cls.cpu().numpy().astype(int)

    for object_id, (box, score, cls) in enumerate(
        zip(boxes, scores, classes)
    ):

        x1, y1, x2, y2 = box

        object_records.append({
            "image_id": image_id,
            "object_id": object_id,
            "class_id": cls,
            "class_name": result.names[cls],
            "confidence": score,
            "x1": x1,
            "y1": y1,
            "x2": x2,
            "y2": y2,
            "width": x2 - x1,
            "height": y2 - y1,
            "area": (x2 - x1) * (y2 - y1)
        })


# DataFrame 생성
df_images = pd.DataFrame(image_records)
df_objects = pd.DataFrame(object_records)

# CSV 저장
df_images.to_csv("yolov8s_images.csv", index=False)
df_objects.to_csv("yolov8s_objects.csv", index=False)

# 기본 통계
print(df_images.describe())
print(df_objects.describe())

print("Images:", len(df_images))
print("Detected Objects:", len(df_objects))

print(
    "Average FPS:",
    1000 / df_images["total_ms"].mean()
)

print(
    "Peak Allocated VRAM:",
    torch.cuda.max_memory_allocated() / 1024**3,
    "GiB"
)