from pathlib import Path

import cv2
import matplotlib.pyplot as plt

from ultralytics import YOLO


weights = [
    "yolov8s.pt",
    "yolo11s.pt",
    "yolo26s.pt"
]

data_path = Path("datasets/VisDrone2019-DET-val/images")
image_path = sorted(data_path.glob("*.jpg"))[0]

original = cv2.imread(str(image_path))

fig, axes = plt.subplots(2, 2, figsize=(18, 12))

axes = axes.flatten()

axes[0].imshow(
    cv2.cvtColor(original, cv2.COLOR_BGR2RGB)
)
axes[0].set_title("Original")
axes[0].axis("off")

for i, weight in enumerate(weights, start=1):

    model = YOLO(weight)

    result = model.predict(
        original,
        device=0,
        imgsz=640,
        half=True,
        conf=0.25,
        iou=0.7,
        rect=False,
        verbose=False
    )[0]

    annotated = cv2.cvtColor(
        result.plot(),
        cv2.COLOR_BGR2RGB
    )

    count = len(result.boxes)
    latency = result.speed["inference"]

    axes[i].imshow(annotated)

    axes[i].set_title(
        f"{weight} | Objects: {count} | {latency:.2f} ms"
    )

    axes[i].axis("off")

plt.tight_layout()
plt.show()