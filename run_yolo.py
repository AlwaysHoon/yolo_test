import torch
import random

from pathlib import Path

from ultralytics import YOLO

import cv2
import matplotlib.pyplot as plt
import pandas as pd



def test_one_picture():
    model = YOLO('yolov8s.pt')

    data_path = Path("dataset/det/VisDrone2019-DET-val/images")
    len_val_img = 548
    image_path = sorted(data_path.glob("*.jpg"))[random.randint(0,len_val_img)]

    results = model.predict(source=str(image_path),device=0,imgsz=640,conf=0.25,half=True,show=False,save=False)
    
    return results
    
def val_visdrone_yolov8s():
    model = YOLO('yolov8s.pt')

    data_path = Path("dataset/det/VisDrone2019-DET-val/images")
    image_path = sorted(data_path.glob("*.jpg"))
    results = model.predict(source=str(image_path),device=0,imgsz=640,conf=0.25,half=True,show=False,save=True)
    
    return results

def inference_yolo():
    model_path = 'yolov8s.pt'
    data_path = 'dataset/det/VisDrone2019-DET-val/images'
    
    model = YOLO(model_path)
    
    image_path = sorted(Path(data_path).glob("*.jpg"))
    results = model.predict(source=data_path,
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
        show=False)
    
    image_records = []
    object_records = []
    
    for i, result in enumerate(results):
        height, width = result.orig_shape
        
        speed = result.speed
        total_ms = (speed["process"] + speed["inference"] + speed["postprocess"])
        image_records.append()
    

def visualize(results):
    
    pick_one = results[random.randint(0,len(results)-1)]
    org_img = pick_one.orig_img
    annotated = pick_one.plot()
    
    original = cv2.cvtColor(org_img, cv2.COLOR_BGR2RGB)
    annotated =cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
    
    fig, axes = plt.subplots(1,2,figsize=(18,8))
    
    axes[0].imshow(original)
    axes[0].set_title("original")
    axes[0].axis("off")

    axes[1].imshow(annotated)
    axes[1].set_title("annotated")
    axes[1].axis("off")
    
    plt.tight_layout()
    plt.show()

def make_dataframe(results):
    
    result = results[random.randint(0,len(results)-1)]
    boxes = result.boxes.xyxy.cpu().numpy()
    scores = result.boxes.conf.cpu().numpy()
    classes = result.boxes.cls.cpu().numpy().astype(int)

    df = pd.DataFrame(
    boxes,
        columns=["x1", "y1", "x2", "y2"]
    )

    df["class_id"] = classes
    df["class_name"] = df["class_id"].map(result.names)
    df["confidence"] = scores

    df["width"] = df["x2"] - df["x1"]
    df["height"] = df["y2"] - df["y1"]
    df["area"] = df["width"] * df["height"]

    print(df)
    
    df["class_name"].value_counts().plot(
        kind="bar",
        figsize=(10, 5),
        title="Object Count by Class",
        rot=0
        )

    plt.ylabel("Count")
    plt.tight_layout()
    plt.show()

    df["confidence"].plot(
        kind="hist",
        bins=20,
        figsize=(10, 5),
        title="Confidence Distribution"
    )

    plt.xlabel("Confidence")
    plt.ylabel("Frequency")
    plt.show()
    
    df.groupby("class_name")["confidence"].mean().plot(
        kind="bar",
        figsize=(10, 5),
        title="Average Confidence by Class",
        rot=0
    )

    plt.ylim(0, 1)
    plt.show()
    
    plt.figure(figsize=(10, 6))

    plt.scatter(
        df["width"],
        df["height"],
        alpha=0.5
    )

    plt.xlabel("Bounding Box Width")
    plt.ylabel("Bounding Box Height")
    plt.title("Bounding Box Size Distribution")

    plt.grid(alpha=0.2)
    plt.show()
    
    
    
if __name__ == "__main__":
    # results = val_visdrone_yolov8s()
    results = test_one_picture()
    items = []
    for result in results:
        print(type(result))

    # visualize(results)
    
    make_dataframe(results)

    
    
    
    '''
    image 1/1 C:\AI_CAMP_20260921\my_github\yolo\dataset\det\VisDrone2019-DET-val\images\0000280_00801_d_0000616.jpg: 384x640 3 persons, 12 cars, 1 motorcycle, 1 traffic light, 5.0ms
        Speed: 45.7ms preprocess, 5.0ms inference, 35.9ms postprocess per image at shape (1, 3, 384, 640)
        Results saved to C:\AI_CAMP_20260921\my_github\yolo\runs\detect\predict-3
        [ultralytics.engine.results.Results object with attributes:

        boxes: ultralytics.engine.results.Boxes object
        colors: None
        depth: None
        keypoints: None
        masks: None
        names: {0: 'person', 1: 'bicycle', 2: 'car', 3: 'motorcycle', 4: 'airplane', 5: 'bus', 6: 'train', 7: 'truck', 8: 'boat', 9: 'traffic light', 10: 'fire hydrant', 11: 'stop sign', 12: 'parking meter', 13: 'bench', 14: 'bird', 15: 'cat', 16: 'dog', 17: 'horse', 18: 'sheep', 19: 'cow', 20: 'elephant', 21: 'bear', 22: 'zebra', 23: 'giraffe', 24: 'backpack', 25: 'umbrella', 26: 'handbag', 27: 'tie', 28: 'suitcase', 29: 'frisbee', 30: 'skis', 31: 'snowboard', 32: 'sports ball', 33: 'kite', 34: 'baseball bat', 35: 'baseball glove', 36: 'skateboard', 37: 'surfboard', 38: 'tennis racket', 39: 'bottle', 40: 'wine glass', 41: 'cup', 42: 'fork', 43: 'knife', 44: 'spoon', 45: 'bowl', 46: 'banana', 47: 'apple', 48: 'sandwich', 49: 'orange', 50: 'broccoli', 51: 'carrot', 52: 'hot dog', 53: 'pizza', 54: 'donut', 55: 'cake', 56: 'chair', 57: 'couch', 58: 'potted plant', 59: 'bed', 60: 'dining table', 61: 'toilet', 62: 'tv', 63: 'laptop', 64: 'mouse', 65: 'remote', 66: 'keyboard', 67: 'cell phone', 68: 'microwave', 69: 'oven', 70: 'toaster', 71: 'sink', 72: 'refrigerator', 73: 'book', 74: 'clock', 75: 'vase', 76: 'scissors', 77: 'teddy bear', 78: 'hair drier', 79: 'toothbrush'}
        obb: None
        orig_img: array(), shape=(765, 1360, 3), dtype=uint8)
        orig_shape: (765, 1360)
        path: 'C:\\AI_CAMP_20260921\\my_github\\yolo\\dataset\\det\\VisDrone2019-DET-val\\images\\0000280_00801_d_0000616.jpg'
        probs: None
        save_dir: 'C:\\AI_CAMP_20260921\\my_github\\yolo\\runs\\detect\\predict-3'
        semantic_mask: None
        speed: {'preprocess': 45.71410012431443, 'inference': 4.978399956598878, 'postprocess': 35.88350000791252}]
    
    '''
    