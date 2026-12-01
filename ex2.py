fig, axes = plt.subplots(2, 3, figsize=(20, 11))

# 1. 클래스별 탐지 수
df_objects["class_name"].value_counts().plot(
    kind="bar",
    ax=axes[0, 0],
    title="Object Count by Class"
)

# 2. Confidence 분포
axes[0, 1].hist(
    df_objects["confidence"],
    bins=30
)
axes[0, 1].set_title("Confidence Distribution")

# 3. 객체 크기 분포
axes[0, 2].scatter(
    df_objects["width"],
    df_objects["height"],
    alpha=0.1,
    s=5
)
axes[0, 2].set_title("Bounding Box Size")
axes[0, 2].set_xlabel("Width")
axes[0, 2].set_ylabel("Height")

# 4. 단계별 평균 처리 시간
df_images[
    ["preprocess_ms", "inference_ms", "postprocess_ms"]
].mean().plot(
    kind="bar",
    ax=axes[1, 0],
    title="Average Processing Time"
)
axes[1, 0].set_ylabel("ms")

# 5. 이미지별 추론 시간
axes[1, 1].plot(df_images["inference_ms"])
axes[1, 1].set_title("Inference Latency")
axes[1, 1].set_ylabel("ms")

# 6. 이미지별 탐지 객체 수
axes[1, 2].hist(
    df_images["object_count"],
    bins=30
)
axes[1, 2].set_title("Objects per Image")

fig.suptitle(
    "YOLOv8s - VisDrone Validation Analysis",
    fontsize=18
)

plt.tight_layout()
plt.savefig("yolov8s_analysis.png", dpi=200)
plt.show()