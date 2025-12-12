import os
import io
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score
)

import onnxruntime as ort
from PIL import Image

# ================== 配置 ==================

# 你的 mobilenetv3_v0_dist 模型路径
ONNX_PATH = "mobilenetv3_v0_dist/model.onnx"

# 测试集 csv（Qwen 已经打好标签的那个）
CSV_PATH = "test_final_qwen.csv"

# 列名：图片路径 & 真值标签（Qwen）
COL_IMG = "new_path"      # 图片路径列名
COL_GT = "qwen_label"     # Qwen 最终标签列名

# 输出图和结果保存目录
OUT_DIR = "mobilenetv3_eval_stats"
os.makedirs(OUT_DIR, exist_ok=True)

# 模型标签顺序（假设输出是 2 维 logits，对应 anime / real）
LABELS = ["anime", "real"]

# mobilenetv3 一般是 224，如果你模型是别的输入尺寸就改掉
INPUT_SIZE = 224


# ============= ONNX 会话 & 预处理 =============

def load_onnx_session(onnx_path: str) -> ort.InferenceSession:
    """
    加载 mobilenetv3_v0_dist 的 ONNX 模型
    """
    session = ort.InferenceSession(
        onnx_path,
        providers=["CPUExecutionProvider"],  # 有 GPU 可改成 ["CUDAExecutionProvider", "CPUExecutionProvider"]
    )
    return session


def preprocess_from_bytes(img_bytes: bytes, input_size: int = INPUT_SIZE) -> np.ndarray:
    """
    从 bytes 读图，并做预处理：
    - Resize 到 input_size × input_size
    - 转 float32 & /255
    - ImageNet 标准化
    - HWC -> CHW
    - 增加 batch 维度
    """
    img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    img = img.resize((input_size, input_size), Image.BICUBIC)

    arr = np.asarray(img).astype("float32") / 255.0

    # ImageNet 均值 / 方差（如果有专门的 mean/std 就用自己的）
    mean = np.array([0.485, 0.456, 0.406], dtype="float32")
    std = np.array([0.229, 0.224, 0.225], dtype="float32")
    arr = (arr - mean) / std

    # HWC -> CHW
    arr = np.transpose(arr, (2, 0, 1))

    # 增加 batch 维度
    arr = np.expand_dims(arr, axis=0)  # (1, 3, H, W)
    return arr


def softmax(x: np.ndarray) -> np.ndarray:
    x = x - np.max(x)
    e = np.exp(x)
    return e / e.sum()


def classify_bytes(session: ort.InferenceSession, img_bytes: bytes) -> str:
    """
    用 mobilenetv3_v0_dist 对一张图（二进制）做 anime/real 二分类。
    返回 "anime" / "real" / "unknown"
    """
    try:
        x = preprocess_from_bytes(img_bytes)
    except Exception:
        return "unknown"

    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name

    logits = session.run([output_name], {input_name: x})[0]  # (1, 2)
    probs = softmax(logits[0])
    idx = int(np.argmax(probs))
    return LABELS[idx]


# ================== 评估 + 可视化 ==================

def eval_model_on_testset():
    # 1. 载入测试集
    df = pd.read_csv(CSV_PATH)
    print(f"Loaded {len(df)} rows from {CSV_PATH}")

    # 只保留 anime / real 样本，丢掉 unknown
    df[COL_GT] = df[COL_GT].astype(str).str.lower().str.strip()
    df = df[df[COL_GT].isin(["anime", "real"])].copy()
    print(f"Using {len(df)} samples after filtering to anime/real.")

    # 2. 加载 ONNX 模型
    session = load_onnx_session(ONNX_PATH)

    y_true = []
    y_pred = []
    times = []

    # 3. 逐张推理
    for img_path, gt in tqdm(
        zip(df[COL_IMG], df[COL_GT]),
        total=len(df),
        desc="Evaluating mobilenetv3_v0_dist"
    ):
        try:
            with open(img_path, "rb") as f:
                img_bytes = f.read()
            if not img_bytes:
                pred = "anime"  # 或者 "unknown"
            else:
                t0 = time.time()
                pred = classify_bytes(session, img_bytes)
                t1 = time.time()
                times.append(t1 - t0)
        except Exception as e:
            print(f"[WARN] failed to read {img_path}: {e}")
            pred = "anime"

        y_true.append(gt)
        y_pred.append(pred)

    # 保存预测结果到 csv
    df["mobilenetv3_pred"] = y_pred
    out_csv = os.path.join(OUT_DIR, "test_with_mobilenetv3_pred.csv")
    df.to_csv(out_csv, index=False, encoding="utf-8")
    print(f"Saved predictions to {out_csv}")

    # 4. 打印指标
    acc = accuracy_score(y_true, y_pred)
    print(f"\nOverall accuracy: {acc:.4f}")

    report = classification_report(
        y_true,
        y_pred,
        labels=["anime", "real"],
        output_dict=True
    )
    print("\nClassification report:")
    print(classification_report(y_true, y_pred, labels=["anime", "real"]))

    # 5. 混淆矩阵 + 热力图
    cm = confusion_matrix(y_true, y_pred, labels=["anime", "real"])
    print("Confusion matrix (rows=true, cols=pred):")
    print(cm)

    plt.figure(figsize=(4, 4))
    im = plt.imshow(cm, cmap="Blues")
    plt.colorbar(im, fraction=0.046, pad=0.04)
    plt.xticks([0, 1], ["anime", "real"])
    plt.yticks([0, 1], ["anime", "real"])
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix (mobilenetv3_v0_dist)")

    for i in range(2):
        for j in range(2):
            v = cm[i, j]
            plt.text(j, i, str(v), ha="center", va="center", color="black")

    plt.tight_layout()
    cm_path = os.path.join(OUT_DIR, "confusion_matrix_mobilenetv3.png")
    plt.savefig(cm_path, dpi=200)
    plt.close()
    print(f"Saved confusion matrix figure to {cm_path}")

    # 6. 每类 Precision / Recall / F1 柱状图
    metrics = ["precision", "recall", "f1-score"]
    classes = ["anime", "real"]

    for metric in metrics:
        values = [report[c][metric] for c in classes]
        plt.figure(figsize=(5, 4))
        plt.bar(classes, values)
        for i, v in enumerate(values):
            plt.text(i, v, f"{v:.3f}", ha="center", va="bottom")
        plt.ylim(0, 1.05)
        plt.title(f"{metric.capitalize()} per class (mobilenetv3_v0_dist)")
        plt.ylabel(metric.capitalize())
        plt.tight_layout()
        fig_path = os.path.join(OUT_DIR, f"{metric}_per_class.png")
        plt.savefig(fig_path, dpi=200)
        plt.close()
        print(f"Saved {metric} bar plot to {fig_path}")

    # 7. 推理速度统计
    if times:
        times = np.array(times)
        print(f"\nSpeed statistics on {len(times)} images:")
        print(f"  mean latency: {times.mean()*1000:.2f} ms/image")
        print(f"  median latency: {np.median(times)*1000:.2f} ms/image")
        print(f"  p95 latency: {np.percentile(times, 95)*1000:.2f} ms/image")


if __name__ == "__main__":
    eval_model_on_testset()