import os
import io
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

import onnxruntime as ort
from PIL import Image

ONNX_PATH = "caformer_s36_v0/model.onnx"    
CSV_PATH = "test_final_qwen.csv"           
COL_IMG = "new_path"                      
COL_GT = "qwen_label"                      

OUT_DIR = "caformer_eval_stats"
os.makedirs(OUT_DIR, exist_ok=True)

LABELS = ["anime", "real"]              
INPUT_SIZE = 384

def load_onnx_session(onnx_path: str) -> ort.InferenceSession:
    session = ort.InferenceSession(
        onnx_path,
        providers=["CPUExecutionProvider"],
    )
    return session

def preprocess_from_bytes(img_bytes: bytes, input_size: int = INPUT_SIZE) -> np.ndarray:
    img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    img = img.resize((input_size, input_size), Image.BICUBIC)

    arr = np.asarray(img).astype("float32") / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype="float32")
    std = np.array([0.229, 0.224, 0.225], dtype="float32")
    arr = (arr - mean) / std
    arr = np.transpose(arr, (2, 0, 1))
    arr = np.expand_dims(arr, axis=0)
    return arr

def softmax(x: np.ndarray) -> np.ndarray:
    x = x - np.max(x)
    e = np.exp(x)
    return e / e.sum()

def classify_bytes(session: ort.InferenceSession, img_bytes: bytes) -> str:
    x = preprocess_from_bytes(img_bytes)
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name
    logits = session.run([output_name], {input_name: x})[0]  # (1, 2)
    probs = softmax(logits[0])
    idx = int(np.argmax(probs))
    return LABELS[idx]


def eval_model_on_testset():
    # 1. 载入测试集
    df = pd.read_csv(CSV_PATH)
    print(f"Loaded {len(df)} rows from {CSV_PATH}")

    df[COL_GT] = df[COL_GT].astype(str).str.lower().str.strip()
    df = df[df[COL_GT].isin(["anime", "real"])].copy()
    print(f"Using {len(df)} samples after filtering to anime/real.")

    # 2. 加载模型
    session = load_onnx_session(ONNX_PATH)

    y_true = []
    y_pred = []

    times = []

    # 3. 逐张推理
    for img_path, gt in tqdm(zip(df[COL_IMG], df[COL_GT]),
                             total=len(df),
                             desc="Evaluating Caformer model"):
        with open(img_path, "rb") as f:
            img_bytes = f.read()
            t0 = time.time()
            pred = classify_bytes(session, img_bytes)
            t1 = time.time()
            times.append(t1 - t0)

        y_true.append(gt)
        y_pred.append(pred)

    df["onnx_pred"] = y_pred
    out_csv = os.path.join(OUT_DIR, "test_with_caformer_pred.csv")
    df.to_csv(out_csv, index=False, encoding="utf-8")
    print(f"Saved predictions to {out_csv}")

    # 4. 打印指标
    acc = accuracy_score(y_true, y_pred)
    print(f"\nOverall accuracy: {acc:.4f}")

    print("\nClassification report:")
    print(classification_report(y_true, y_pred, labels=["anime", "real"]))

    # 5. 计算并画混淆矩阵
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
    plt.title("Confusion Matrix (Caformer model)")

    for i in range(2):
        for j in range(2):
            v = cm[i, j]
            plt.text(j, i, str(v), ha="center", va="center", color="black")

    plt.tight_layout()
    cm_path = os.path.join(OUT_DIR, "confusion_matrix_caformer.png")
    plt.savefig(cm_path, dpi=200)
    plt.close()
    print(f"Saved confusion matrix figure to {cm_path}")

    # 6. 可视化每类 F1 / Precision / Recall
    report_dict = classification_report(
        y_true, y_pred, labels=["anime", "real"], output_dict=True
    )
    metrics = ["precision", "recall", "f1-score"]
    classes = ["anime", "real"]

    for metric in metrics:
        values = [report_dict[c][metric] for c in classes]
        plt.figure(figsize=(5, 4))
        plt.bar(classes, values)
        for i, v in enumerate(values):
            plt.text(i, v, f"{v:.3f}", ha="center", va="bottom")
        plt.ylim(0, 1.05)
        plt.title(f"{metric.capitalize()} per class (caformer model)")
        plt.ylabel(metric.capitalize())
        plt.tight_layout()
        fig_path = os.path.join(OUT_DIR, f"{metric}_per_class.png")
        plt.savefig(fig_path, dpi=200)
        plt.close()
        print(f"Saved {metric} bar plot to {fig_path}")

    # 7. 统计速度
    if times:
        times = np.array(times)
        print(f"\nSpeed statistics on {len(times)} images:")
        print(f"  mean latency: {times.mean()*1000:.2f} ms/image")
        print(f"  median latency: {np.median(times)*1000:.2f} ms/image")
        print(f"  p95 latency: {np.percentile(times, 95)*1000:.2f} ms/image")


if __name__ == "__main__":
    eval_model_on_testset()