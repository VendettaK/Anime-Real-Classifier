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


# ===================== 配置 =====================

# ONNX 模型路径
# ✅ 这里把 MobileNet 当 fast（先跑），Caformer 当 slow（兜底）
FAST_ONNX  = "mobilenetv3_v0_dist/model.onnx"   # 先跑：MobileNet（快）
SLOW_ONNX  = "caformer_s36_v0/model.onnx"       # 后跑：Caformer（慢但更准）

# 测试集 CSV（Qwen 已打好标签）
CSV_PATH = "test_final_qwen.csv"
COL_IMG = "new_path"        # 图片路径列名
COL_GT  = "qwen_label"      # 真值（Qwen 标签）列名

# 输出目录
OUT_DIR = "ensemble_eval_stats_mobilenet_fast"
os.makedirs(OUT_DIR, exist_ok=True)

# 类别标签顺序（假设两个模型输出 logits[anime, real]）
LABELS = ["anime", "real"]

# 各自输入尺寸（按你模型实际情况修改）
INPUT_SIZE_FAST = 224      # MobileNet 输入尺寸
INPUT_SIZE_SLOW = 384      # Caformer 输入尺寸

# 级联阈值：fast 模型最大概率 >= 该值，就直接用 fast 结果
FAST_CONF_THRESHOLD = 0.7

ONNX_PROVIDERS = ["CPUExecutionProvider"]

def load_session(onnx_path: str) -> ort.InferenceSession:
    """
    加载 ONNX 模型
    """
    session = ort.InferenceSession(
        onnx_path,
        providers=ONNX_PROVIDERS,
    )
    return session


def preprocess(img_bytes: bytes, input_size: int) -> np.ndarray:
    """
    从 bytes 读图并预处理：
    - resize 到 input_size x input_size
    - /255，ImageNet 标准化
    - HWC -> CHW，增加 batch 维度
    """
    img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    img = img.resize((input_size, input_size), Image.BICUBIC)

    arr = np.asarray(img).astype("float32") / 255.0

    # ImageNet mean/std（如模型有专用 mean/std，请替换为对应值）
    mean = np.array([0.485, 0.456, 0.406], dtype="float32")
    std  = np.array([0.229, 0.224, 0.225], dtype="float32")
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


def predict_probs(session: ort.InferenceSession,
                  img_bytes: bytes,
                  input_size: int) -> np.ndarray:
    """
    返回 [p_anime, p_real] 的概率向量
    """
    x = preprocess(img_bytes, input_size)
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name
    logits = session.run([output_name], {input_name: x})[0]  # (1, 2)
    probs = softmax(logits[0])
    return probs  # shape: (2, )


def build_ensemble_predictor():
    """
    加载 fast & slow 模型，返回一个闭包函数：
      predict_ensemble(img_bytes) -> (label, info_dict)

    这里：
      fast = MobileNet（先跑）
      slow = Caformer（不自信时兜底）
    """
    print("Loading FAST (MobileNet) ONNX model...")
    sess_fast = load_session(FAST_ONNX)
    print("Loading SLOW (Caformer)  ONNX model...")
    sess_slow = load_session(SLOW_ONNX)

    def predict_ensemble(img_bytes: bytes,
                         th_fast: float = FAST_CONF_THRESHOLD):
        """
        级联策略：
          1) 先用 fast 模型（MobileNet）预测，得到 probs_fast
          2) conf_fast = max(probs_fast)
             - 如果 conf_fast >= th_fast：直接用 fast 结果
             - 否则：调用 slow 模型（Caformer），使用 slow 结果

        返回:
          label: "anime" or "real"
          info: {
            "fast_probs": np.array or None,
            "slow_probs": np.array or None,
            "use_slow": bool,
            "conf_fast": float
          }
        """
        try:
            probs_fast = predict_probs(sess_fast, img_bytes, INPUT_SIZE_FAST)
        except Exception:
            # fast 模型失败，兜底走 slow
            probs_fast = None

        if probs_fast is None:
            # 直接走 slow
            probs_slow = predict_probs(sess_slow, img_bytes, INPUT_SIZE_SLOW)
            label_slow = LABELS[int(probs_slow.argmax())]
            return label_slow, {
                "fast_probs": None,
                "slow_probs": probs_slow,
                "use_slow": True,
                "conf_fast": None,
            }

        conf_fast = float(probs_fast.max())
        label_fast = LABELS[int(probs_fast.argmax())]

        if conf_fast >= th_fast:
            # fast 模型非常自信，直接使用 MobileNet 的结果
            return label_fast, {
                "fast_probs": probs_fast,
                "slow_probs": None,
                "use_slow": False,
                "conf_fast": conf_fast,
            }

        # fast 不自信 → 调用 slow（Caformer）复核
        probs_slow = predict_probs(sess_slow, img_bytes, INPUT_SIZE_SLOW)
        label_slow = LABELS[int(probs_slow.argmax())]

        return label_slow, {
            "fast_probs": probs_fast,
            "slow_probs": probs_slow,
            "use_slow": True,
            "conf_fast": conf_fast,
        }

    return predict_ensemble


def eval_ensemble_on_testset():
    # 1. 载入测试集
    df = pd.read_csv(CSV_PATH)
    print(f"Loaded {len(df)} rows from {CSV_PATH}")

    # 只保留 anime / real（丢掉 unknown）
    df[COL_GT] = df[COL_GT].astype(str).str.lower().str.strip()
    df = df[df[COL_GT].isin(["anime", "real"])].copy()
    print(f"Using {len(df)} samples after filtering to anime/real.")

    # 2. 构建预测器（加载两个模型）
    predict_ensemble = build_ensemble_predictor()

    y_true = []
    y_pred = []
    times = []
    slow_flags = []
    fast_confs = []

    # 3. 逐张推理
    for idx, row in tqdm(df.iterrows(),
                         total=len(df),
                         desc="Evaluating ensemble (MobileNet fast + Caformer slow)"):
        img_path = row[COL_IMG]
        gt_label = row[COL_GT]

        with open(img_path, "rb") as f:
            img_bytes = f.read()
        if not img_bytes:
            pred_label = "anime"  # 随便给个默认
            use_slow = False
            conf_fast = None
        else:
            t0 = time.time()
            pred_label, info = predict_ensemble(img_bytes)
            t1 = time.time()
            times.append(t1 - t0)
            use_slow = info.get("use_slow", False)
            conf_fast = info.get("conf_fast", None)

        y_true.append(gt_label)
        y_pred.append(pred_label)
        slow_flags.append(use_slow)
        fast_confs.append(conf_fast)

    # 4. 把预测结果写回 df
    df["ensemble_pred"] = y_pred
    df["use_slow"] = slow_flags
    df["fast_conf"] = fast_confs

    out_csv = os.path.join(OUT_DIR, "test_with_ensemble_pred.csv")
    df.to_csv(out_csv, index=False, encoding="utf-8")
    print(f"Saved predictions to {out_csv}")

    # 5. 打印分类指标
    acc = accuracy_score(y_true, y_pred)
    print(f"\n[Ensemble] Overall accuracy: {acc:.4f}")

    report = classification_report(
        y_true, y_pred,
        labels=["anime", "real"],
        output_dict=True
    )
    print("\nClassification report:")
    print(classification_report(y_true, y_pred, labels=["anime", "real"]))

    # 6. 混淆矩阵 + 热力图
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
    plt.title("Confusion Matrix (Ensemble: MobileNet fast + Caformer slow)")

    for i in range(2):
        for j in range(2):
            v = cm[i, j]
            plt.text(j, i, str(v), ha="center", va="center", color="black")

    plt.tight_layout()
    cm_path = os.path.join(OUT_DIR, "confusion_matrix_ensemble.png")
    plt.savefig(cm_path, dpi=200)
    plt.close()
    print(f"Saved confusion matrix figure to {cm_path}")

    # 7. 每类 precision/recall/F1 柱状图
    metrics = ["precision", "recall", "f1-score"]
    classes = ["anime", "real"]

    for metric in metrics:
        values = [report[c][metric] for c in classes]
        plt.figure(figsize=(5, 4))
        plt.bar(classes, values)
        for i, v in enumerate(values):
            plt.text(i, v, f"{v:.3f}", ha="center", va="bottom")
        plt.ylim(0, 1.05)
        plt.title(f"{metric.capitalize()} per class (Ensemble, MobileNet fast)")
        plt.ylabel(metric.capitalize())
        plt.tight_layout()
        fig_path = os.path.join(OUT_DIR, f"{metric}_per_class_ensemble_{metric}.png")
        plt.savefig(fig_path, dpi=200)
        plt.close()
        print(f"Saved {metric} bar plot to {fig_path}")

    # 8. 统计 slow 模型使用比例
    slow_flags_arr = np.array(slow_flags)
    slow_used_count = slow_flags_arr.sum()
    total = len(slow_flags_arr)
    print(f"\nSlow model (Caformer) used on {slow_used_count}/{total} "
          f"({slow_used_count/total*100:.2f}%) images "
          f"with FAST_CONF_THRESHOLD={FAST_CONF_THRESHOLD}")

    # 9. 推理时间统计（整体 latency，包括 fast+slow）
    if times:
        times = np.array(times)
        print(f"\nLatency statistics on {len(times)} images (ensemble pipeline):")
        print(f"  mean latency:   {times.mean()*1000:.2f} ms/image")
        print(f"  median latency: {np.median(times)*1000:.2f} ms/image")
        print(f"  p95 latency:    {np.percentile(times, 95)*1000:.2f} ms/image")


if __name__ == "__main__":
    eval_ensemble_on_testset()