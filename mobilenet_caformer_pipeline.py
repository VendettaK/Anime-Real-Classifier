import os
import io
import tarfile
import time

import numpy as np
import onnxruntime as ort
from PIL import Image
from tqdm import tqdm

TAR_PATH = "data/zip1.tar"

FAST_ONNX = "mobilenetv3_v0_dist/model.onnx"  
SLOW_ONNX = "caformer_s36_v0/model.onnx"  

OUTPUT_ROOT = "output_ensemble"
DIR_ANIME = os.path.join(OUTPUT_ROOT, "anime")
DIR_REAL = os.path.join(OUTPUT_ROOT, "real")

os.makedirs(DIR_ANIME, exist_ok=True)
os.makedirs(DIR_REAL, exist_ok=True)

LABELS = ["anime", "real"]

INPUT_SIZE_FAST = 224    
INPUT_SIZE_SLOW = 384     

FAST_CONF_THRESHOLD = 0.7

ONNX_PROVIDERS = ["CPUExecutionProvider"]


def load_session(onnx_path: str) -> ort.InferenceSession:
    session = ort.InferenceSession(
        onnx_path,
        providers=ONNX_PROVIDERS,
    )
    return session


def preprocess(img_bytes: bytes, input_size: int) -> np.ndarray:
    img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    img = img.resize((input_size, input_size), Image.BICUBIC)

    arr = np.asarray(img).astype("float32") / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype="float32")
    std = np.array([0.229, 0.224, 0.225], dtype="float32")
    arr = (arr - mean) / std

    # HWC -> CHW
    arr = np.transpose(arr, (2, 0, 1))

    arr = np.expand_dims(arr, axis=0)  # (1, 3, H, W)
    return arr


def softmax(x: np.ndarray) -> np.ndarray:
    x = x - np.max(x)
    e = np.exp(x)
    return e / e.sum()


def predict_probs(session: ort.InferenceSession,
                  img_bytes: bytes,
                  input_size: int) -> np.ndarray:
    x = preprocess(img_bytes, input_size)
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name
    logits = session.run([output_name], {input_name: x})[0]  # (1, 2)
    probs = softmax(logits[0])
    return probs  


def build_ensemble_predictor():
    print("Loading FAST (MobileNet) model...")
    sess_fast = load_session(FAST_ONNX)
    print("Loading SLOW (Caformer) model...")
    sess_slow = load_session(SLOW_ONNX)

    def predict_ensemble(img_bytes: bytes,
                         th_fast: float = FAST_CONF_THRESHOLD):
        probs_fast = predict_probs(sess_fast, img_bytes, INPUT_SIZE_FAST)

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
            return label_fast, {
                "fast_probs": probs_fast,
                "slow_probs": None,
                "use_slow": False,
                "conf_fast": conf_fast,
            }

        probs_slow = predict_probs(sess_slow, img_bytes, INPUT_SIZE_SLOW)

        label_slow = LABELS[int(probs_slow.argmax())]

        return label_slow, {
            "fast_probs": probs_fast,
            "slow_probs": probs_slow,
            "use_slow": True,
            "conf_fast": conf_fast,
        }

    return predict_ensemble

def main():
    predict_ensemble = build_ensemble_predictor()

    total = 0
    count_anime = 0
    count_real = 0
    count_unknown = 0
    count_use_slow = 0

    start_time = time.time()

    with tarfile.open(TAR_PATH, "r") as tar:
        members = [
            m for m in tar
            if m.isfile() and m.name.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))
        ]

        print(f"Found {len(members)} image files in {TAR_PATH}.")

        for member in tqdm(members, desc="Classifying images"):
            filename = os.path.basename(member.name)

            f = tar.extractfile(member)
            if f is None:
                continue

            img_bytes = f.read()
            if not img_bytes:
                continue

            total += 1

            label, info = predict_ensemble(img_bytes)
            use_slow = info.get("use_slow", False)

            if use_slow:
                count_use_slow += 1

            if label == "anime":
                save_dir = DIR_ANIME
                count_anime += 1
            elif label == "real":
                save_dir = DIR_REAL
                count_real += 1

            save_path = os.path.join(save_dir, filename)

            with open(save_path, "wb") as out_f:
                out_f.write(img_bytes)

    end_time = time.time()
    elapsed = end_time - start_time

    print("\n==== DONE ====")
    print(f"Total images processed: {total}")
    print(f"  anime   : {count_anime}")
    print(f"  real    : {count_real}")
    print(f"  unknown : {count_unknown}")
    print(f"Slow model (Caformer) used on {count_use_slow}/{total} "
          f"({(count_use_slow/total*100 if total>0 else 0):.2f}%) images "
          f"with FAST_CONF_THRESHOLD={FAST_CONF_THRESHOLD}")
    print(f"Total time: {elapsed:.2f} s")
    if total > 0:
        print(f"Average time per image: {elapsed/total*1000:.2f} ms")


if __name__ == "__main__":
    main()