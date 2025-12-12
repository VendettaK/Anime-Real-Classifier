import os
import tarfile
import base64
import json
from pathlib import Path

import requests
from tqdm import tqdm

TAR_PATH = "data/zip1.tar"          
OUTPUT_ROOT = "output_from_qwen"    
MODEL_NAME = "qwen3-vl"            
OLLAMA_API_URL = "http://localhost:11434/api/chat"

# 目标子目录
DIR_ANIME = os.path.join(OUTPUT_ROOT, "anime")
DIR_REAL = os.path.join(OUTPUT_ROOT, "real")
DIR_UNKNOWN = os.path.join(OUTPUT_ROOT, "unknown")  # 分类失败

os.makedirs(DIR_ANIME, exist_ok=True)
os.makedirs(DIR_REAL, exist_ok=True)
os.makedirs(DIR_UNKNOWN, exist_ok=True)

# =============== 调用 Qwen3-VL 的函数 ==================

SYSTEM_PROMPT = (
    "You are an image classifier.\n"
    "Your job is to decide whether the given image is ANIME-style or REAL-world photo.\n\n"
    "Definitions:\n"
    "- anime: anime screenshots/frames, illustrations, manga pages, comics, any 2D drawn style.\n"
    "- real: real-life photography, cosplay photos (real humans), figurine/model photography, "
    "or anything non-illustration and non-anime.\n\n"
    "Output format:\n"
    "You must respond with a single line of JSON ONLY, no extra text.\n"
    "Example:\n"
    "{\"style\": \"anime\"}\n"
    "or\n"
    "{\"style\": \"real\"}"
)


def classify_bytes_with_qwen(img_bytes: bytes, timeout: int = 60) -> str:
    """
    使用本地 Ollama + Qwen3-VL 对图片进行 anime/real 分类。
    返回 'anime' / 'real' / 'unknown'
    """
    img_b64 = base64.b64encode(img_bytes).decode("utf-8")

    payload = {
        "model": MODEL_NAME,
        "stream": False,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": "Classify this image as anime or real and output JSON.",
                # Ollama 多模态接口：images 为 base64 列表
                "images": [img_b64],
            },
        ],
    }

    try:
        resp = requests.post(OLLAMA_API_URL, json=payload, timeout=timeout)
        resp.raise_for_status()
        data = resp.json()

        raw_text = data["message"]["content"].strip()
        first_line = raw_text.splitlines()[0].strip()

        result = json.loads(first_line)
        style = str(result.get("style", "")).lower().strip()

        if style in ("anime", "real"):
            return style
        else:
            print(f"[WARN] Unexpected style: {style} | raw: {raw_text}")
            return "unknown"

    except Exception as e:
        print(f"[ERROR] Qwen classify failed: {e}")
        return "unknown"

def classify_path_with_qwen(img_path: str) -> str:
    try:
        with open(img_path, "rb") as f:
            img_bytes = f.read()
        if not img_bytes:
            return "unknown"
        return classify_bytes_with_qwen(img_bytes)
    except Exception as e:
        print(f"[ERROR] cannot read {img_path}: {e}")
        return "unknown"
    
# =============== 主 pipeline：从 tar 读取并分类保存 ==================

def main():
    # 打开 tar 包
    with tarfile.open(TAR_PATH, "r") as tar:
        members = [m for m in tar if m.isfile() and m.name.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))]

        print(f"Found {len(members)} image files in {TAR_PATH}.")

        for member in tqdm(members, desc="Classifying images from tar"):
            # 原始名字（tar 内可能带路径，用 basename 保留文件名）
            filename = os.path.basename(member.name)

            # 提取文件对象
            f = tar.extractfile(member)
            if f is None:
                continue

            img_bytes = f.read()
            if not img_bytes:
                continue

            # 调 Qwen3-VL 分类
            style = classify_bytes_with_qwen(img_bytes)

            # 决定保存路径
            if style == "anime":
                save_dir = DIR_ANIME
            elif style == "real":
                save_dir = DIR_REAL
            else:
                save_dir = DIR_UNKNOWN

            save_path = os.path.join(save_dir, filename)

            # 把原始二进制直接写入（保持 webp 原样，不重新编码）
            with open(save_path, "wb") as out_f:
                out_f.write(img_bytes)

            # 你也可以在这里打印一下：
            # print(f"{filename} -> {style} -> {save_path}")

    print("Done.")


if __name__ == "__main__":
    main()