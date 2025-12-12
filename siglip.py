import os
import io
import tarfile
from tqdm import tqdm
from PIL import Image
from realutils.metrics.siglip import classify_with_siglip

TAR_PATH = "data/zip1.tar"
OUTPUT_ROOT = "output_siglip"       # 输出根目录
DIR_ANIME = os.path.join(OUTPUT_ROOT, "anime")
DIR_REAL = os.path.join(OUTPUT_ROOT, "real")

os.makedirs(DIR_ANIME, exist_ok=True)
os.makedirs(DIR_REAL, exist_ok=True)

TEXTS = [
    "anime screenshots or frames",            # 0
    "illustrations",                          # 1
    "manga panels or pages",                  # 2
    "real-life photographs",                  # 3
    "cosplay photos",                         # 4
    "figurine or model photographs",          # 5
    "anything non-illustration and non-anime" # 6
]


def main():
    with tarfile.open(TAR_PATH, "r") as tar:
        members = [
            m for m in tar
            if m.isfile() and m.name.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))
        ]

        for member in tqdm(members, desc="Classifying images from tar"):
            filename = os.path.basename(member.name)

            f = tar.extractfile(member)
            if f is None:
                continue

            img_bytes = f.read()
            if not img_bytes:
                continue

            img = Image.open(io.BytesIO(img_bytes)).convert("RGB")

            # 3. 调用 SigLIP 计算相似度
            sims = classify_with_siglip(
                images=[img],      # 不能传 bytes，要传 PIL.Image 或路径
                texts=TEXTS,       # 注意参数名是 texts，不是 textx
                fmt="similarities" # 返回 (N_images, N_texts) 的相似度矩阵
            )

            sim_vec = sims[0]          # shape: (7,)
            max_idx = int(sim_vec.argmax())

            # 前 3 个文本 → anime，后 4 个 → real
            if max_idx <= 2:
                save_dir = DIR_ANIME
            else:
                save_dir = DIR_REAL

            save_path = os.path.join(save_dir, filename)

            # 4. 用原始 bytes 原样写出，不重编码
            with open(save_path, "wb") as out:
                out.write(img_bytes)


if __name__ == "__main__":
    main()