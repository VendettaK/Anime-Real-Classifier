import os
import random
import shutil
import csv

DIR_ANIME = "output_siglip/anime"   # 你的anime目录
DIR_REAL = "output_siglip/real"     # 你的real目录

SAMPLES_PER_CLASS = 500

OUT_ROOT = "test_samples"  # 采样结果输出目录
OUT_ANIME = os.path.join(OUT_ROOT, "anime")
OUT_REAL = os.path.join(OUT_ROOT, "real")

CSV_PATH = os.path.join(OUT_ROOT, "test_list.csv")

IMG_EXTS = (".jpg", ".jpeg", ".png", ".webp")

RANDOM_SEED = 42
# ====================


def list_images(folder):
    return [
        os.path.join(folder, f)
        for f in os.listdir(folder)
        if f.lower().endswith(IMG_EXTS)
    ]


def main():
    random.seed(RANDOM_SEED)

    # 1. 列出两个目录里的所有图片
    anime_imgs = list_images(DIR_ANIME)
    real_imgs = list_images(DIR_REAL)

    print(f"Found {len(anime_imgs)} anime images, {len(real_imgs)} real images.")

    if len(anime_imgs) < SAMPLES_PER_CLASS:
        print(f"[WARN] anime图片不足 {SAMPLES_PER_CLASS} 张，将全部使用 {len(anime_imgs)} 张。")
        sample_anime = anime_imgs
    else:
        sample_anime = random.sample(anime_imgs, SAMPLES_PER_CLASS)

    if len(real_imgs) < SAMPLES_PER_CLASS:
        print(f"[WARN] real图片不足 {SAMPLES_PER_CLASS} 张，将全部使用 {len(real_imgs)} 张。")
        sample_real = real_imgs
    else:
        sample_real = random.sample(real_imgs, SAMPLES_PER_CLASS)

    # 2. 创建输出目录
    os.makedirs(OUT_ANIME, exist_ok=True)
    os.makedirs(OUT_REAL, exist_ok=True)

    # 3. 复制文件到新目录，并记录到CSV
    rows = []

    def copy_and_record(src_list, out_dir, pseudo_label):
        for src in src_list:
            fname = os.path.basename(src)
            dst = os.path.join(out_dir, fname)

            # 如果重名，可以在前面加前缀避免覆盖
            if os.path.exists(dst):
                name, ext = os.path.splitext(fname)
                dst = os.path.join(out_dir, f"{name}_dup{random.randint(0, 999999)}{ext}")

            shutil.copy2(src, dst)

            rows.append({
                "new_path": dst,
                "orig_path": src,
                "pseudo_label": pseudo_label,  # 只是来源标签，方便你后面分析
            })

    copy_and_record(sample_anime, OUT_ANIME, "anime")
    copy_and_record(sample_real, OUT_REAL, "real")

    # 4. 写出CSV，方便之后丢给Qwen3做标注
    with open(CSV_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["new_path", "orig_path", "pseudo_label"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"Done. Total sampled: {len(rows)} images.")
    print(f"Sampled images saved under: {OUT_ROOT}")
    print(f"List file: {CSV_PATH}")


if __name__ == "__main__":
    main()