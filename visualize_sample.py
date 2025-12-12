import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

CSV_PATH = "test_final_qwen.csv"   
COL_IMG = "new_path"              
COL_PSEUDO = "pseudo_label"       
COL_QWEN = "qwen_label"        

OUT_DIR = "stats_figs"     
os.makedirs(OUT_DIR, exist_ok=True)

def plot_qwen_label_distribution(df):
    """Qwen 标签分布柱状图"""
    counts = df[COL_QWEN].value_counts().sort_index()

    plt.figure(figsize=(6, 4))
    plt.bar(counts.index, counts.values)
    plt.title("Qwen Label Distribution")
    plt.xlabel("Qwen label")
    plt.ylabel("Count")
    for i, v in enumerate(counts.values):
        plt.text(i, v, str(v), ha="center", va="bottom")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "qwen_label_distribution.png"), dpi=200)
    plt.close()



def main():
    df = pd.read_csv(CSV_PATH)
    print(f"Loaded {len(df)} rows from {CSV_PATH}")

    # 只保留 qwen_label 非空的
    df = df[df[COL_QWEN].notna()].copy()
    df[COL_QWEN] = df[COL_QWEN].astype(str).str.lower().str.strip()
    if COL_PSEUDO in df.columns:
        df[COL_PSEUDO] = df[COL_PSEUDO].astype(str).str.lower().str.strip()

    print("Value counts of Qwen labels:")
    print(df[COL_QWEN].value_counts())

    plot_qwen_label_distribution(df)

    print(f"All figures saved under: {OUT_DIR}")


if __name__ == "__main__":
    main()