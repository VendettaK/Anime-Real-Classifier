import pandas as pd
from tqdm import tqdm
from utils.qwen_vl_test import classify_path_with_qwen

CSV_IN = "test_samples/test_list.csv"        
CSV_OUT = "test_final_qwen.csv"   

COL_IMG = "new_path"            
COL_PSEUDO = "pseudo_label"       


def main():
    df = pd.read_csv(CSV_IN)
    print(f"Loaded {len(df)} samples from {CSV_IN}")

    qwen_labels = []

    for path in tqdm(df[COL_IMG].tolist(), desc="Labeling with Qwen3-VL"):
        label = classify_path_with_qwen(path)
        qwen_labels.append(label)

    df["qwen_label"] = qwen_labels

    df.to_csv(CSV_OUT, index=False, encoding="utf-8")
    print(f"Saved final test set with Qwen labels to: {CSV_OUT}")


if __name__ == "__main__":
    main()