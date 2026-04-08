"""
evaluate.py
-----------
Levenshtein similarity + Precision / Recall / F1 (Macro & Micro)
"""

import json
import os

import Levenshtein
import matplotlib.pyplot as plt
import pandas as pd


def levenshtein_sim(a, b) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return Levenshtein.ratio(str(a), str(b))


def flatten_json(data, prefix: str = "") -> dict:
    """Flatten nested JSON → {field_path: value}"""
    items = {}
    if isinstance(data, dict):
        for k, v in data.items():
            items.update(flatten_json(v, f"{prefix}.{k}" if prefix else k))
    elif isinstance(data, list):
        for i, v in enumerate(data):
            items.update(flatten_json(v, f"{prefix}[{i}]"))
    else:
        items[prefix] = str(data) if data is not None else ""
    return items


def compute_doc_metrics(predicted: dict, ground_truth: dict, threshold: float = 0.90):
    """คำนวณ P/R/F1 สำหรับ 1 document"""
    pred_flat = flatten_json(predicted)
    gt_flat   = flatten_json(ground_truth)
    gt_keys   = list(gt_flat.keys())
    matched   = set()
    TP = 0

    for p_val in pred_flat.values():
        best_sim, best_key = 0.0, None
        for g_key in gt_keys:
            if g_key in matched:
                continue
            sim = levenshtein_sim(p_val, gt_flat[g_key])
            if sim > best_sim:
                best_sim, best_key = sim, g_key
        if best_sim >= threshold and best_key:
            TP += 1
            matched.add(best_key)

    FP = len(pred_flat) - TP
    FN = len(gt_flat)   - TP
    P  = TP / (TP + FP) if (TP + FP) > 0 else 0.0
    R  = TP / (TP + FN) if (TP + FN) > 0 else 0.0
    F1 = 2 * P * R / (P + R) if (P + R) > 0 else 0.0
    return P, R, F1, TP, FP, FN


def evaluate_folder(folder, predictions, gt_dir, threshold=0.90):
    """ประเมิน predictions ทั้งโฟลเดอร์"""
    TP_m = FP_m = FN_m = 0
    sp = sr = sf = 0.0
    n = 0

    for img_name, pred_json in predictions.items():
        gt_path = os.path.join(gt_dir, img_name.replace(".png", ".json"))
        if not os.path.exists(gt_path):
            continue
        with open(gt_path, "r", encoding="utf-8") as f:
            gt = json.load(f)
        P, R, F1, tp, fp, fn = compute_doc_metrics(pred_json, gt, threshold)
        sp += P; sr += R; sf += F1
        TP_m += tp; FP_m += fp; FN_m += fn
        n += 1

    if n == 0:
        return {}

    micro_p = TP_m / (TP_m + FP_m) if (TP_m + FP_m) > 0 else 0.0
    micro_r = TP_m / (TP_m + FN_m) if (TP_m + FN_m) > 0 else 0.0
    micro_f = 2 * micro_p * micro_r / (micro_p + micro_r) if (micro_p + micro_r) > 0 else 0.0

    return {
        "Folder": folder, "#Doc": n,
        "Macro Precision": round(sp/n, 4), "Macro Recall": round(sr/n, 4), "Macro F1": round(sf/n, 4),
        "Micro Precision": round(micro_p, 4), "Micro Recall": round(micro_r, 4), "Micro F1": round(micro_f, 4),
    }


def make_report(report: list, output_dir: str = "outputs") -> pd.DataFrame:
    """สร้าง DataFrame + บันทึก CSV + plot"""
    os.makedirs(output_dir, exist_ok=True)
    cols = ["Folder", "#Doc", "Macro Precision", "Macro Recall", "Macro F1",
            "Micro Precision", "Micro Recall", "Micro F1"]
    df = pd.DataFrame(report, columns=cols)
    print("\n" + "=" * 70)
    print(df.to_string(index=False))
    df.to_csv(os.path.join(output_dir, "evaluation_summary.csv"), index=False)
    _plot_f1(df, "Macro F1", "steelblue",   os.path.join(output_dir, "macro_f1.png"))
    _plot_f1(df, "Micro F1", "darkorange",  os.path.join(output_dir, "micro_f1.png"))
    _plot_compare(df, os.path.join(output_dir, "macro_vs_micro_f1.png"))
    return df


def _plot_f1(df, metric, color, path):
    plt.figure(figsize=(10, 6))
    plt.bar(df["Folder"], df[metric], color=color)
    plt.title(f"{metric} per Folder"); plt.ylabel("F1"); plt.ylim(0, 1)
    plt.grid(axis="y", linestyle="--", alpha=0.5); plt.xticks(rotation=15)
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()
    print(f"📊 Saved → {path}")


def _plot_compare(df, path):
    import numpy as np
    x, w = np.arange(len(df)), 0.35
    plt.figure(figsize=(10, 6))
    plt.bar(x - w/2, df["Macro F1"], w, label="Macro F1")
    plt.bar(x + w/2, df["Micro F1"],  w, label="Micro F1")
    plt.xticks(x, df["Folder"], rotation=15); plt.ylabel("F1"); plt.ylim(0, 1)
    plt.title("Macro vs Micro F1"); plt.legend()
    plt.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()
    print(f"📊 Saved → {path}")
