# -*- coding: utf-8 -*-
"""Fig 6: confusion matrices for original vs hybrid test sets across models.
Deep models: reconstructed from self-consistent aggregate precision/recall
using the true labeled counts (P=1387 fraud, N=2548). LLM-ICL: computed from
real per-sample ground-truth/prediction logs (N=500, 250 pos / 250 neg).
Backend: Python (matplotlib) -- exclusive.
"""
import os, numpy as np, pandas as pd
import matplotlib, matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "Arial", "DejaVu Sans"],
    "axes.unicode_minus": False, "svg.fonttype": "none", "pdf.fonttype": 42,
    "font.size": 9, "axes.linewidth": 0.9,
})
PALETTE = {"blue_main":"#0F4D92","blue_secondary":"#3775BA","neutral_dark":"#4D4D4D"}
ROOT = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(ROOT, "results"); OUT = os.path.join(ROOT, "figures")
os.makedirs(OUT, exist_ok=True)

P_FRAUD, N_DEEP = 1387, 2548  # true labeled counts in each deep test set
TEST_ORDER = ["original", "hybrid"]
SETS_SHOW = ["original", "hybrid"]

# ---- deep-model reconstruction from aggregate precision/recall ----
def deep_cm(csv, test_set):
    df = pd.read_csv(csv).set_index("test_set")
    R = float(df.loc[test_set, "recall"]); Pr = float(df.loc[test_set, "precision"])
    TP = int(round(R * P_FRAUD)); FN = P_FRAUD - TP
    FP = int(round(TP * (1.0/Pr - 1.0))); TN = N_DEEP - P_FRAUD - FP
    return np.array([[TN, FP],[FN, TP]])  # rows=true, cols=pred

deep_csv = {"ChineseBERT": os.path.join(RES,"chinesebert","chinesebert_metrics_summary.csv"),
            "BERT": os.path.join(RES,"bert","bert_metrics_summary.csv"),
            "Transformer": os.path.join(RES,"transformer","transformer_metrics_summary.csv")}

# ---- LLM-ICL real confusion matrices from detail logs ----
def llm_cm(test_set):
    f = os.path.join(RES,"llm_response_log",
                     f"llm_detail_icl_deepseek-v4-flash_{test_set}_response_log.csv")
    df = pd.read_csv(f)
    gt = df["gt_is_fraud"].astype(int).values
    pr = df["pred_is_fraud"].astype(int).values
    TP = int(((gt==1)&(pr==1)).sum()); TN = int(((gt==0)&(pr==0)).sum())
    FP = int(((gt==0)&(pr==1)).sum()); FN = int(((gt==1)&(pr==0)).sum())
    return np.array([[TN, FP],[FN, TP]])

models = ["ChineseBERT","BERT","Transformer","LLM-ICL"]
# rows of the figure = test sets (original, hybrid); cols = models
cms = {}
for m in models:
    for s in SETS_SHOW:
        if m == "LLM-ICL":
            cms[(s,m)] = llm_cm(s)
        else:
            cms[(s,m)] = deep_cm(deep_csv[m], s)

cmap = LinearSegmentedColormap.from_list("cm", ["#FFFFFF", PALETTE["blue_secondary"], PALETTE["blue_main"]])
fig, axes = plt.subplots(2, 4, figsize=(10.5, 5.2))
for i, s in enumerate(SETS_SHOW):
    for j, m in enumerate(models):
        ax = axes[i, j]
        cm = cms[(s, m)]
        cm_norm = cm / cm.sum(axis=1, keepdims=True) * 100  # row-normalized (% of true class)
        im = ax.imshow(cm_norm, cmap=cmap, vmin=0, vmax=100, aspect="auto")
        labels = [["TN","FP"],["FN","TP"]]
        for a in range(2):
            for b in range(2):
                pct = cm_norm[a, b]
                cnt = cm[a, b]
                col = "white" if pct > 55 else PALETTE["neutral_dark"]
                ax.text(b, a-0.12, f"{pct:.1f}%", ha="center", va="center", fontsize=8.5, color=col, fontweight="bold")
                ax.text(b, a+0.22, f"({cnt})", ha="center", va="center", fontsize=6.5, color=col)
        ax.set_xticks([0,1]); ax.set_xticklabels(["正常","欺诈"], fontsize=7.5)
        ax.set_yticks([0,1]); ax.set_yticklabels(["正常","欺诈"], fontsize=7.5)
        if j == 0:
            ax.set_ylabel(f"真实标签\n({'Test' if s=='original' else 'Test_hybrid'})", fontsize=8.5)
        if i == 0:
            ax.set_title(m, fontsize=9.5, fontweight="bold")
        ax.set_xlabel("预测标签", fontsize=7.5)
        for sp in ax.spines.values(): sp.set_visible(False)
        ax.tick_params(length=0)

fig.suptitle("混淆矩阵：原始测试集 vs 混合策略测试集（行归一化为真实类别占比）",
             fontsize=11, fontweight="bold", y=0.99)
fig.tight_layout(rect=[0,0,1,0.96])
for ext in ("svg","pdf","png"):
    fig.savefig(os.path.join(OUT, f"fig6_confusion.{ext}"),
                dpi=300 if ext=="png" else None, bbox_inches="tight")
plt.close(fig)

# print summary of FN/FP shift
print("Confusion-matrix summary (FN=漏报, FP=误报):")
for m in models:
    o = cms[("original",m)]; h = cms[("hybrid",m)]
    print(f"  {m:12s} original: FN={o[1,0]:4d} FP={o[0,1]:4d} | hybrid: FN={h[1,0]:4d} FP={h[0,1]:4d}")
print("Fig6 written.")
