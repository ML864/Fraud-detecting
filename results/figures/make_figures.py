# -*- coding: utf-8 -*-
"""Result-analysis figures for the telecom-fraud robustness project.
Backend: Python (matplotlib + seaborn) -- exclusive for all drawing/export/QA.
Reads experiment CSVs from ./results and writes publication figures to ./figures.
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

# ---------------- style ----------------
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "Arial", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "svg.fonttype": "none",      # editable text in SVG
    "pdf.fonttype": 42,          # editable TrueType text in PDF
    "font.size": 9,
    "axes.linewidth": 0.9,
    "axes.spines.right": False,
    "axes.spines.top": False,
    "legend.frameon": False,
})

PALETTE = {
    "blue_main": "#0F4D92", "blue_secondary": "#3775BA",
    "teal": "#42949E", "violet": "#9A4D8E",
    "red_strong": "#B64342", "green_strong": "#2E9E44",
    "neutral_light": "#CFCECE", "neutral_mid": "#767676",
    "neutral_dark": "#4D4D4D", "neutral_black": "#272727",
    "gold": "#E2A93B",
}

ROOT = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(ROOT, "results")
OUT = os.path.join(ROOT, "figures")
os.makedirs(OUT, exist_ok=True)

TEST_ORDER = ["original", "trust", "urgency", "emotion", "hybrid"]
TEST_LABELS = ["原始\nTest", "建立信用\nTest_trust", "制造紧迫感\nTest_urgency",
               "情感操控\nTest_emotion", "混合策略\nTest_hybrid"]
TEST_LABELS_FLAT = ["Test", "Test_trust", "Test_urgency", "Test_emotion", "Test_hybrid"]

# ---------------- load data ----------------
bert = pd.read_csv(os.path.join(RES, "bert", "bert_metrics_summary.csv"))
cbert = pd.read_csv(os.path.join(RES, "chinesebert", "chinesebert_metrics_summary.csv"))
trans = pd.read_csv(os.path.join(RES, "transformer", "transformer_metrics_summary.csv"))

def f1_series(df):
    s = df.set_index("test_set").loc[TEST_ORDER, "f1"].values.astype(float)
    return s

deep = {
    "ChineseBERT": {"f1": f1_series(cbert), "p": cbert.set_index("test_set").loc[TEST_ORDER, "precision"].values.astype(float),
                    "r": cbert.set_index("test_set").loc[TEST_ORDER, "recall"].values.astype(float),
                    "color": PALETTE["blue_main"]},
    "BERT": {"f1": f1_series(bert), "p": bert.set_index("test_set").loc[TEST_ORDER, "precision"].values.astype(float),
             "r": bert.set_index("test_set").loc[TEST_ORDER, "recall"].values.astype(float),
             "color": PALETTE["teal"]},
    "Transformer": {"f1": f1_series(trans), "p": trans.set_index("test_set").loc[TEST_ORDER, "precision"].values.astype(float),
                    "r": trans.set_index("test_set").loc[TEST_ORDER, "recall"].values.astype(float),
                    "color": PALETTE["neutral_mid"]},
}

# training logs
def load_log(name):
    return pd.read_csv(os.path.join(RES, name, f"{name}_training_log.csv"))
logs = {"ChineseBERT": load_log("chinesebert"), "BERT": load_log("bert"), "Transformer": load_log("transformer")}

# LLM summaries
def load_llm(fname):
    df = pd.read_csv(os.path.join(RES, "llm", fname), encoding="utf-8-sig")
    return df.set_index("test_set").loc[TEST_ORDER]
llm_icl = load_llm("llm_icl_deepseek-v4-flash_multi_task_summary.csv")
llm_zs_flash = load_llm("llm_zero-shot_deepseek-v4-flash_multi_task_summary.csv")
llm_zs_pro = load_llm("llm_zero-shot_deepseek-v4-pro_multi_task_summary.csv")

llm_configs = {
    "ICL (DeepSeek-v4-flash)": {"f1": llm_icl["fraud_f1_macro"].values.astype(float),
                                "color": PALETTE["blue_main"]},
    "Zero-shot (DeepSeek-v4-flash)": {"f1": llm_zs_flash["fraud_f1_macro"].values.astype(float),
                                      "color": PALETTE["gold"]},
    "Zero-shot (DeepSeek-v4-pro)": {"f1": llm_zs_pro["fraud_f1_macro"].values.astype(float),
                                    "color": PALETTE["red_strong"]},
}

# ============================================================
# Fig 1 (hero): deep-model robustness across test sets + F1 drop
# ============================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.8), gridspec_kw={"width_ratios": [1.7, 1]})

x = np.arange(len(TEST_ORDER))
# panel a: line
for name, d in deep.items():
    lw = 2.6 if name == "ChineseBERT" else 1.8
    ms = 8 if name == "ChineseBERT" else 6
    z = 5 if name == "ChineseBERT" else 3
    ax1.plot(x, d["f1"], marker="o", ms=ms, lw=lw, color=d["color"], label=name, zorder=z)
    # annotate hybrid (rightmost) endpoints only -- the key comparison
    ax1.annotate(f"{d['f1'][-1]:.3f}", (x[-1], d["f1"][-1]), textcoords="offset points",
                 xytext=(5, 0), ha="left", va="center", fontsize=7.5, color=d["color"],
                 fontweight="bold" if name == "ChineseBERT" else "normal")
ax1.set_xticks(x)
ax1.set_xticklabels(TEST_LABELS, fontsize=7.5)
ax1.set_ylabel("宏平均 F1-score")
ax1.set_ylim(0.82, 0.99)
ax1.set_title("a  深度模型在各测试集上的欺诈检测 F1", loc="left", fontweight="bold", fontsize=10)
ax1.legend(loc="lower left", fontsize=8)
ax1.grid(axis="y", ls=":", lw=0.5, alpha=0.6)

# panel b: F1 drop original -> hybrid
names = list(deep.keys())
drops = [deep[n]["f1"][0] - deep[n]["f1"][-1] for n in names]
colors_b = [PALETTE["red_strong"] if n != "ChineseBERT" else PALETTE["green_strong"] for n in names]
bars = ax2.barh(names, drops, color=colors_b, edgecolor="black", lw=0.6, height=0.55)
for bar, v, n in zip(bars, drops, names):
    tc = PALETTE["green_strong"] if n == "ChineseBERT" else PALETTE["red_strong"]
    ax2.text(v + 0.003, bar.get_y() + bar.get_height() / 2, f"-{v:.3f}",
             va="center", ha="left", fontsize=8.5, fontweight="bold", color=tc)
ax2.set_xlabel("F1 衰减量 (原始 → 混合策略)")
ax2.set_title("b  鲁棒性衰减", loc="left", fontweight="bold", fontsize=10)
ax2.set_xlim(0, max(drops) * 1.35)
ax2.invert_yaxis()
ax2.grid(axis="x", ls=":", lw=0.5, alpha=0.6)

fig.tight_layout(pad=1.2)
fig.savefig(os.path.join(OUT, "fig1_robustness.svg"), bbox_inches="tight")
fig.savefig(os.path.join(OUT, "fig1_robustness.pdf"), bbox_inches="tight")
fig.savefig(os.path.join(OUT, "fig1_robustness.png"), dpi=300, bbox_inches="tight")
plt.close(fig)

# ============================================================
# Fig 2: training dynamics (2 rows x 3 cols)
# ============================================================
fig, axes = plt.subplots(2, 3, figsize=(9.2, 5.0), sharex=True)
for j, (name, df) in enumerate(logs.items()):
    ep = df["epoch"].values
    # row 0: loss
    ax = axes[0, j]
    ax.plot(ep, df["train_loss"], "-o", ms=4, lw=1.6, color=PALETTE["neutral_dark"], label="训练")
    ax.plot(ep, df["val_loss"], "-s", ms=4, lw=1.6, color=PALETTE["red_strong"], label="验证")
    ax.set_title(name, fontsize=10, fontweight="bold")
    if j == 0:
        ax.set_ylabel("Loss")
        ax.legend(fontsize=7.5, loc="upper right")
    ax.grid(axis="y", ls=":", lw=0.5, alpha=0.6)
    # row 1: macro-F1
    ax = axes[1, j]
    ax.plot(ep, df["train_f1"], "-o", ms=4, lw=1.6, color=PALETTE["neutral_dark"], label="训练 F1")
    ax.plot(ep, df["val_f1"], "-s", ms=4, lw=1.6, color=PALETTE["blue_main"], label="验证 F1")
    ax.set_xlabel("Epoch")
    if j == 0:
        ax.set_ylabel("宏平均 F1")
        ax.legend(fontsize=7.5, loc="lower right")
    ax.grid(axis="y", ls=":", lw=0.5, alpha=0.6)
    # mark best val F1
    bi = int(np.argmax(df["val_f1"].values))
    ax.scatter(ep[bi], df["val_f1"].values[bi], s=70, facecolor="none",
               edgecolor=PALETTE["green_strong"], lw=1.8, zorder=5)
axes[0, 0].set_xticks(logs["BERT"]["epoch"].values)
axes[1, 0].set_xticks(logs["BERT"]["epoch"].values)
fig.suptitle("三个深度模型的训练动态（5 个 Epoch）", fontsize=11, fontweight="bold", y=0.99)
fig.tight_layout(rect=[0, 0, 1, 0.97])
fig.savefig(os.path.join(OUT, "fig2_training.svg"), bbox_inches="tight")
fig.savefig(os.path.join(OUT, "fig2_training.pdf"), bbox_inches="tight")
fig.savefig(os.path.join(OUT, "fig2_training.png"), dpi=300, bbox_inches="tight")
plt.close(fig)

# ============================================================
# Fig 3: LLM inference-mode comparison
# ============================================================
fig, ax = plt.subplots(figsize=(7.2, 3.8))
x = np.arange(len(TEST_ORDER))
for name, d in llm_configs.items():
    lw = 2.6 if name.startswith("ICL") else 1.8
    ms = 8 if name.startswith("ICL") else 6
    z = 5 if name.startswith("ICL") else 3
    ax.plot(x, d["f1"], marker="o", ms=ms, lw=lw, color=d["color"], label=name, zorder=z)
    ax.annotate(f"{d['f1'][-1]:.3f}", (x[-1], d["f1"][-1]), textcoords="offset points",
                xytext=(4, 0), ha="left", fontsize=8, color=d["color"],
                fontweight="bold" if name.startswith("ICL") else "normal")
ax.set_xticks(x)
ax.set_xticklabels(TEST_LABELS, fontsize=8)
ax.set_ylabel("宏平均 F1-score")
ax.set_ylim(0.30, 1.0)
ax.set_xlim(-0.35, 4.95)
ax.set_title("大语言模型三种推理模式在各测试集上的 F1", loc="left", fontweight="bold", fontsize=10)
ax.legend(loc="lower left", fontsize=8)
ax.grid(axis="y", ls=":", lw=0.5, alpha=0.6)
# annotate ICL vs zero-shot gap on hybrid
gap = llm_icl["fraud_f1_macro"].values[-1] - llm_zs_flash["fraud_f1_macro"].values[-1]
ax.annotate("", xy=(x[-1] + 0.12, llm_icl["fraud_f1_macro"].values[-1]),
            xytext=(x[-1] + 0.12, llm_zs_flash["fraud_f1_macro"].values[-1]),
            arrowprops=dict(arrowstyle="<->", color=PALETTE["neutral_dark"], lw=1.0))
ax.text(x[-1] + 0.18, (llm_icl["fraud_f1_macro"].values[-1] + llm_zs_flash["fraud_f1_macro"].values[-1]) / 2,
        f"ICL 增益\n+{gap:.2f}", fontsize=7.5, color=PALETTE["neutral_dark"], va="center")
fig.tight_layout(pad=1.0)
fig.savefig(os.path.join(OUT, "fig3_llm.svg"), bbox_inches="tight")
fig.savefig(os.path.join(OUT, "fig3_llm.pdf"), bbox_inches="tight")
fig.savefig(os.path.join(OUT, "fig3_llm.png"), dpi=300, bbox_inches="tight")
plt.close(fig)

# ============================================================
# Fig 4: per-fraud-subtype F1 heatmap (ICL-flash)
# ============================================================
fraud_types = ["客服诈骗", "银行诈骗", "钓鱼诈骗", "绑架诈骗", "投资诈骗", "身份盗窃", "彩票诈骗"]
ft_cols = [f"{t}_F1" for t in fraud_types]
mat = llm_icl[ft_cols].values.astype(float)  # rows: test sets (5), cols: fraud types (7)

cmap = LinearSegmentedColormap.from_list("rob", ["#FFFFFF", PALETTE["blue_secondary"], PALETTE["blue_main"]])
fig, ax = plt.subplots(figsize=(8.2, 3.6))
im = ax.imshow(mat, cmap=cmap, aspect="auto", vmin=0, vmax=1)
for i in range(mat.shape[0]):
    for j in range(mat.shape[1]):
        v = mat[i, j]
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7.5,
                color="white" if v > 0.55 else PALETTE["neutral_black"])
ax.set_xticks(range(len(fraud_types)))
ax.set_xticklabels(fraud_types, rotation=25, ha="right", fontsize=8)
ax.set_yticks(range(len(TEST_ORDER)))
ax.set_yticklabels(TEST_LABELS_FLAT, fontsize=8)
ax.set_title("ICL(DeepSeek-v4-flash) 在 7 类欺诈子类型上的 F1", loc="left", fontweight="bold", fontsize=10)
cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
cb.set_label("F1-score", fontsize=8)
cb.ax.tick_params(labelsize=7)
ax.set_frame_on(False)
fig.tight_layout(pad=1.0)
fig.savefig(os.path.join(OUT, "fig4_fraudtype_heatmap.svg"), bbox_inches="tight")
fig.savefig(os.path.join(OUT, "fig4_fraudtype_heatmap.pdf"), bbox_inches="tight")
fig.savefig(os.path.join(OUT, "fig4_fraudtype_heatmap.png"), dpi=300, bbox_inches="tight")
plt.close(fig)

# ============================================================
# Fig 5: multi-metric (P/R/F1) on hybrid set, all models
# ============================================================
# deep models on hybrid (index -1); LLM-ICL on hybrid
groups = ["ChineseBERT", "BERT", "Transformer", "LLM-ICL\n(flash)"]
metrics = ["精确率", "召回率", "F1"]
vals = np.array([
    [deep["ChineseBERT"]["p"][-1], deep["ChineseBERT"]["r"][-1], deep["ChineseBERT"]["f1"][-1]],
    [deep["BERT"]["p"][-1], deep["BERT"]["r"][-1], deep["BERT"]["f1"][-1]],
    [deep["Transformer"]["p"][-1], deep["Transformer"]["r"][-1], deep["Transformer"]["f1"][-1]],
    [float(llm_icl["fraud_precision"].values[-1]), float(llm_icl["fraud_recall"].values[-1]),
     float(llm_icl["fraud_f1_macro"].values[-1])],
])
mcolors = [PALETTE["blue_secondary"], PALETTE["red_strong"], PALETTE["neutral_black"]]

fig, ax = plt.subplots(figsize=(7.2, 3.8))
x = np.arange(len(groups))
w = 0.25
for k, (m, c) in enumerate(zip(metrics, mcolors)):
    bars = ax.bar(x + (k - 1) * w, vals[:, k], width=w, color=c, edgecolor="black", lw=0.5, label=m)
    for b, v in zip(bars, vals[:, k]):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.008, f"{v:.3f}",
                ha="center", va="bottom", fontsize=7)
ax.set_xticks(x)
ax.set_xticklabels(groups, fontsize=8.5)
ax.set_ylabel("指标值")
ax.set_ylim(0, 1.08)
ax.set_title("混合策略测试集 (Test_hybrid) 上各模型的精确率 / 召回率 / F1", loc="left", fontweight="bold", fontsize=10)
ax.legend(loc="upper right", fontsize=8, ncol=3)
ax.grid(axis="y", ls=":", lw=0.5, alpha=0.6)
fig.tight_layout(pad=1.0)
fig.savefig(os.path.join(OUT, "fig5_multimetric_hybrid.svg"), bbox_inches="tight")
fig.savefig(os.path.join(OUT, "fig5_multimetric_hybrid.pdf"), bbox_inches="tight")
fig.savefig(os.path.join(OUT, "fig5_multimetric_hybrid.png"), dpi=300, bbox_inches="tight")
plt.close(fig)

print("Done. Figures written to:", OUT)
for f in sorted(os.listdir(OUT)):
    print("  ", f)
