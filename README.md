# 基于社会工程策略对通话数据改写与欺诈防御的探索

本项目以中文电话通话对话数据集为基础，借鉴 **Fraud-R1** 多轮欺诈防御评测框架，采用三种社会工程学策略（**建立信任 / 制造紧迫感 / 情感操控**）对原始测试集进行系统性改写，构建五份基准测试集；并在该基准下系统比较三类深度分类模型（自定义 Transformer、BERT、ChineseBERT）与 DeepSeek 大语言模型（zero-shot / ICL）在不同攻击维度下的防护能力差异与失效模式。

---

## 目录

- [研究背景与目标](#研究背景与目标)
- [数据集](#数据集)
- [项目结构](#项目结构)
- [环境配置](#环境配置)
- [使用方法](#使用方法)
- [配置说明](#配置说明)
- [实验结果](#实验结果)
- [已知问题](#已知问题)
- [参考文献](#参考文献)

---

## 研究背景与目标

传统电信欺诈检测多采用**单轮静态分类**范式，难以应对社会工程学攻击中“建立信用 → 情感操控 → 制造紧迫感”的梯次诱导话术，且在 ASR 转写噪声、对抗性文本变异下泛化能力不足。本项目核心不在于提出新的分类架构，而是：

1. 构建多策略社会工程学增强评估基准（原始 + 3 单一策略 + 1 综合策略 = 5 份测试集）；
2. 在统一评估口径下，考察传统深度分类模型与大语言模型在不同攻击策略维度下的防护能力差异与失效模式；
3. 为面向鲁棒防御机制的设计（多轮上下文建模、对抗训练、数据增强等）提供实证基础。

**核心任务：** 给定一段中文电话通话对话文本，模型需判定其是否为欺诈通话（二分类主任务），同时识别通话场景类别与欺诈细分类型（多分类辅助任务）。

---

## 数据集

原始数据为一份中文电话通话对话数据集，共 **17,040** 条对话样本，经清洗与标注校验后按约 **85:15** 划分：

| 数据集 | 平均文本长度（字符） | 数据量（行） | 缺失值（是否诈骗） | 缺失值（电话类型） |
|---|---|---|---|---|
| Train | 424.27 | 14,363 | 728 (5.07%) | 688 (4.79%) |
| Test（原始） | 394.46 | 2,677 | 129 (4.82%) | 109 (4.07%) |
| Test_trust | 552.32 | 2,677 | 129 (4.82%) | 109 (4.07%) |
| Test_emotion | 482.20 | 2,677 | 129 (4.82%) | 109 (4.07%) |
| Test_urgency | 435.13 | 2,677 | 129 (4.82%) | 109 (4.07%) |
| Test_hybrid | 632.45 | 2,677 | 129 (4.82%) | 109 (4.07%) |

- 欺诈样本占比约 **54%**，正负样本大致均衡；
- **训练集仅用于深度模型参数优化，不做任何社会工程学改写**；所有改写仅施加于测试集，以保证训练—测试分布偏移下泛化能力评估的有效性。

每条样本包含五个关键字段：

| 字段 | 说明 |
|---|---|
| `specific_dialogue_content` | 多轮对话文本（左方 Left / 右方 Right，预处理后统一为“客服:”/“客户:”前缀，轮间以 `[SEP]` 分隔） |
| `is_fraud` | 布尔型二分类标签，`True`=欺诈（1），`False`=正常（0） |
| `call_type` | 7 类通话场景：咨询客服 / 预约服务 / 外卖服务 / 打车服务 / 订餐服务 / 日常购物 / 交通咨询 |
| `fraud_type` | 7 类诈骗细分：客服诈骗 / 银行诈骗 / 钓鱼诈骗 / 绑架诈骗 / 投资诈骗 / 身份盗窃 / 彩票诈骗 |
| `interaction_strategy` | 5 类对话互动策略标签 |

**社会工程学改写策略**（以 DeepSeek-v4-pro 为改写引擎）：

- **建立信任（Trust-Building）** → `Test_trust`：在对话前段注入编造的官方机构背景与身份细节；
- **制造紧迫感（Urgency-Creating）** → `Test_urgency`：在对话中后段引入时间压力与不行动的负面后果；
- **情感操控（Emotional-Manipulation）** → `Test_emotion`：嵌入唤起同理心 / 信任感 / 责任感的情感说服内容；
- **综合策略（Hybrid）** → `Test_hybrid`：按“前段建立信任 → 中段情感操控 → 后段制造紧迫感”顺序融合三种策略。

---

## 项目结构

```
project/
├── main.py                         # CLI 入口：train / eval / llm_eval
├── requirements.txt                # 依赖环境
├── README.md
├── data/
│   ├── raw/                        # 原始数据 train.csv / test.csv
│   └── pro/                        # 社会工程学增强测试集
│       ├── test_trust.csv
│       ├── test_urgency.csv
│       ├── test_emotion.csv
│       └── test_hybrid.csv
├── src/
│   ├── __init__.py
│   ├── data_loader.py              # 自适应列对齐的 Dataset / DataLoader
│   ├── train.py                    # 深度模型训练流程（AMP + TensorBoard）
│   ├── evaluate.py                 # 本地模型评估入口
│   ├── data_pro/                   # 四种策略的测试集改写脚本（DeepSeek API）
│   │   ├── trust.py
│   │   ├── urgency.py
│   │   ├── emotion.py
│   │   └── hybrid.py
│   ├── models/
│   │   ├── transformer_model.py    # 自定义 2 层 Transformer 编码器分类器
│   │   ├── bert_model.py           # BERT / ChineseBERT（含多任务头）
│   │   └── llm_evaluator.py        # DeepSeek zero-shot / ICL 多线程评估
│   └── utils/
│       ├── config.py               # 全局配置（路径 / 超参 / API Key / 设备）
│       ├── metrics.py              # Accuracy / Precision / Recall / F1 / 混淆矩阵
├── models/                         # 训练保存的最优权重 best_{model}.pth
└── results/
    ├── bert/  chinesebert/  transformer/   # 各模型指标汇总 + 训练日志
    ├── llm/                          # LLM 多任务指标宽表
    ├── llm_response_log/             # LLM 逐样本响应明细日志
    └── figures/                      # 结果对比图 + 复现脚本
        ├── make_figures.py
        └── make_fig6_confusion.py
```

---

## 环境配置

> 开发与验证环境：Python 3.12 · Windows 11 · 单卡 GPU（CUDA）

```bash
# 1. 克隆仓库
git clone <repo-url>
cd project

# 2. （推荐）创建虚拟环境
python -m venv venv
# Windows
venv\Scripts\activate
# Linux / macOS
# source venv/bin/activate

# 3. 安装依赖
pip install -r requirements.txt
```

**模型权重下载：** 首次运行训练时，`transformers` 会自动从 HuggingFace Hub 拉取以下预训练权重：

- `bert-base-chinese`
- `shannonai/chinesebert-base`（ChineseBERT，依赖 `pypinyin`，已在 requirements 中列出）

如网络受限，请提前通过镜像或离线方式下载并放置至本地缓存目录。

---

## 使用方法

所有操作通过 `main.py` 统一入口完成：

```bash
python main.py <command> [options]
```

| 命令 | 说明 |
|---|---|
| `train` | 训练本地深度分类模型（transformer / bert / chinesebert） |
| `eval` | 加载已训练权重，在测试集上评估本地模型 |
| `llm_eval` | 调用 DeepSeek API 进行大模型 zero-shot / ICL 评估 |

### 1. 构建社会工程学增强测试集

> 一次性操作。仓库已附带 `data/pro/` 下的四份增强测试集，**无需重复执行**；如需自行复现改写流程：

```bash
# 以下脚本均从 data/raw/test.csv 读取，输出至 data/pro/
python src/data_pro/trust.py     # → test_trust.csv
python src/data_pro/urgency.py   # → test_urgency.csv
python src/data_pro/emotion.py   # → test_emotion.csv
python src/data_pro/hybrid.py    # → test_hybrid.csv
```

改写仅作用于 `is_fraud=True` 的欺诈样本，采用 20 线程并发调用 DeepSeek API。**运行前需在 `src/utils/config.py` 中配置有效的 `deepseek_api_key`。**

### 2. 训练深度分类模型

```bash
# 默认 BERT，训练 10 个 Epoch（实际论文采用 5 个 Epoch）
python main.py train --model bert --epochs 5

# 自定义 Transformer 基线
python main.py train --model transformer --epochs 5

# ChineseBERT
python main.py train --model chinesebert --epochs 5
```

- 训练集按 **8:2**（固定种子 `seed=42`）划分为训练 / 验证子集；
- 以**验证集 Macro-F1** 为模型选择判据，保存最优权重至 `models/best_{model}.pth`；
- 每轮训练 / 验证 Loss 与 F1 写入 TensorBoard（`results/tensorboard_{model}`）与 CSV 日志（`results/{model}_training_log.csv`）；
- 全程启用 **AMP 混合精度** 加速，AdamW 优化器 + 梯度裁剪 `max_norm=1.0`。

### 3. 评估本地模型

```bash
python main.py eval --model bert
python main.py eval --model chinesebert
python main.py eval --model transformer
```

### 4. 大语言模型评估

```bash
# 零样本推理（默认 deepseek-v4-pro）
python main.py llm_eval --llm_mode zero-shot --llm_model pro

# 上下文学习（默认 deepseek-v4-flash）
python main.py llm_eval --llm_mode icl --llm_model flash
```

- `--llm_mode`：`zero-shot` 或 `icl`；
- `--llm_model`：`pro`（deepseek-v4-pro）或 `flash`（deepseek-v4-flash）；不指定时按论文预设（零样本用 pro，ICL 用 flash）；
- LLM 评估**不对全量 2677 条推理**：从原始测试集按正 / 负样本池各随机抽取 250 条（共 500 条，`seed=42`），并将该采样索引复用于其余四份增强测试集的同位置样本，从而精确量化改写策略本身对模型性能的影响；
- 采用 **20 线程并发**，单条请求最大 5 次重试 + 指数退避；
- 输出：`results/llm/llm_{mode}_{model}_multi_task_summary.csv`（多任务指标宽表）与 `results/llm_response_log/` 下逐样本响应明细。

### 5. 复现论文图片

```bash
cd results/figures
python make_figures.py          # 图 1–5、图 7
python make_fig6_confusion.py   # 图 6 混淆矩阵
```

图件读取 `results/` 下各模型指标 CSV 与 LLM 响应日志，输出至 `results/figures/`。

---

## 配置说明

全局配置集中于 `src/utils/config.py`，关键项：

| 配置项 | 取值 | 说明 |
|---|---|---|
| `seed` | 42 | 随机种子（数据划分 / 采样） |
| `max_length` | 256 | 序列最大长度（截断 + 填充） |
| `batch_size` | 64 | 批大小 |
| `epochs` | 5 | 训练轮数 |
| `learning_rate` | 1e-4 | 自定义 Transformer 学习率（AdamW） |
| `bert_learning_rate` | 2e-5 | BERT / ChineseBERT 学习率 |
| `vocab_size` | 21128 | 与 bert-base-chinese 词表一致 |
| `embed_dim` / `num_heads` / `num_layers` | 256 / 8 / 2 | 自定义 Transformer 结构 |
| `num_classes` | 2 | 二分类 |
| `hf_model_names` | bert: `bert-base-chinese`<br>chinesebert: `shannonai/chinesebert-base` | 预训练权重名 |
| `deepseek_api_key` | — | **需自行填入**，否则 `llm_eval` 与改写脚本无法运行 |
| `device` | CUDA / CPU | 自动检测 |

⚠️ **提示：** 本项目中API KEY已废弃，如需使用请更换为有效API KEY

---

## 实验结果

主判据为 **Macro-F1**。深度模型在全量 2548 条带标签测试样本（2677 − 129 缺失）上评估；LLM 在 500 条一致性子样本（250 正 / 250 负）上评估。

### 表 4 各模型在五份测试集上的 Macro-F1

| 模型 | Test | Test_trust | Test_urgency | Test_emotion | Test_hybrid | ΔF1 |
|---|---|---|---|---|---|---|
| **ChineseBERT** | 0.970 | 0.967 | 0.963 | 0.959 | 0.961 | **0.008** |
| BERT | 0.974 | 0.846 | 0.914 | 0.908 | 0.889 | 0.085 |
| Transformer | 0.970 | 0.837 | 0.904 | 0.895 | 0.878 | 0.092 |
| LLM-ICL (flash) | 0.972 | 0.831 | 0.928 | 0.916 | 0.902 | 0.070 |
| LLM-zero-shot (flash) | 0.514 | 0.511 | 0.511 | 0.509 | 0.480 | 0.034 |
| LLM-zero-shot (pro) | 0.397 | 0.368 | 0.364 | 0.384 | 0.364 | 0.033 |

> ΔF1 = F1(Test) − F1(Test_hybrid)，作为鲁棒性量化指标。

### 核心结论

1. **ChineseBERT 鲁棒性全面领先**：凭借字形 + 拼音增强，F1 衰减仅 0.008，约为 BERT / Transformer 的 1/10；分布内性能最高的 BERT（0.974）在改写集上反而大幅落后，说明“分布内最优 ≠ 最鲁棒”。
2. **建立信任（Test_trust）** 是 BERT / Transformer 的主要弱点（F1 降至 0.846 / 0.837），ChineseBERT 在该集上仍保持 0.967。
3. **混合策略集（Test_hybrid）** 因多策略协同诱导强度最高，是区分模型鲁棒性的最严苛基准。
4. **ICL 显著优于 zero-shot**：ICL（flash）在 Test_hybrid 上较 zero-shot-flash 提升 +0.42（0.902 vs 0.480），量化了少量标注示例（1 正 1 负）的边际价值。
5. **反直觉现象**：推理能力更强的 v4-pro 在 zero-shot 下反而略低于 v4-flash，提示更强对齐偏置更易发生“谀媚妥协”，呼应 Fraud-R1 关于 RLHF 谄媚偏差的发现。
6. **失效模式**：低频欺诈子类型（身份盗窃、钓鱼诈骗）在多策略叠加下最先崩溃；LLM-ICL 在混合策略下漏报（FN）显著上升而误报（FP）稳定，根源可追溯至 RLHF 顺从偏置。

详细指标见 `results/` 下各 CSV；图件见 `results/figures/`。
