# LLM Teacher → Student：用大模型软标签训练中文多标签情绪识别

> 只看文字的大语言模型能当“老师”吗？它教会了学生模型什么？
> 本仓库是该研究的核心训练与评测代码（论文撰写中）。

## 一句话

让大语言模型（文中称“老师”，Jev 是其中一个）对每句对话、每类情绪给出“存在 / 不存在 / 证据不足”的概率，作为**软标签**，与人工标签一起训练一个 RoBERTa 学生模型；再用常数老师、打乱老师等对照，拆开“老师到底贡献了什么”。

## 方法

```mermaid
flowchart LR
    D[对话语料<br/>M3ED / MOSEI 等] --> T[LLM 老师<br/>逐句 × 七类情绪<br/>存在/不存在/证据不足]
    D --> H[人工标签]
    T -->|软标签 P(true)| S[学生：中文 RoBERTa-large<br/>7 个独立三选一分类头]
    H -->|0/1 硬标签| S
    S --> E[评测<br/>AUROC · Macro-F1 · 判有比例<br/>按对话重抽样置信区间]
    C[对照老师<br/>常数分数 / 打乱分数] -.-> S
```

- **多标签、不互斥**：七类情绪（高兴、中性、悲伤、厌恶、愤怒、恐惧、惊讶）各有一个三选一分类头，softmax 只在每类内部做，情绪之间不竞争，允许共存。
- **证据不足可弃权**：老师判“证据不足”的项在二分类损失里被遮掉，不强迫学生学噪声。
- **上下文输入**：`[CLS] 目标句 [SEP] 前文 [SEP]`，目标句在前；过长时从最远处截前文。
- **模型选择不碰测试集**：按两个开发集的平均 Macro-F1 选 epoch，并逐 epoch 记录校准误差（ECE）。
- **可复现闸门**：训练前先跑 ≤16 条、≤600 秒的短跑探针，检查点绑定代码、数据、超参哈希，换了任何一项就拒绝续训。

## 主要结果

**M3ED（中文多模态对话）测试集**

| 设置 | Macro-F1 |
|---|---|
| 文本 + 表情特征融合 | **49.5%** |
| 纯文本 | 46.8% |

- 对照实验：真老师比“常数分数老师”高 +2.6 Macro-F1，比“打乱分数老师”也明显更高。说明增益来自老师**逐句**的判断，而不只是标签变软了。
- 将老师输入改为整段对话并修订标注规则后，老师与人工标签一致率从 18.9% 提升到 62.7%。

**CMU-MOSEI（英文，16,327 句，三种子）**：老师的作用可以拆成两条通道。

- **工作点**：学生判“有”的松紧程度。
- **区分能力**：AUROC，与阈值无关。

| 比较 | AUROC 差 [95% CI] | F1（按占比定阈值）差 [95% CI] |
|---|---|---|
| 学生(Jev 老师) − 只学人工标签 | +0.44 [+0.19, +0.71] | +0.67 [+0.19, +1.15] |
| 学生(flash 老师) − 只学人工标签 | +0.33 [+0.08, +0.58] | +0.75 [+0.32, +1.20] |
| 学生(Llama 老师) − 只学人工标签 | −0.28 [−0.68, +0.11] | +0.14 [−0.55, +0.74] |

结论：强老师提升学生的区分能力，弱老师不会。完整数字和计分口径见 [`common_scoring/关键数字_统一口径.md`](edu_distill/seven_emotion_distill_v2/common_scoring/关键数字_统一口径.md) 和 [`口径说明.md`](edu_distill/seven_emotion_distill_v2/common_scoring/口径说明.md)。

## 代码结构

```
edu_distill/seven_emotion_distill_v2/
├── protocol.py            # 七类情绪定义、三选一协议、老师标注规则
├── build_v3m*.py          # 从 M3ED 构建训练集（上下文窗口、软/硬标签合并）
├── assemble_v3.py         # 合并课程语料与 M3ED
├── build_m3ed_test.py     # 构建测试集（与训练相同的上下文窗口）
├── train_zh_v3.py         # 学生训练：RoBERTa-large + 7 个三选一头
├── train_zh_v3m.py        # M3ED 文本分支训练
├── seven_zh_model_v3.py   # 独立推理模块
├── predict_v3.py / eval_v3.py / metrics.py
└── common_scoring/
    ├── jev_scoring.py           # 统一计分：逐种子 AUROC/F1、按对话重抽样 CI、老师分数还原
    ├── recompute_key_numbers.py # 由预测文件重算全部关键数字
    └── selfcheck.py             # 复现已知数字的自检
```

## 运行

```bash
pip install torch transformers safetensors numpy scikit-learn
python train_zh_v3.py --base <chinese-roberta-large 目录> --purpose-probe   # 短跑探针
python train_zh_v3.py --base <chinese-roberta-large 目录> --epochs 10 --export
```

## 不包含的内容

- **数据**：M3ED、CMU-MOSEI 等数据集请向原作者申请；老师标注结果不随仓库发布。
- **模型权重**与实验中间产物。
- 脚本中的数据路径沿用原工程目录结构（`语料/datasets_raw/...`），使用时请按本地路径调整。

## 作者

王保航，首都师范大学教育技术学硕士。研究方向：多模态情绪识别、教育智能体。
