# 基于 LSTM 的股票市场情绪分析与预测

以上证 50 指数（000016.SH）为对象，从东方财富股吧评论中提取投资者情绪，构建日度情绪因子，并与收盘价、涨跌幅一起输入 LSTM，预测下一交易日收盘价。

项目跨越 2025–2026 年的三个赛事/论文阶段，代码、数据、结果与论文按用途分目录存放。

## 研究内容

1. **评论采集与清洗**：股吧帖子 → 去重、日期对齐、长度对齐。
2. **情绪打分**（三套方法，用于交叉验证）：
   - SnowNLP / 情感词典（`code/sentiment/CommentOperation.py`、`情绪因子.py`）
   - 知网（CNKI）情感分析导出（`code/preprocessing/CalcWithM1.py`）
   - 大语言模型逐条打分（`code/sentiment/OllamaAPICalc.py`，5 次重复）
3. **一致性检验**：5 次 LLM 打分的 Cohen's Kappa（`code/sentiment/NewCohenK.py`）。
4. **因子构建**：日均情绪指数、正负情感计数、`MSt` 系列因子。
5. **预测建模**：有/无情绪因子的 LSTM 对比；逐 epoch 训练曲线（50/100/200/300 epochs）。
6. **统计分析与可视化**：情绪因子与收盘价、涨跌幅、指数日收益率的 Pearson 相关与 p 值热力图。

## 目录结构

```
.
├── README.md
├── code/
│   ├── preprocessing/     # 数据清洗、对齐、长度修正
│   ├── sentiment/         # 情绪打分与一致性检验
│   ├── models/            # LSTM 预测（现行方案）
│   ├── analysis/          # 情绪指数与图表
│   └── legacy/            # 旧方案：SVM / ResNet / LSTM-NG（不保证可运行）
├── data/
│   ├── raw/               # 原始数据，只读
│   ├── interim/           # 中间产物（可重建）
│   ├── processed/         # 建模直接输入
│   └── models/            # 模型权重
├── results/
│   ├── figures/           # 图（png/jpg/dot）
│   └── tables/            # 指标与统计表
├── papers/
│   ├── 2025-modeling/     # 2025 数学建模草稿
│   ├── 2026-immc/         # 2026 IMMC 冬赛论文
│   ├── 2026-sscs/         # 2026 上海青少年科学社项目论文
│   └── 2026-icdm/         # ICDM 2026 Teen Research Paper（LaTeX 源 + 终稿 + 投稿记录）
├── archive/               # 旧版数据、被取代的图、外部参考图
└── docs/                  # 整理方案与整理记录
```

## 运行方式

**所有脚本都从仓库根目录运行**（脚本内路径均以仓库根为基准）：

```bash
python code/preprocessing/GraphData.py      # 行情数据整理
python code/preprocessing/Comment-Preoperate.py
python code/preprocessing/DropDuplicates.py
python code/preprocessing/FixSentiments.py

python code/sentiment/CommentOperation.py   # SnowNLP 打分
python code/sentiment/情绪因子.py            # 词典/模型融合因子
python code/sentiment/OllamaAPICalc.py      # 需本地 Ollama 服务
python code/sentiment/NewCohenK.py          # 读取 data/interim/llm_runs/Run_*.csv

python code/models/无参数预测.py             # 无情绪因子 LSTM
python code/models/有参数预测.py             # 含情绪因子 LSTM
python code/models/对轮次无参数预测.py       # 逐 epoch 对比（输出到 data/models/checkpoints/）
python code/models/对轮次有参数预测.py

python code/analysis/AverageMethod.py       # 评论分数 → 日度情绪指数
python code/sentiment/相似度计算.py          # 相关性与 p 值热力图
```

依赖（未锁定版本）：`pandas numpy scikit-learn torch matplotlib seaborn tqdm snownlp jieba transformers ollama`。
`code/legacy/` 下为旧方案，仅作留档，不保证在新目录结构下可直接运行。

## 数据字典（主要文件）

| 文件 | 说明 |
|---|---|
| `data/raw/000016-Data.csv` | 上证 50 行情：`指数代码, 指数名称, 交易日期, 收盘价, 涨跌幅, 指数日收益率` |
| `data/raw/Comments.csv` | 股吧原始帖子（JSON lines，约 4.2 万条） |
| `data/raw/上证50Comment.csv` | 知网情感分析导出：`序号, 正文, 发布日期, 总得分, 情绪分类` |
| `data/interim/Comment-Fixed.csv` | 清洗后帖子：`post_title, post_date, post_view, comment_num` |
| `data/interim/Comment-同长度.csv` | 与行情等长的评论样本，供 LLM 打分 |
| `data/interim/sentiments/Sentiment*.csv` | 情感得分中间结果：`date, sentiments` |
| `data/interim/llm_runs/Run_1..5.csv` | LLM 5 次重复打分：`Comment_ID, Date, Comment, Score, Run_ID` |
| `data/processed/000016-Data-Processed.csv` | 清洗后行情：`Date, Close Price, Change Percent, IdxDRet` |
| `data/processed/000016-Out.csv` | 与情绪序列对齐后的行情 |
| `data/processed/sentiment_scores.csv` | 逐条评论情绪分数：`Date, idx`（0.95 / −0.85 一类） |
| `data/processed/sentiment_daily_index.csv` | 日度情绪指数：`Date, idx`（日均值） |
| `data/processed/上证50情绪指数.csv` | `交易日期, 收盘价, 涨跌幅, 指数日收益率, 情绪因子1..3` |
| `data/processed/M2.csv` | 建模合并表：`Date, positive_sentiment_count, negative_sentiment_count, MSt3, Close Price, Change Percent` |
| `data/processed/M2-Res.csv` / `M2-Stk.csv` | 情绪侧 / 行情侧拆分表 |
| `data/processed/Method1-Result.csv` / `Method2-Result.csv` | 两套情绪计数的日度结果 |
| `data/processed/comments_scored_cnki.csv` | 知网逐条打分：`正面词, 负面词, 程度词, 否定词, 总分, 情绪` |

## 主要结果

- **LSTM（无情绪因子，epoch 300）**：Test R² **0.9644**、MAE **21.09**、MAPE **0.84%**（`results/tables/no_para_metrics_by_epoch.csv`）。
- **LLM 打分一致性**：5 次重复的 Cohen's Kappa 为 **0.70–0.83**（`results/tables/kappa_results.txt`）。
- **情绪因子有效性**：与股票收益弱正相关（r≈0.21），影响滞后 1–3 天（结论见 2026 IMMC 论文摘要）。
- 图表见 `results/figures/`：训练曲线、相关/p 值热力图、散点图、模型结构图、10 日与 3 日滚动 Spearman 相关图。

## 论文与投稿

| 目录 | 内容 |
|---|---|
| `papers/2025-modeling/draft-2025.docx` | 2025 数学建模草稿（**未完成，正文仍含模板占位符**，仅供追溯） |
| `papers/2026-immc/IMMC2026-winter-paper.docx` | 2026 IMMC 冬季赛论文（约 2.0 万字） |
| `papers/2026-sscs/SSCS2026-project-paper.docx` | 2026 上海青少年科学社项目研究论文（约 1.8 万字） |
| `papers/2026-icdm/` | ICDM 2026 Teen Research Paper：`main.tex`、终稿 PDF、图表源码、邀请函与审稿记录、旧稿 |

ICDM 论文标题：*Mining Investor Sentiment with Large Language Models for Stock Market Forecasting: An Interpretable LSTM Study*。编译方式见 `papers/2026-icdm/submission/README.md`。

## 数据来源与版权

- 行情与股吧评论来自公开渠道，仅用于研究与竞赛。
- `archive/reference/lstm-cell-csdn.png` 为外部参考图（带 CSDN 水印），**如用于论文需替换为自绘或注明来源**。
- 代码以仓库根目录 `LICENSE` 为准。

## 整理记录

2026-12 对仓库做了一次结构性整理（目录重组、路径统一、去重、清理 300 个训练快照），细节、文件新旧名对照与回滚方式见 [`docs/整理记录.md`](docs/整理记录.md)。
