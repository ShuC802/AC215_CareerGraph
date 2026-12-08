# JD parsing 评估：MS2 基线 vs union

## 要回答的问题

1. 默认的 union parser（MS2 规则 + classifier 救回被丢弃的行）是否**比 MS2 好**？
2. 它在真实队列上是否**稳定、成本可接受**？

## 比较对象

两种 parser 用**同一套外壳、同一个队列、同一个 LLM**，只换 `--parser`：

| `--parser` | 内容 | 用途 |
|---|---|---|
| `ms2` | MS2 规则 + LLM，不用 classifier | 基线 |
| `union`（默认） | 规则保留的行全部保留；规则丢弃、且 classifier ≥ 0.01、丢弃原因属于可救回类的行，交给 LLM 复核 | 上线版本 |

另外有一个**离线基线**：MS2 当时对 239 份的解析结果（`data/processed/jd_requirements.jsonl`）。

## 指标和数据

| 指标 | 数据 | 说明 |
|---|---|---|
| 选句召回率 / 精确率 | 36 份人工审核测试 JD（`test_draft.csv` 的 `label_human`），331 行要求 | classifier 只用 train 训练、在 val 上定阈值，所以 test 对选句是独立的 |
| 抽取覆盖率 / 多抽 | 5 份人工标注 JD 要求 | **对 MS2 不独立**：MS2 是在这 5 份上调过的。主要看 union 有没有比 MS2 少，以及多抽了多少（`not_in_gold`） |
| level 误排除 | 239 份入门岗中，靠规则判断的 155 份 | 应该是 0 |
| level 排除能力 | 300 份里 206 份 `other` | `other` 不一定都是高年资岗，只看趋势，不设硬标准 |
| 稳定性 | 运行总结 | 失败率、沿用旧结果的比例、被拒绝条目、待复核行数 |
| 成本 | 运行总结 | `llm_calls`、耗时 |
| 救回的行 | `report` 的 `rescued` | 救回多少行、多少最终变成了要求，附样例供人工抽查 |

## 已有的基线数字（离线，2026-11-29）

`python scripts/parse_regression.py baseline`：

- **选句**：MS2 规则召回率 **85.2%**（331 行中找到 282 行，漏 49 行），精确率 54.0%
- **漏掉的 49 行全部来自三类丢弃原因**：职责段 18 行、`no requirement signal` 16 行、discard 段 15 行。段落标题和 boilerplate 里一行要求都没有。所以默认的可救回原因就是这三类（router 实际的原因名有 5 个，见 `union_parser.RESCUABLE_REASONS`）
- **抽取**：5 份人工标注覆盖 55/55，多抽 16 条（不独立，见上）
- **level**：155 份中误排除 **0**（修复了把公司历史 "for more than 90 years" 当成经验要求的问题）；92 份因为资格条款是 unresolved，标为不确定

## 步骤

**A. 准入表（离线，不用 LLM）**

```bash
gsutil cp gs://ms3_data_ingestion/careergraph/ml/line-classifier/runs/20261111T212746Z-transformer-full/finetune-bge-small-en-v1.5-lr3e-05-e5-s1-extra300-pfix/predictions.jsonl .
python scripts/parse_regression.py admission --predictions predictions.jsonl --output admission.json
```

会输出：
- `variants`：`ms2_rules`、`classifier_only@t`、`union@t` 各自的召回率和精确率
- `cells_by_threshold`：规则 × classifier 四个格子的行数，以及其中的人工要求行数
- `ignored_by_reason`：每一类丢弃原因下有多少行、多少是要求、classifier 选中了多少

**怎么决定：**阈值固定为 0.01，这是已经定好的配置，不在这里重新选；其他阈值只作参考。某一类丢弃原因，在 classifier 选中的行里至少有 10% 是真实要求，才把它列入可救回原因，其余的交给 LLM 过滤。表里如果出现规则保留、classifier 却没选中的要求行，就说明规则这一侧不能删，正好验证 union 的设计。

**B. 在 539 份有标签的 JD 上跑外壳（两种 parser 各跑一次）**

```bash
export PYTHONPATH=src/job-pipeline
DEV=gs://ms3_data_ingestion/careergraph-dev        # 单独的存储，不影响线上
python scripts/parse_regression.py build --store $DEV --run-id regress1
for P in ms2 union; do
  python -m careergraph_jobs --store $DEV parse --run-id regress1 --parse-run-id regress1_$P \
    --parser $P --model $MODEL --classifier-url $CLASSIFIER_URL
done
# 每次运行的总结里有 statuses_key
python scripts/parse_regression.py report --store $DEV --run-id regress1 \
  --statuses-key parsing/regress1_union/executions/<id>/statuses.json --output union.json
```

两份 report 的字段完全一样，可以直接并排比较。缓存按 parser 区分，两种 parser 互不干扰；重跑只会补跑失败的岗位。

**C. 验收标准（union 对 MS2）**

| 项目 | 标准 |
|---|---|
| 选句召回率 | 高于 85.2% |
| 5 份抽取覆盖率 | 不低于 MS2；多抽增加的条数要说明 |
| level 误排除 | 0 |
| 失败率 | ≤ 5% |
| 救回的行 | 抽查 20 条，变成要求的大部分确实是要求 |

**历史选句对比（2026-11-29，36 份人工审核 JD，331 条要求）：**旧 MS4 准入策略已删除，以下数字仅保留为历史记录，不再由当前 `admission` 命令生成。

| 策略 | 找到 / 331 | 选中行 | 召回率 | 精确率 |
|---|---:|---:|---:|---:|
| MS2 规则 | 282 | 522 | 85.20% | 54.02% |
| MS4 classifier + narrow rescue | 325 | 404 | 98.19% | 80.45% |
| union @ 0.01 | 329 | 604 | 99.40% | 54.47% |

**D. 真实队列**

用 union 跑真实的 prepared 队列，看失败率、耗时和费用；按 `rescued.sample` 抽查 20 条。每日 launcher 使用 `preprocess-parse`，默认 parser 为 union。

## 局限

- 36 份测试 JD 只能衡量选句，不能衡量结构化是否正确
- 5 份人工标注对 MS2 不独立，样本也太小，只能防止明显的退化
- 300 份那组的原文是由导出的行重新拼成的，不是官方原文；`other` 也不等于高年资
- 550 那次运行已经用来排查过错误，不能再当作独立的质量验证
- 救回的行由 LLM 决定是不是要求，LLM 判错的情况只能靠抽查发现

## 对比结果模板

| 指标 | MS2 历史 | ms2 | union |
|---|---|---|---|
| 选句召回率 / 精确率 | 85.2% / 54.0% | | |
| 5 份覆盖 / 多抽 | 55/55 / 16 | | |
| level 误排除（155 份） | 0 | | |
| `other` 仍可推荐（206 份） | — | | |
| 失败率 / 沿用旧结果 | — | | |
| LLM 调用次数 / 耗时 | — | | |
| 救回行数 / 变成要求的行数 | — | — | |
