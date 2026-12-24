# 基于隐状态探针的推理大模型自适应早停

本仓库是课程项目第一阶段的可复现实验代码。目标是冻结 `DeepSeek-R1-Distill-Qwen-1.5B`，从完整推理轨迹的自然候选位置提取隐状态，训练轻量探针预测“此刻强制回答是否正确”，并分析过度自信的提前退出。

代码默认面向 Google Colab 的单张 A100/L4。当前 Mac 本地只运行 fixture 和单元测试，不下载模型、不连接 Colab，也不声称已经得到正式实验结果。

## 环境安装

Colab 或 CUDA 环境建议使用 Python 3.10+，然后执行

```bash
python -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
```

本机没有安装 PyTorch 和 Transformers 时，候选位置、答案判分、缓存、探针 fallback、OOF 和 HTML 逻辑仍可测试。

```bash
python -m pytest -q
```

如果本地没有 `pytest`，可以先运行 `python -m compileall early_exit tests`。仓库测试本身只使用标准库 fixture，Colab 安装 `requirements.txt` 后可直接用 pytest。

## 数据格式

输入为 UTF-8 JSONL，每行至少包含 `question_id`、`question` 和 `answer`。仓库提供 5 道 fixture

```text
fixtures/gsm8k_smoke.jsonl
```

正式 GSM8K/MATH 数据下载和字段转换由运行环境负责。不要把测试集内容写进训练缓存。

## 阶段命令

### 0. 保存可复现实验配置

```bash
python -m early_exit init-config --out outputs/stage1/config.json
```

默认配置包括模型、greedy decoding、2048 个完整推理 token、64 个强制回答 token、温度和 top-p、候选位置间隔 96 token、每题最多 5 个候选点，以及四个网络深度比例。需要采样时可在 JSON 中把 `temperature` 改为 `0.6`，`top_p` 保留 `0.95`。本地可加 `--dry-run` 只校验输入和配置，不加载模型。

### Stage 1 Smoke Test

以下命令会逐题断点续跑。每题缓存完整轨迹、原始 prompt/generated token IDs、候选位置、逐步熵，以及每个候选点的强制回答。隐藏状态提取与生成解耦，可在后续命令中用原始 IDs 做一次 forward 并缓存四个深度的 `float16` 特征。

```bash
python -m early_exit collect \
  --input fixtures/gsm8k_smoke.jsonl \
  --out outputs/stage1/smoke_rollouts.jsonl \
  --config outputs/stage1/config.json \
  --batch-size 1
python -m early_exit pilot-summary \
  --rollouts outputs/stage1/smoke_rollouts.jsonl \
  --out outputs/stage1/smoke_summary.json
```

`collect` 只对缺少的 `question_id` 运行。设置 `--batch-size > 1` 可对完整 rollout 使用左 padding 批量生成，强制回答仍按候选点逐个生成。完整生成和强制回答使用同一 tokenizer，强制回答以原始生成轨迹的字符前缀构造提示。实际模型运行前请确认模型的 chat template 与答案格式。随后单独提取 hidden states

```bash
python -m early_exit extract-features \
  --input outputs/stage1/smoke_rollouts.jsonl \
  --out outputs/stage1/smoke_features.jsonl \
  --config outputs/stage1/config.json
```

这个阶段读取缓存的原始 token IDs，不会重新生成，支持独立断点续跑。JSONL 会保留可审查的镜像，旁边的 `<输出名>_hidden_states/` 会保存每题 `torch.float16` hidden-state 张量，供后续训练复用。

### Stage 2 Pilot

准备 30 道 GSM8K 和 20 道 MATH-500 的 JSONL 后，分别运行 `collect`，再对合并 JSONL 运行 `pilot-summary`。摘要包含推理长度、完整正确率、候选覆盖率、截断率、各候选序号正确性和 oracle token 节省率。

```bash
cat gsm8k30.jsonl math50020.jsonl > outputs/stage2/pilot_input.jsonl
python -m early_exit collect --input outputs/stage2/pilot_input.jsonl \
  --out outputs/stage2/pilot_rollouts.jsonl --config outputs/stage1/config.json
python -m early_exit pilot-summary --rollouts outputs/stage2/pilot_rollouts.jsonl \
  --out outputs/stage2/pilot_summary.json
```

### Stage 3 Probe Training

把缓存 rollout 展平为一个候选点一行的表。`label` 是强制回答是否正确，`full_correct` 只用于分析，不能作为推理时特征。

```bash
python -m early_exit candidate-table \
  --rollouts outputs/stage2/pilot_rollouts.jsonl \
  --out outputs/stage3/candidate_rows.jsonl
python -m early_exit.train \
  --input outputs/stage3/candidate_rows.jsonl \
  --out-dir outputs/stage3/probes
```

该命令分别保存四类 probe 的 OOF 概率、metrics、最终训练状态和 `train_config.json`。对独立缓存应用某个最终 probe

```bash
python -m early_exit.predict \
  --input outputs/stage4/candidate_rows.jsonl \
  --probe outputs/stage3/probes/mlp_probe.json \
  --feature mlp \
  --out outputs/stage4/mlp_predictions.json
```

`early_exit.probes` 提供四类特征和探针。`candidate-table` 会从 `candidate_features` 中读取对应候选点的 hidden state 和 entropy

- `length` 使用当前生成长度。
- `entropy` 使用当前候选位置的 next-token entropy。
- `linear` 使用四个深度的 hidden state 拼接后训练 logistic linear probe。
- `mlp` 使用一层小型 MLP。

在正式 Colab 训练脚本中，应按 `question_id` 分组进行 5-fold OOF。仓库的 `train_oof` 已实现分组折叠，并要求每折的模型和阈值只看该折的训练部分与内部验证部分。`early_exit.train` 提供正式 CLI，保存每种 probe 的 OOF 概率和训练配置。

### Stage 4 Failure Analysis

对每道题按候选时间顺序扫描概率，第一次达到阈值才退出。若强制答案错误而完整答案正确，该样本进入 Overconfident Premature Exit。使用离线缓存生成 HTML

```bash
python -m early_exit failure-html \
  --rollouts outputs/stage4/test_rollouts.jsonl \
  --predictions outputs/stage4/probe_predictions.json \
  --threshold 0.90 \
  --out outputs/stage4/failure_cases.html
```

HTML 只读本地缓存，展示题目、标准答案、完整轨迹、候选位置、概率、熵、强制回答和实际错误退出位置。策略汇总可用 `compare-policies`，其 `--predictions` 既支持单个 probe 的 question 映射，也支持 `linear/mlp/... -> question 映射` 的嵌套 JSON。用浏览器打开 `outputs/stage4/failure_cases.html` 即可人工精读。

## 设计边界

- 默认 greedy decoding，设置正温度时才启用采样。
- 候选点只使用已经生成的 cue/段落边界，按 token 间隔 96 去重，不看未来 token。
- hidden state 由独立 feature extraction 阶段读取完整 rollout 的原始 token IDs 做一次 forward，避免重新生成和隐式 retokenization。
- 左 padding 在 tokenizer 加载时显式设置。批量实现应始终用 attention mask 找到每行最后一个非 padding token。
- 完整答案与强制答案都经过统一的 boxed、`####`、数字、分数和百分数解析，再进行数值容差比较。
- 训练/阈值选择必须按 question ID 分组，不能把同一道题的多个候选点拆到不同 fold。
- cache JSONL 采用逐行追加并通过 question ID 断点续跑，配置单独保存在输出目录。

## 暂不包含

没有实现 Minimal-Edit 纠错监督、GRPO、LoRA、Conformal Prediction 或课程报告/PPT。当前实现提供 HF Transformers 路径和批量左 padding，未实现专用 vLLM builder。这一阶段只验证数据管线、隐藏状态接口、探针训练接口和 Failure Case 可视化。
