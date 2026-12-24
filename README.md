# 基于隐状态探针的推理大模型自适应早停

冻结 DeepSeek-R1-Distill-Qwen-1.5B，在推理过程中预测“现在结束思考并直接回答能否答对”。用逐题折外预测（OOF）回放首次过阈值的退出决策，检查完整推理本可答对的错误退出。协议和成本定义见 [方法说明](docs/method.md)，验证范围见 [进度](progress.md)。

## 安装和离线测试

在仓库根目录使用 Python 3.11 和独立环境。下文的正式采集命令面向单卡 A100/L4。已有 CUDA 版 PyTorch 的环境可以直接安装依赖。

```bash
python -m pip install -r requirements.txt
python -m pytest -q
```

测试使用 CPU 随机初始化的小型 Qwen2 和受控生成，不下载权重或数据集。仓库自带的 `fixtures/gsm8k_smoke.jsonl` 是人工示例。以下命令只验证输入和配置。

```bash
python -m early_exit collect --dry-run --input fixtures/gsm8k_smoke.jsonl --out outputs/dry.jsonl
```

## 1. 准备数据与配置

首次准备数据需要访问 Hugging Face。`prepare-data` 固定源版本、原始行索引和种子。GSM8K 只取 train，三组样本按同一个排列取前缀。MATH-500 的 20 题仅用于探索。源信息保存在每份数据旁的 `.source.json`。

```bash
python -m early_exit init-config --out outputs/config.json
python -m early_exit prepare-data --dataset gsm8k --size 5 --seed 42 --out outputs/data/gsm5.jsonl
python -m early_exit prepare-data --dataset gsm8k --size 30 --seed 42 --out outputs/data/gsm30.jsonl
python -m early_exit prepare-data --dataset gsm8k --size 300 --seed 42 --out outputs/data/gsm300.jsonl
python -m early_exit prepare-data --dataset math500 --size 20 --seed 42 --out outputs/data/math20.jsonl
```

默认完整生成 2048 token、强制续写 64 token，两者均为 greedy。完整生成批量为 2，强制续写批量为 4。显存紧张时，在首次采集前调整 `generation.batch_size` 和 `generation.forced_batch_size`。如需采样，在单独的配置中设 `temperature=0.6`、`top_p=0.95` 并使用新的输出目录。采样时逐题设置随机种子，完整推理逐题生成，强制回答仍批量 greedy。优先使用 BF16，CUDA 不支持时降至 FP16，CPU 下使用 FP32。

## 2. Smoke Test

首次 `collect` 会加载模型权重。可在该命令末尾先加 `--limit 1` 做单题检查，再去掉限制补齐 5 题。每道题保留原始 prompt、生成 IDs、自然候选、固定预算续写和判分状态。

```bash
python -m early_exit collect --config outputs/config.json --input outputs/data/gsm5.jsonl --out outputs/gsm/rollouts.jsonl
python -m early_exit extract-features --config outputs/config.json --input outputs/gsm/rollouts.jsonl --out outputs/gsm/features.jsonl
python -m early_exit pilot-summary --rollouts outputs/gsm/rollouts.jsonl --out outputs/smoke.json
```

检查 `outputs/smoke.json` 的覆盖率、截断率和解析状态。抽查 `features.jsonl` 中的 `reasoning`、`final_segment`、`forced_exit_suffix`、`forced_answers` 和 `candidate_features`。确认推理边界、强制续写是否闭合答案框，以及 `absolute_position = prompt_token_count + token_index - 1`。没有自然候选的题不产生特征张量，评估仍保留完整回答。

## 3. Pilot

以下命令在同一份 GSM8K 缓存上从 5 题扩到 30 题，再加独立的 MATH-500 缓存。先保存 Pilot 摘要，再扩展开发集。

```bash
python -m early_exit collect --config outputs/config.json --input outputs/data/gsm30.jsonl --out outputs/gsm/rollouts.jsonl
python -m early_exit collect --config outputs/config.json --input outputs/data/math20.jsonl --out outputs/math/rollouts.jsonl
python -m early_exit pilot-summary --rollouts outputs/gsm/rollouts.jsonl outputs/math/rollouts.jsonl --out outputs/pilot.json
```

摘要包括推理和生成长度、完整准确率、候选覆盖率、各序号强制回答准确率及样本数、截断率、判分状态与保守 Oracle 的总体 token 节省率。按数据集查看时，给 `pilot-summary` 传一份缓存并指定新的输出。

## 4. 开发集、特征与探针

GSM8K 从 30 题扩到 300 题。特征阶段会复用 Smoke 阶段已经提取的张量。`candidate-table` 读取带特征索引的 `features.jsonl`。每行只有一个自然候选的索引、标签和熵，配套的 `.questions.json` 保存全部题目，包括无候选题。保留相对路径及 `features_hidden_states/` 下的二进制文件。

```bash
python -m early_exit collect --config outputs/config.json --input outputs/data/gsm300.jsonl --out outputs/gsm/rollouts.jsonl
python -m early_exit extract-features --config outputs/config.json --input outputs/gsm/rollouts.jsonl --out outputs/gsm/features.jsonl
python -m early_exit candidate-table --rollouts outputs/gsm/features.jsonl --out outputs/dev/candidates.jsonl
python -m early_exit.train --config outputs/config.json --input outputs/dev/candidates.jsonl --out-dir outputs/dev/probes
```

默认训练 Length、Entropy、Linear、MLP。Linear 和 MLP 默认用最后一层。`--depth` 可选 `0.25`、`0.50`、`0.75`、`1.00` 或 `all`。用 `--feature linear --feature mlp` 可只跑两个探针。消融时换用新 `--out-dir`。`--c` 控制逻辑回归的逆正则强度。`--weight-decay`、`--batch-size` 和 `--patience` 控制 MLP。`--save-folds` 可选保存每折模型，`early_exit.predict` 仅允许在与开发集 ID 不相交的数据上使用。

检查 `train_config.json`、`*_metrics.json` 和 `*_oof.jsonl`。默认按题 5 折，至少需要 5 道有候选的题。各折只在内部训练子集拟合，使用内部验证子集早停和定阈值，冻结同一模型预测外折。

## 5. OOF 回放和离线精读

```bash
python -m early_exit compare-policies --rollouts outputs/gsm/features.jsonl \
  --predictions outputs/dev/probes/length_oof.jsonl outputs/dev/probes/entropy_oof.jsonl \
  outputs/dev/probes/linear_oof.jsonl outputs/dev/probes/mlp_oof.jsonl --out outputs/dev/policies.json
python -m early_exit failure-html --rollouts outputs/gsm/features.jsonl \
  --predictions outputs/dev/probes/mlp_oof.jsonl --out outputs/dev/failures.html
```

策略表同时报告完整推理、精确 Fixed-256/512/1024 和各探针。主成本含强制续写及生成的 EOS，另报注入后缀成本。两条命令使用相同的两个独立参数。

- `--threshold` 控制首次退出，省略时使用 OOF 各折校准阈值。指定固定值可回放另一种策略。
- `--high-confidence-threshold` 只用于退出后的错答分类，默认 `0.90`。例如给两条命令都追加 `--high-confidence-threshold 0.95`，可按相同标准查看统计和 HTML，无需重新训练。

离线打开 `outputs/dev/failures.html`。页面统计全部有害退出，并优先展开首次退出概率达到高置信度界限的有效错答。其他有效错答、解析失败和截断分别折叠。解析失败与截断仍按未答对计入策略指标。没有探针概率的基线，其高置信度计数为 `null`。

## 缓存与续跑

- 在中断的阶段重复同一条命令。`--limit` 只限制本轮新增题数。完整缓存命中时不会加载模型。上面的 GSM8K 缓存只按 5 → 30 → 300 扩充，扩充后需要重做小规模阶段时请使用单独目录。
- 模型版本、生成配置、提示、注入后缀、候选策略和逐题输入内容进入采集指纹。配置不符、旧版缓存或当前输入缺少已缓存的题会报错。优先换新路径，`--no-resume` 会重新初始化指定输出。使用 CLI 覆盖采集参数时，可把 `rollouts.jsonl.config.json` 直接作为提取配置。
- 修改探针或评估阈值可以从训练或回放阶段开始。避免多个进程同时写同一 JSONL。保存实验目录时连同配置、源信息、二进制张量与清单一起保留。
- 代码尚未在真实 DeepSeek 权重及 A100/L4 上运行。OOF 是开发集诊断，GSM8K test 留待后续独立评估。
