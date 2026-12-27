# 基于隐状态探针的推理大模型自适应早停

冻结 DeepSeek-R1-Distill-Qwen-1.5B，在推理过程中预测“现在结束思考并直接回答能否答对”。用逐题折外预测（OOF）回放首次过阈值的退出决策，检查完整推理本可答对的错误退出。协议和成本定义见 [方法说明](docs/method.md)，验证范围见 [进度](progress.md)。

## 安装和离线测试

在仓库根目录使用 Python 3.11 和独立环境。下文的采集命令面向单卡 A100/L4/T4。已有 CUDA 版 PyTorch 的环境可以直接安装依赖。

```bash
python -m pip install -r requirements.txt
python -m pytest -q
```

测试使用 CPU 随机初始化的小型 Qwen2 和受控生成，不下载权重或数据集。仓库自带的 `fixtures/gsm8k_smoke.jsonl` 是人工示例。以下命令只验证输入和配置。

```bash
python -m early_exit collect --dry-run --input fixtures/gsm8k_smoke.jsonl --out outputs/dry.jsonl
```

## 1. 准备数据与配置

首次准备数据需要访问 Hugging Face。`prepare-data` 固定源版本、原始行索引和种子。两套数据都接受 1 到源数据行数之间的样本量，同种子下按同一个排列取前缀。GSM8K 只取 train，MATH-500 仅用于探索。源信息保存在每份数据旁的 `.source.json`。

```bash
python -m early_exit init-config --preset gsm8k --out outputs/gsm.json
python -m early_exit init-config --preset math500 --out outputs/math.json
python -m early_exit prepare-data --dataset gsm8k --size 5 --seed 42 --out outputs/data/gsm5.jsonl
python -m early_exit prepare-data --dataset gsm8k --size 30 --seed 42 --out outputs/data/gsm30.jsonl
python -m early_exit prepare-data --dataset gsm8k --size 300 --seed 42 --out outputs/data/gsm300.jsonl
python -m early_exit prepare-data --dataset math500 --size 20 --seed 42 --out outputs/data/math20.jsonl
```

| Pilot 预设 | 首次 / 间隔 / 上限 | 各候选最早位置 | `fixed_budgets` |
| --- | --- | --- | --- |
| `gsm8k` | 32 / 24 / 6 | 无额外限制 | 64、128、256、512 |
| `math500` | 96 / 96 / 8 | 96、224、416、704、1088、1664、2560、3456 | 256、512、1024 |

MATH-500 预设的完整生成上限为 4096 token。GSM8K 预设保持 2048 token 和表中的候选设置。

默认完整生成 2048 token、强制续写 64 token，两者均为 greedy。完整生成和特征提取共用 `generation.batch_size`（默认 2）。`generation.forced_batch_size`（默认 4）控制采集时的自然候选、固定预算和 Full-Short 续写。采样实验请用新目录和单独配置，设 `temperature=0.6`、`top_p=0.95`。此时完整生成逐题设种子并逐题采样，强制续写仍批量 greedy。

默认请求 BF16，只有 CUDA 原生支持时才启用。T4 回退 FP16，CPU 用 FP32。检查 rollout 的 `model_dtype` 可确认实际精度。首次采集前可用下例设置更大的批量，再把同一配置传给 `collect` 和 `extract-features`。8 / 16 已做 CPU 流程测试，T4 的显存和吞吐仍需实测。

```bash
python -m early_exit init-config --preset gsm8k --batch-size 8 --forced-batch-size 16 --out outputs/gsm-t4.json
```

## 2. Smoke Test

首次 `collect` 会加载模型权重。可在该命令末尾先加 `--limit 1` 做单题检查，再去掉限制补齐 5 题。每道题保留原始 prompt、生成 IDs、自然候选、固定预算续写和判分状态。

```bash
python -m early_exit collect --config outputs/gsm.json --input outputs/data/gsm5.jsonl --out outputs/gsm/rollouts.jsonl
python -m early_exit extract-features --config outputs/gsm.json --input outputs/gsm/rollouts.jsonl --out outputs/gsm/features.jsonl
python -m early_exit pilot-summary --rollouts outputs/gsm/rollouts.jsonl --out outputs/smoke.json
```

检查 `outputs/smoke.json` 的覆盖率、截断率和解析状态。抽查 `features.jsonl` 中的 `reasoning`、`final_segment`、`forced_exit_suffix`、`forced_answers` 和 `candidate_features`。确认推理边界、强制续写是否闭合答案框，以及 `absolute_position = prompt_token_count + token_index - 1`。即使没有自然候选，只要出现自然关闭标记，仍应有独立的 `full_short_status` 和 `full_short_generated_length`。零候选题不产生特征张量。

Forced Exit、Fixed Budget 和 Full-Short 都从注入的 `\\boxed{` 开始检查首个完整答案框。检查器按解码后的 token 前缀配对花括号，支持嵌套花括号和转义花括号。答案框闭合后对每个序列停止生成，`generated_length` 只计算闭合位置以前的真实生成 token。`raw_generated_*`、`raw_termination_reason` 和 `effective_termination_reason` 保留原始停止信息，便于审计。64 token 内仍未闭合的序列才记为 `truncated`。Native 生成不使用这一停止条件。

## 3. Pilot

以下命令在同一份 GSM8K 缓存上从 5 题扩到 30 题，再加独立的 MATH-500 缓存。先保存 Pilot 摘要，再扩展开发集。

```bash
python -m early_exit collect --config outputs/gsm.json --input outputs/data/gsm30.jsonl --out outputs/gsm/rollouts.jsonl
python -m early_exit collect --config outputs/math.json --input outputs/data/math20.jsonl --out outputs/math/rollouts.jsonl
python -m early_exit pilot-summary --rollouts outputs/gsm/rollouts.jsonl outputs/math/rollouts.jsonl --out outputs/pilot.json
```

摘要顶层汇总全部题目，`by_dataset` 分别给出两套数据的结果。先看思考长度分位数、每题候选数、首次答对的 token 位置、正确性翻转、各序号准确率和判分状态，再看 `thinking_oracle_saving` 与 `total_oracle_saving`。两项均分 `full_native` 和 `full_short`，可区分缩短思考和缩短最终回答的贡献。混合汇总中的 `fixed_policies` 只比较所有题共同配置的预算，各数据集保留自己的预算。

`earliest_correct_thinking_saving` 单独衡量在最早答对的自然候选处停止能省多少思考。分母为组内全部题的原始思考 token 总数。无正确候选的题贡献零节省，分母为零时返回 `null`。该指标不要求完整回答正确，也不比较回答成本。

## 4. 开发集、特征与探针

GSM8K 从 30 题扩到 300 题。特征阶段会复用 Smoke 阶段已经提取的张量。`candidate-table` 读取带特征索引的 `features.jsonl`。每行只有一个自然候选的索引、标签和熵，配套的 `.questions.json` 保存全部题目，包括无候选题。保留相对路径及 `features_hidden_states/` 下的二进制文件。

```bash
python -m early_exit collect --config outputs/gsm.json --input outputs/data/gsm300.jsonl --out outputs/gsm/rollouts.jsonl
python -m early_exit extract-features --config outputs/gsm.json --input outputs/gsm/rollouts.jsonl --out outputs/gsm/features.jsonl
python -m early_exit candidate-table --rollouts outputs/gsm/features.jsonl --out outputs/dev/candidates.jsonl
python -m early_exit.train --config outputs/gsm.json --input outputs/dev/candidates.jsonl --out-dir outputs/dev/probes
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

策略表包含 Full-Native、Full-Short、配置中的各固定预算及各探针。每项的 `vs_full_native` 和 `vs_full_short` 分别记录思考、回答、总生成、注入后缀、准确率、节省率和准确率差。未退出时使用各自基线的回答和成本。思考未闭合的题沿用 Native，查看 `full_short_not_applicable_rate` 确认占比。首次触发和有害退出诊断仍以 Native 为准。两条命令使用相同的两个独立参数。

- `--threshold` 控制首次退出，省略时使用 OOF 各折校准阈值。指定固定值可回放另一种策略。
- `--high-confidence-threshold` 只用于退出后的错答分类，默认 `0.90`。例如给两条命令都追加 `--high-confidence-threshold 0.95`，可按相同标准查看统计和 HTML，无需重新训练。

离线打开 `outputs/dev/failures.html`。页面统计全部有害退出，并优先展开首次退出概率达到高置信度界限的有效错答。其他有效错答、解析失败和截断分别折叠。解析失败与截断仍按未答对计入策略指标。没有探针概率的基线，其高置信度计数为 `null`。

### 自然预算与探针融合

自然预算只在已经观察到的自然候选处检查预算。对预算 `B`，按候选 token 顺序取首个 `t >= B` 的候选。没有这样的候选时保持 Full-Native，不会读取最终思考长度来合成退出点。

```bash
python -m early_exit compare-policies --rollouts outputs/math/features.jsonl \
  --predictions outputs/dev/probes/linear_oof.jsonl outputs/dev/probes/mlp_oof.jsonl \
  --natural-budgets 1664 3456 --probe-budgets 1664 3456 \
  --out outputs/dev/budget-policies.json
```

`mlp_budget_1664` 按时间顺序首次满足 `p_t >= tau` 或 `t >= 1664` 时退出。预算触发同样要求存在自然候选，仍然保留首次触发规则。摘要还给出结果翻转计数，以及按 Native 截断状态分开的 `token_saving_by_truncation`。

## 6. 独立测试集流程（仅预留）

开发集探针训练完成后，可以使用正式独立评估配置在开发题内部固定训练和验证划分，保存单一 probe、标准化参数、阈值、数据 ID 和配置。正式配置为 `depth=all, epochs=100, batch_size=32, patience=10, max_harmful_exit_rate=0.1, hidden_dim=32, seed=42`。当前实验不读取这些测试集。

```bash
python -m early_exit train-independent --input outputs/dev/candidates.jsonl \
  --feature mlp --formal-independent --out outputs/dev/mlp_frozen.json
python -m early_exit predict --input outputs/test/candidates.jsonl \
  --probe outputs/dev/mlp_frozen.json --out outputs/test/mlp_predictions.jsonl
```

`predict` 会拒绝与 `development_ids` 相交的输入。GSM8K 官方 test 预留 100 题，MATH-500 的固定随机排列在开发集前 100 题后用 `--skip 100 --size 50` 预留 50 题。只生成数据文件，不代表已运行测试。

```bash
python -m early_exit prepare-data --dataset gsm8k_test --size 100 --seed 42 \
  --out outputs/data/gsm8k-test100.jsonl
python -m early_exit prepare-data --dataset math500_spare --size 50 --skip 100 --seed 42 \
  --out outputs/data/math500-spare50.jsonl
```

## 7. Probe 检查延迟微基准

`python -m scripts.benchmark_probe_latency` 比较复用逐题 FP16 hidden-state 文件和重新编码同一批候选前缀后使用相同 probe 的延迟。默认最多 30 个候选、T4 batch size 为 1，支持 warmup、CUDA 同步和概率一致性检查。每个候选只重新编码 prompt 加当前候选之前的生成前缀。输出每候选平均延迟、实际 forward 次数和额外处理 token，不报告 estimated FLOPs。

```bash
python -m scripts.benchmark_probe_latency --rollouts outputs/math/features.jsonl \
  --probe outputs/dev/probes/mlp_frozen.json --config outputs/math.json --iterations 5 \
  --max-candidates 30 --batch-size 1 --warmup 1 --device cuda
```

## 8. 结果包校验

结果 ZIP 内的 `SHA256SUMS` 不列自身，也不把外部 ZIP 摘要写回包内，避免自校验循环。解压后运行 `shasum -a 256 -c SHA256SUMS`。对外分发的 ZIP 另在包外运行 `shasum -a 256 path/to/results.zip`。

## 缓存与续跑

- 在中断的阶段重复同一条命令。`--limit` 只限制本轮新增题数。完整缓存命中时不会加载模型。上面的 GSM8K 缓存只按 5 → 30 → 300 扩充，扩充后需要重做小规模阶段时请使用单独目录。
- 跨 GPU 续跑时，即使 `rollout_key` 相同，T4 和 L4/A100 上的实际精度仍可能不同。`collect` 追加前核对全部已有记录的 `model_dtype` 和实际加载的模型精度。`extract-features` 检查全部输入，包括已有特征和本轮 `--limit` 以外的题。精度冲突会在写入前中止。请用原配置和相同实际精度续跑，或在新目录重新采集。
- `rollout-v4` 按整题缓存。模型版本、生成配置、提示、注入后缀、候选策略和 `fixed_budgets` 进入 `rollout_key`，再结合逐题输入校验。v4 的 Forced Exit、Fixed Budget 和 Full-Short 使用答案框停止协议，旧 Smoke 或 Pilot 缓存不能直接续跑。请保留原件，在新目录重新采集，或使用下面的离线回放生成派生文件。更改候选或预算也需重新采集。配置不符或当前输入缺少已缓存的题会报错。`--no-resume` 会重新初始化指定输出。使用 CLI 覆盖采集参数时，可把 `rollouts.jsonl.config.json` 直接作为提取配置。
- 已有 v3 Pilot 缓存可以在 CPU 上离线回放答案框协议，不会加载模型，也不会改写输入文件。输出路径必须和输入 JSONL 不同。

```bash
python -m early_exit replay-forced \
  --rollouts outputs/pilot50-v3/gsm8k/rollouts.jsonl outputs/pilot50-v3/math500/rollouts.jsonl \
  --tokenizer /path/to/DeepSeek-R1-Distill-Qwen-1.5B \
  --out /tmp/pilot50-v4-replay/rollouts.jsonl \
  --summary /tmp/pilot50-v4-replay/pilot.json
```

回放会用当前 `grade()` 重判 Full-Native 的 `final_segment`，只更新统一判分标签，不改变原始轨迹或生成成本。在线生成还记录答案框停止长度，用于区分 PAD 等于 EOS 时的补齐 token。Pilot50 的离线回放应在 MATH-500 的 86 个自然候选中得到 31 个正确强制回答，`earliest_correct_thinking_saving` 约为 40.19%。这只是旧缓存的协议复核，不是新的模型实验。
- 修改探针或评估阈值可以从训练或回放阶段开始。避免多个进程同时写同一 JSONL。保存实验目录时连同配置、源信息、二进制张量与清单一起保留。
- 前版已在 T4 上完成 5 题 Smoke。新版的 Full-Short、候选覆盖率与 GPU 性能仍需验证。OOF 是开发集诊断，GSM8K test 留待后续独立评估。
