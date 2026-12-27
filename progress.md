# 项目进展

## PR #4 follow-up · 分组成本与微基准修复

根据独立 Review 继续在 `feat/natural-budget-test-eval` 修改，未 merge、未申请 GPU。分组 saving 现在统一调用 `saving(used_tokens, baseline_tokens)`，Full-Native / Full-Short 交叉基线分别按实际使用的基线成本计算，回归测试检查分组汇总与顶层指标一致以及自身比较为零节省。

Probe 微基准改为 `python -m scripts.benchmark_probe_latency`，默认最多 30 个候选、batch size 1。复用和重编码使用同一候选集合及同一 Probe，重编码只使用 prompt 加当前候选前缀，加入 warmup、CUDA 同步、概率一致性检查、每候选延迟、实际 forward 次数和额外处理 token，移除 estimated FLOPs。新增 CPU tiny-model 端到端测试。

正式独立 Probe 配置通过 `ProbeConfig.formal_independent()` 和 `--formal-independent` 加载，参数固定为 `depth=all, epochs=100, batch_size=32, patience=10, max_harmful_exit_rate=0.1, hidden_dim=32, seed=42`。

## PR #4 · 自然预算、Probe + Budget 与独立集流程

当前分支 `feat/natural-budget-test-eval` 基于合并后的 PR #3 `f477d76`，本轮未申请 GPU、未读取独立测试集，也未修改 `main`。新增自然候选预算和 Probe + Budget 首次触发回放，策略摘要增加结果翻转拆分及按截断状态的 token 节省贡献。新增 `train-independent` / `predict` 的冻结探针流程，预留 GSM8K test 100 题和 MATH-500 shuffle 后的 50 题，并加入 `scripts/benchmark_probe_latency.py` 微基准。

本地可见的 Pilot50 缓存仍是旧的 `rollout-v3` 20 题 MATH 结果，未包含本轮要求的 100 题开发集或 OOF 预测。用当前代码对该缓存做了保守离线检查，MATH 的最大自然候选 token 只有 1184，因此 Natural Budget 1664 / 3456 均为 Full-Native 回退，不能用于验证用户给出的目标百分比。没有把目标数值写入代码或伪造实验结果。拿到对应的 rollout-v4 开发集和 OOF 文件后可直接使用 README 中的 `compare-policies` 命令复算。

新增测试后本地完整测试为 158 项通过。

## PR #3 · 答案框停止协议与 Pilot50 离线回放

基于最新 `main`，保留 `37887a2` 判分修复的等价提交 `9de3500`。将缓存版本更新为 `rollout-v4`，MATH-500 预设使用 4096 token、8 个候选和 8 个最早位置。Forced Exit、Fixed Budget 与 Full-Short 从注入的 `\\boxed{` 开始匹配首个完整答案框，支持嵌套与转义花括号，按序列停止并保存原始终止审计字段。新增 CPU 离线 `replay-forced`，不覆盖原始 Pilot50 文件。

使用既有 Pilot50 缓存回放后，MATH-500 的自然候选正确强制回答为 31/86，`earliest_correct_thinking_saving` 为 40.1928%。回放派生文件保存在本地临时目录，原始 ZIP 和 JSONL 未修改。GPU 未申请。

追加修复将 Full-Native 的原始 `final_segment` 纳入当前判分器回放，同时保持轨迹和生成成本不变。Full-Short 重复回放优先复用 raw token 和终止字段。在线答案框停止记录每个序列的闭合长度，避免 PAD 等于 EOS 时把补齐误记为真实 EOS。完整 CPU 测试 148 项通过，统一回放得到 GSM8K Native 22/30、MATH-500 Native 10/20。

## PR #2 · 跨 GPU 续跑与最早正确退出

在 `ed565b3` 上补充实际精度校验。采集追加前核对已有 `model_dtype` 和加载后的模型，特征提取检查全部输入与已有特征记录。精度不一致时保留原输出和配置。缓存格式、指纹和实验设置不变。

`pilot-summary` 新增独立的 `earliest_correct_thinking_saving`，按全部题的原始思考 token 总数计算，无正确自然候选的题贡献零节省。原保守 Oracle 不变。本地 CPU 测试 125 项通过，包含跨精度拒写、部分特征缓存与同精度续跑。本轮未使用 GPU。

## PR #2 · Smoke 后的 Pilot 调整

基于 `main c0c1cce`，包含 `dc83a04` 的符号链接修复。新增 GSM8K、MATH-500 两套预设，预算和候选参数都进入整题指纹。Full-Short 在完整思考结束处复用相同强制回答方式。策略表同时回放 Native 与 Short，Pilot 分数据集报告思考和总生成节省率、长度、候选及翻转分布。未闭合的题在 Short 对照中回退到 Native 并单报占比。OOF、校准与有害退出定义不变。

本地 CPU 测试 117 项通过。覆盖原生 BF16 检查、8 / 16 批量调度、混长 Qwen2 特征对齐、同位置去重、短回答独立判分、双基线核算和旧缓存拒用。只读复核上一版 5 题的 Native 成本，节省的 519 个生成 token 中，思考减少 36，回答阶段减少 483。旧数据缺少 Full-Short，不能据此估算新基线表现。

本轮未连接 Colab。Review 后再用 `init-config` 生成 `rollout-v3` 配置，在新目录重采并检查 T4 实际精度、显存、吞吐与自然候选覆盖。保留原 Smoke 归档。

## 2026-12-24 · 首次 GPU Smoke 和缓存回读

PR #1 已合并。使用未改动的 `main` 提交 `c0c1cce`，在 Colab 单张 Tesla T4 上对 GSM8K train 执行 seed 42 的 5 题 Smoke。先采集一题并检查，再补齐四题。完整答对 4 题，4 题有自然候选，共 5 个候选，强制答对 2 次。无截断或解析失败。保守 Oracle 从 2104 降至 1585 个生成 token，其中只有 36 个来自缩短思考。五题只用于验证流程，尚未运行 Pilot 或训练探针。

本地回读发现 `candidate-table` 在输出目录经过符号链接时可能写出指向错误目录的相对路径。例如 macOS 的 `/var` 映射到 `/private/var`，导致 `load_table` 找不到已有的张量。独立修复分支先解析源目录和表目录，再计算相对路径。受影响的候选表可用原 `features.jsonl` 重新生成，无须重新采集或提取特征。修复后已在四种目录下读回本次 5 个候选，CPU 测试 96 项通过。本次 GPU 运行未使用此修复。

## PR #1 · 首轮外部评审后

在 `6609255` 上追加三项修复。GSM8K 识别单一数值后的英文计数单位和 LaTeX 千位间隔。内层校准在满足约束后依次比较覆盖率、有害退出率和阈值。策略摘要和 HTML 按实际首次退出分类，默认高置信度界限为 0.90。

本地 CPU 完整测试共 95 项通过，覆盖英文计数单位与数学表达式的区分、0.93 单样本校准、错答与解析失败及截断的区分、分类界限独立性和 HTML 分组。已有轨迹和 OOF 文件保留生成时的标签和阈值，复现新判分及校准时请使用新输出目录。等待最终 Review。

## 2026-12-24 · 第一轮 Review 修复

基于 `main` 的 `3ce4ab7`，在 `fix/experiment-pipeline-review` 上工作。本轮提交 PR 后等待外部评审。早期的 `stage1-v1` 配置与缓存不兼容，请从 [README](README.md) 的新配置开始。

### 已完成

- `prompting.py`、`rollout.py`、`answer.py` 与 `candidates.py` 复用原始 token 前缀，逐样本裁剪 EOS，拆分思考和最终答案，记录强制后缀、终止及判分状态。自然候选和固定预算分开。
- `modeling.py` 与 `features.py` 在一次因果 forward 中抽取候选处四层表示和同位置下一 token 熵。隐藏向量只存 float16 张量。逐题指纹、特征索引和题目清单支持续跑及完整性检查。
- `probes.py` 与 `train.py` 完成按题 5 折、内层早停及校准、冻结后外折预测。默认使用末层。`analysis.py` 和 `metrics.py` 直接读取 OOF，统一回放、Oracle、成本和条件错误率。缺预测或特征错位时中止。
- `data.py` 固定 GSM8K train 与 MATH-500 的源版本和抽样顺序。README 与 [方法说明](docs/method.md) 提供最新命令及定义。

### 本地验证

- macOS arm64，Python 3.11.15，PyTorch 2.9.1，Transformers 4.57.6，tokenizers 0.22.2，scikit-learn 1.9.1，Math-Verify 0.8.0。`python -m pytest -q` 共 58 项通过。
- CPU 随机初始化四层 Qwen2，检查真实 `generate` 的单条与批量路径、固定种子续跑、完整序列与独立前缀的 hidden states 和 entropy。受控续写测试覆盖收集、二进制特征、训练、OOF、策略比较与 HTML。Oracle 44% 仅为人工反例的断言。
- 使用官方 tokenizer 和配置核对了模板、单 BOS、EOS 与 PAD 同 ID、关闭标记和默认后缀的 12 个 token。使用固定版本的公开数据验证 5/30/300 题前缀复用和 MATH-500 20 题字段。未读取 GSM8K test。
- 另在本地临时目录中按 README 顺序调用 CLI，使用真实抽样输入、官方分词器、随机小模型 forward 和受控文本续写。确认各阶段可衔接、增量采集和提取可复用、策略表与 HTML 可写出。没有将这些受控输出当作模型实验结果。

### 仍需验证

1. 外部 Review 后再在 A100/L4 执行 README 的 5 题 Smoke。先抽一题核对实际回答格式、推理界限、强制续写、截断与显存，再补齐样本。
2. 重点核查数学等价判分、单位、多答案、空候选以及未闭合的答案框。当前解析失败和截断按未答对计，需与真实的推理错误分开精读。
3. 通过 Smoke 后再执行 30+20 Pilot 和 300 题开发集 OOF。保留完整输出目录和环境版本。检查候选覆盖、各折校准样本数与阈值，避免把开发集表现当作独立测试结果。

没有加载 DeepSeek 权重，没有连接 Colab 或运行真实 GPU 实验。显存峰值、吞吐、准确率、实际节省和过早退出案例尚无实测结论。
