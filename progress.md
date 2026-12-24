# 项目进展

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
