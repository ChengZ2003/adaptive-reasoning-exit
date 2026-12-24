# 方法与评估协议

## 研究问题

冻结 `DeepSeek-R1-Distill-Qwen-1.5B`，令模型先生成完整思考轨迹。对轨迹中自然出现的反思词或段落边界建立候选位置 `t`。在每个位置只保留已经生成的前缀，强制模型直接给出最终答案，并把答案是否正确作为监督标签

\[
y_t = \mathbb{1}[a_t^{forced}=a^*].
\]

其中 `a*` 是数据集标准答案。探针学习

\[
\hat p_t = P(y_t=1\mid h_t),
\]

在第一次满足 `\hat p_t >= τ` 的候选点退出。退出失败且完整轨迹最终正确的样本定义为 Overconfident Premature Exit

\[
y_t=0,\quad y_{full}=1,\quad t=\min\{j:\hat p_j\ge τ\}.
\]

## 特征

- Length probe：当前生成 token 数。
- Entropy probe：当前位置 next-token 分布熵
  \[
  H_t=-\sum_v p(v\mid x_{\le t})\log p(v\mid x_{\le t}).
  \]
- Linear probe：四个相对网络深度 `25%/50%/75%/100%` 的最后非 padding token hidden state 拼接，训练 logistic linear classifier。
- MLP probe：同一向量输入一层小型 MLP。

完整轨迹先生成并保存原始 prompt/generated token IDs。随后由独立的 feature extraction 阶段把这些 IDs 拼接后只做一次 forward，在候选绝对位置读取四个深度的 `float16` hidden state，同时从生成阶段保存的 score 记录读取逐步熵。强制回答属于 separate rollout，最多生成 64 token，不把其未来信息写入候选特征。这样生成和隐状态提取可以分开断点续跑，且不会因重新 decode/re-tokenize 改变对齐。

## 候选点

默认 cue 包括 `hmm`、`wait`、`alternatively`、`let's check`、`therefore`、`thus` 和 `so`，并加入空段落边界。候选点按文本中出现顺序映射到 tokenizer token prefix 长度，优先用完整生成时的原始 token IDs 解码前缀确定边界，候选之间至少间隔 96 token，每题保留至多 5 个。若 tokenizer 无法提供原始前缀映射，代码退化为 `encode(prefix)` 计数，仍不使用未来文本。

## 数据划分与 OOF

Stage 3 默认使用 300 道开发样本。每个候选点继承问题的 `question_id`。5-fold 以 question ID 分组，测试 fold 的问题不会进入训练 fold。每折再从训练部分按 question ID 划出内部验证集，仅用它选择 probe checkpoint 和退出阈值。OOF 概率仅用于开发集诊断和阈值曲线，不能当作独立测试结果。

## 评估

Stage 1 用 5 道 GSM8K fixture 验证端到端 schema 和答案解析。Stage 2 使用 30 道 GSM8K 与 20 道 MATH-500，报告

- 完整推理 token 长度的均值和中位数
- Full Reasoning accuracy
- 候选位置覆盖率
- 生成截断率
- 各候选位置强制回答准确率
- Oracle Early Exit token saving

Stage 4 在独立缓存上比较 Full Reasoning、Fixed Budget、Length、Entropy、Linear 和 MLP。`early_exit.analysis.compare_policies` 按统一的首次退出语义生成这些策略的指标。主要指标为 Accuracy、Token Reduction、Exit Rate、Harmful Exit Rate。Token Reduction 对每题按

\[
1 - \frac{\text{used tokens}}{\text{full generated tokens}}
\]

计算，再取平均。Harmful Exit Rate 以所有实际退出样本为分母，分子是 `full_correct=1` 但强制退出错误的样本。

## 相对 LYNX 的修改

LYNX 在自然 cue token 处使用多层 hidden state 探针，并把退出分数接入 split conformal calibration，重点强调跨数据集复用。当前项目先复用它的 cue 驱动、轻量探针、full rollout 后一次 forward 和缓存组织思想，保留四个网络深度及强制回答监督。

本项目第一阶段有意做了以下简化

1. 先不实现 conformal prediction，阈值由训练折内部验证集选择，避免把尚未验证的保证写成实验结论。
2. 只用 GSM8K/MATH-500 小规模 pilot，先定位中途犯错后自行修正的真实案例。
3. 增加 Length、Entropy 和 Linear 基线，帮助区分 hidden state 的增益与简单长度信号。
4. 增加按时间顺序的 failure replay 和离线 HTML，直接突出第一次阈值 crossing 的错误退出。
5. 暂不引入第二篇论文的 Minimal-Edit 纠错监督。只有在 Failure Case 证据足够后再讨论训练期纠错。

## 风险与验证边界

本地测试使用无模型 fixture，不能验证 DeepSeek tokenizer 的 cue 分词、chat template、hidden state 层数、显存峰值、长序列截断或正式准确率。真实运行前需要在 Colab 做一题 smoke test，检查 `prompt + generated_ids` 与 decode/retokenize 的长度对齐，并核对模型答案格式。任何最终指标都必须来自缓存的正式运行日志，仓库没有编造结果。
