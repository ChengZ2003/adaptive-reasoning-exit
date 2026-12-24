# 项目进展

## 2026-12-24

### 已完成

- 阅读 LYNX arXiv 摘要、官方 GitHub README 和第二篇论文 arXiv 摘要。
- 创建 Python 包 `early_exit`，包括配置、JSONL 原子缓存、答案解析、提示构造、候选位置、可选 Transformers/PyTorch 模型接口、rollout collector、probe、统计和 failure HTML。
- 实现默认配置
  - `DeepSeek-R1-Distill-Qwen-1.5B`
  - 完整生成上限 2048 token
  - 强制回答上限 64 token
  - greedy 默认，支持 temperature/top-p
  - cue/段落候选，最小间隔 96，最多 5 个
  - 25%、50%、75%、100% hidden-state 深度，float16 缓存
  - 左 padding、attention mask 最后非 padding token
- 实现按 `question_id` 分组的 5-fold OOF 探针接口和 Length/Entropy/Linear/MLP 四种基线，阈值只从每折训练部分的内部验证集选择。
- 增加原始 token ID 解耦的 hidden-state extraction、可选左 padding 批量生成、float16 二进制特征缓存和 Full/Fixed/Probe 策略比较接口。
- 实现首次阈值 crossing replay、harmful exit 定义和离线 Failure Case HTML。
- 加入 5 题 GSM8K smoke fixture、本地单元测试、README、方法说明和论文复用说明。

### 测试

在当前 Mac 环境中运行 `python -m pytest -q`。测试只依赖 Python 标准库，覆盖候选间隔、段落候选、答案解析、配置/JSONL 往返、探针概率、分组 OOF 和 HTML 输出。

### 未验证风险

- 本机未安装 torch/transformers，没有下载或运行 DeepSeek 模型。`pytest` 也未安装，因此使用等价的标准库 fixture harness 和 `compileall` 完成了本地逻辑测试。
- 尚未验证 DeepSeek chat template、真实 tokenizer 的 cue 分词、完整 prompt+生成 token 对齐、hidden state 层编号、A100/L4 显存和 2048 token 长序列吞吐。
- 尚未运行正式 GSM8K/MATH-500，因此没有任何实验结果、准确率或 Failure Case 结论。
- `collect` 的强制回答为独立提示生成，真实模型运行后需要人工核对与官方 LYNX prompt style 的差异。
- Conformal Prediction、多卡/vLLM、外部测试集和第二篇论文的纠错监督尚未实现。

### 下一步

1. 在 Colab 安装 requirements，先用 1 题检查模型加载、chat template、token 对齐和显存。
2. 运行 5 题 Stage 1，人工打开 failure HTML 并检查每个 forced answer。
3. 再运行 Stage 2/3，确认 question ID 分组没有泄漏后决定是否加入 conformal calibration。
