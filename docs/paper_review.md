# 参考论文与代码复用说明

## LYNX

论文《LYNX: Learning Dynamic Exits for Confidence-Controlled Reasoning》把推理模型的自然反思 cue 视为在线退出候选点。在这些位置读取模型自己的 hidden state，训练轻量 probe 预测“此刻退出是否会得到正确答案”，再用 split conformal prediction 将分数转为可调置信度的退出决策。官方仓库提供 HF-only 数据构建、hidden-state 特征、MLP probe、校准和 benchmark evaluation，也提供可选 vLLM 混合数据构建。

本项目已阅读论文摘要和官方仓库 README，复用的核心接口是

- rollout 先完整生成，再基于自然 cue 定位候选位置
- forced answer 作为候选点标签
- 单次原始 token forward 提取多层 hidden states
- 轻量 Length/Entropy/Linear/MLP probe
- 逐题按候选时间顺序回放首次退出
- JSONL/配置/实验目录的可复现组织

由于本阶段只做 smoke/pilot/探针和 Failure Analysis，尚未复制官方的全局 Hendrycks MATH 数据集构建、多 GPU worker、vLLM builder 或 conformal calibration。当前批量路径仍基于 HF Transformers，优先保证 token 对齐和可审查缓存。阈值先由训练部分内部验证集选择，后续若样本量和分布稳定，再单独实现 split conformal 并比较保证覆盖率。

官方代码入口的对应关系

| LYNX 官方模块 | 当前实现 |
| --- | --- |
| `probing_utils.py` | `early_exit/modeling.py`, `prompting.py`, `candidates.py` |
| `utils.py` | `early_exit/answer.py`, `io.py`, `config.py`, `metrics.py` |
| `build_global_math_dataset.py` | `early_exit/rollout.py` 的 JSONL collector，第一阶段只支持通用问题格式 |
| `train_probe.py` | `early_exit/probes.py` 的四种 probe 与 grouped OOF |
| `early_exit_eval.py` | `early_exit/analysis.py` 的 replay 和 pilot summary |
| conformal calibration | 尚未实现，明确列入后续阶段 |

## Edit, Don't Imitate

《Edit, Don't Imitate: Minimal-Edit On-Policy Distillation for Multimodal Reasoning》研究视觉数学推理中的感知错误。训练阶段使用参考图像描述和验证解作为特权信息，由教师对错误的 on-policy rollout 计算 minimal-edit corrective loss，只让教师不认可的 token 参与纠正。正确 rollout 则接受任务奖励强化学习。推理时不需要参考描述。

这项工作与当前项目的关系是候选的后续纠错方向。当前项目先把“过早退出错误、完整推理后来修正”的案例完整保存并可视化。第一阶段不实现 Minimal-Edit、GRPO、LoRA 或任何纠错监督，也不把论文中的视觉特权信息带入 GSM8K/MATH 实验。

论文摘要和 arXiv 页面已核对。第二篇论文没有纳入代码依赖，避免在尚未证实 Failure Mode 之前扩大工程范围。
