# 方法与评估协议

## 任务和监督信号

冻结 [DeepSeek-R1-Distill-Qwen-1.5B](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B/tree/ad9f0ae0864d7fbcd1cd905e3c6c5b069cc8b562)。令 $P$ 为去掉左 padding 的原始 prompt IDs，$G$ 是逐样本裁剪后的完整生成 IDs，$t$ 是已观察到的推理 token 数，$S$ 是一次独立编码的强制退出后缀。强制续写的输入和标签为

$$
  X_t=P\Vert G[:t]\Vert S,\qquad
  y_t=\mathbf{1}\{\operatorname{grade}(a_t,a^*)=\text{correct}\}.
$$

[官方模板](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B/blob/ad9f0ae0864d7fbcd1cd905e3c6c5b069cc8b562/tokenizer_config.json) 自带 BOS 和以 `<think>\n` 结尾的 assistant 起始标记。渲染后编码与后缀编码均关闭 `add_special_tokens`。实际后缀为 `\n</think>\n\nTherefore, the final answer is \boxed{`，在所固定的分词器上为 12 个 token。措辞是实验设计选项，模板只确定了思考边界。强制续写只输入已观察前缀，保留后缀文本、IDs 和长度。判分时将后缀中 `</think>` 后的部分与原始续写拼接，恢复已经注入的左花括号。

## 轨迹和判分

完整生成与强制续写最多分别为 2048 和 64 token。生成时左 padding，并显式构造 attention mask。按批次的输入宽度截取新增部分，再逐样本按首个有效 EOS 截断，兼容多个 EOS 和 PAD 等于 EOS。若 EOS 正好出现在最后一步，终止原因仍为 `eos`。首个 EOS 计入生成成本，右侧补齐不计。若无 EOS 且耗尽限额，记 `max_new_tokens`。其他未知停止原因会报错。

用原始 ID 定位首个 `</think>`，解码保留特殊标记。`reasoning` 截止于关闭标记之前，`final_segment` 从其后开始，均不含终止 EOS。未关闭思考时最终区为空。总生成长度等于推理、关闭标记、最终回答和 EOS 四段长度之和。完整答案仅从最终区解析。缓存包括原始解答、规范化标准答案、原始模型文本和解析结果。

GSM8K 取 `####` 后的标准答案，完整与强制回答共用同一参考。按花括号配对提取最后一个 `\boxed{...}`，同时支持明确的答案前导词和单独数字。数值用有理数比较，绝对容差 $10^{-6}$，支持千分位、正负小数、百分比、分数和常见单位。MATH-500 采用数据集 answer 字段，另存 solution。非纯数值表达式由 [Math-Verify](https://github.com/huggingface/Math-Verify) 解析和验证，关闭字符串兜底和自动去单位，避免删除运算符或把代数变量当作单位。

GSM8K 额外识别单一数值后分隔的英文计数名词，如 `12\text{ students}` 和 `42 marbles`。除已知单位外，只接受一个符合常见复数形式的词、部分不规则复数或 1 后的少数常见单数名词。数字间的 LaTeX 薄空格按千分位解析，如 `1\,200`。含多项、运算符、附着的单字母变量或不合法数字分组时，不用此规则简化。MATH-500 不使用该扩展。

判分状态为 `correct`、`incorrect`、`parse_failed` 或 `truncated`。后两种保守记为未答对并单列统计。即使截断前曾出现数字或答案框，也不将截断判为正确。人工分析应优先排除格式、解析或截断造成的错误，单独核查真实纠错行为。

## 自然候选与精确预算

按生成顺序对推理区原始 token IDs 做流式解码。`DecodeStream` 缓冲不完整的多字节字符，线索匹配只读取有界左侧上下文和当前 token。默认线索包括 wait、hmm、alternatively、let's check、let us check、double check、double-check 及空行。命中时保留整个 token，并用已选前缀解码校验展示边界。不会为判断右词界而查看下一个 token，因此一个尚未生成完的长词也可能在前缀上触发。

默认首个候选最早在第 96 个 token，间隔至少 96，最多 5 个。按候选序号预设最早位置 96、224、416、704、1088，后面的槽位只在相应长度以后开放。序列最终长度和答案区不参与选点。

Fixed-256、Fixed-512 和 Fixed-1024 各自恰好在达到绝对推理预算时强制回答。若可观察推理长度小于预算则使用自然完整结果。`fixed_answers` 与 `forced_answers` 分开，同位置只生成一次。探针、自然覆盖率和 Oracle 都只考虑自然候选。

## 同一前缀的特征

离线重用 $P\Vert G$，每道有候选的题单独进行一次无 padding 的因果主干 forward，不输入强制后缀。位置按 0 起算

$$
 j = |P|+t-1,\qquad
 H_t=-\sum_v p_j(v)\log p_j(v),\quad
 p_j=\operatorname{softmax}(W_{\rm lm}h^{(L)}_j).
$$

每层的第 $j$ 个向量只依赖 $P\Vert G[:t]$。抽取相对深度 25%、50%、75%、100% 的表示。Qwen2 的 28 层对应 hidden_states 索引 7、14、21、28，索引 0 为嵌入输出，末层包含最终归一化。仅将候选的末层向量送入词表输出层，再做 FP32 log-softmax 和熵计算，单位为 nat。生成阶段不保存全词表分数。

每题 `.pt` 存储形状为 [候选数, 4, 隐藏维数] 的 float16 张量以及题号、候选号、绝对位置、深度和缓存键。特征 JSONL 只追加索引和熵。候选表不放推理全文，也不放完整正确性、总长度或参考解答。独立的题目清单保留校准所需的完整正确性和零候选题。训练检查指纹、唯一键、时间位置、候选数量、向量维数和有限性。

## 训练、校准和 OOF

- 用固定种子抽取 GSM8K train 的嵌套 5、30、300 题。Pilot 包含 30 道 GSM8K 与 20 道探索性 MATH-500。开发集仅用 300 道 GSM8K。题号由数据集、split 和原始索引组成。GSM8K test 独立保留。
- Length 仅输入 $t$，Entropy 仅输入 $H_t$。Linear 和 MLP 只输入选定深度的向量，默认 1.00，可选单层或四层拼接。前三者使用 L2 LogisticRegression。若内部训练子集只有一个类别，逻辑回归显式记录常量预测。MLP 使用一层 32 单元 Tanh、AdamW 和二元交叉熵，默认 batch 64、weight decay 0.001、最多 60 轮，验证损失连续 6 轮无改善时停止并恢复最佳参数。
- 按题打乱，分别将有候选和无候选题分给 5 个外折。每折从其余题按相同分组方式抽约 20% 为内部验证。标准化和学习参数只拟合内部训练子集。验证子集选 MLP checkpoint，再用同一模型的验证概率校准。阈值确定后不重训，直接预测外折。每题只属于一个外折。保留训练、验证、折外题号和每折阈值。
- 校准在 0 和所有不同验证概率上逐题回放，先排除有害退出率超过上限（默认 5%）的阈值，再最大化退出覆盖率。覆盖率相同时选有害退出率更低的阈值，两项均相同时选更高的阈值。无可行退出或验证集无完整答对题时使用刚大于 1 的可表示浮点数，禁止退出。该约束是内部验证经验值，不提供外折风险保证。
- `*_oof.jsonl` 按题号和候选号关联，检查缓存键、位置、概率、折号及同折阈值一致性。重复、缺失或多余预测均报错。按真实 `token_index` 递增，首次 $\hat p_t\ge \tau_{\mathrm{fold}}$ 即退出。未触发或无候选则保留完整回答。另可显式指定固定阈值。开发集回放使用折外预测。候选级 ROC AUC 由 sklearn 计算，并列同分按秩处理。单类别输出 `auc=null` 和 `auc_defined=false`。

## 成本、Oracle 和错误案例

记第 $i$ 题完整生成成本为 $F_i$，实际退出时强制续写长度为 $A_{it}$。主指标按生成 token 汇总

$$
 C_i=\begin{cases}t+A_{it}&\text{退出}\\ F_i&\text{保留完整回答}\end{cases},\qquad
 R=1-\frac{\sum_i C_i}{\sum_i F_i}.
$$

辅助成本 `processed_tokens` 在每次退出时再加注入后缀 $|S|$，另报对应节省率。两者均不包含各策略共有的原始 prompt，不估算缓存重放时间、探针开销或 GPU 加速比。负节省如实保留。

保守 Oracle 仅在完整回答正确、自然候选强制回答正确且成本更低时，选择生成成本最低的候选。其余题保留 $F_i$。所有题都进入总成本分母。人工回归用例中两道题各生成 1000 token，只有一题能在 100 处用 20 个续写 token 正确退出，故 $1-(120+1000)/2000=44\%$。该值只用于测试公式。

记 $E_i$ 为触发退出，$B_i$ 为完整正确，$Y_i$ 为实际策略正确。Accuracy 和退出率均按全部题计算。校准与评估共享以下定义

$$
 \mathrm{Harmful}=\frac{\sum_i E_i B_i(1-Y_i)}{\sum_i B_i},\qquad
 \mathrm{Beneficial}=\frac{\sum_i E_i(1-B_i)Y_i}{\sum_i(1-B_i)}.
$$

输出 `harmful_exit_count / full_correct_count` 和 `beneficial_exit_count / full_incorrect_count`，分母为零时比率为 `null`。所有分类都只检查完整回答正确、策略实际退出且未答对的题。每题只取首次触发的候选，之后更高的概率不参与分类。

| 策略摘要字段 | 计数范围 |
| --- | --- |
| `harmful_exit_count` | 全部有害退出 |
| `valid_wrong_answer_count` | 有效错答，状态为 `incorrect` |
| `high_confidence_wrong_exit_count` | 有效错答中，首次退出概率大于或等于 `high_confidence_threshold` 的题 |
| `parse_failure_count` | 解析失败，状态为 `parse_failed` |
| `truncation_count` | 强制回答截断，状态为 `truncated` |

有效错答、解析失败和截断三项之和等于全部有害退出。高置信度错答是有效错答的子集。只有这个子集作为 Overconfident Premature Exit 候选，仍需精读完整轨迹确认是否自行纠错。高置信度界限默认为 0.90，独立于各折或固定退出阈值。没有预测概率的基线将该界限和对应计数记为 `null`。HTML 按上述子集、其余有效错答、解析失败和截断分组，每例只展示一次。

## 相对 LYNX 的范围

沿用 LYNX 的自然线索、强制退出监督、隐状态探针和离线回放思路。这里采用单模型、绝对预算、开发集分组 OOF 与内部验证经验阈值。未实现 conformal 校准、特权纠错监督或策略训练。模型真实吞吐、显存与数学判分边界仍需在后续 Smoke 阶段核查。
