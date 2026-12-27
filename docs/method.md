# 方法与评估协议

## 任务和监督信号

冻结 [DeepSeek-R1-Distill-Qwen-1.5B](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B/tree/ad9f0ae0864d7fbcd1cd905e3c6c5b069cc8b562)。令 $P$ 为去掉左 padding 的原始 prompt IDs，$G$ 是逐样本裁剪后的完整生成 IDs，$t$ 是已观察到的推理 token 数，$S$ 是一次独立编码的强制退出后缀。强制续写的输入和标签为

$$
  X_t=P\Vert G[:t]\Vert S,\qquad
  y_t=\mathbf{1}\{\operatorname{grade}(a_t,a^*)=\text{correct}\}.
$$

[官方模板](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B/blob/ad9f0ae0864d7fbcd1cd905e3c6c5b069cc8b562/tokenizer_config.json) 自带 BOS 和以 `<think>\n` 结尾的 assistant 起始标记。渲染后编码与后缀编码均关闭 `add_special_tokens`。实际后缀为 `\n</think>\n\nTherefore, the final answer is \boxed{`，在所固定的分词器上为 12 个 token。措辞是实验设计选项，模板只确定了思考边界。强制续写只输入已观察前缀，保留后缀文本、IDs 和长度。判分时将后缀中 `</think>` 后的部分与原始续写拼接，恢复已经注入的左花括号。

## 轨迹和判分

完整生成与强制续写最多分别为配置中的完整上限和 64 token。生成时左 padding，并显式构造 attention mask。Native 按批次的输入宽度截取新增部分，再逐样本按首个有效 EOS 截断，兼容多个 EOS 和 PAD 等于 EOS。Forced Exit、Fixed Budget 和 Full-Short 从注入的 `\\boxed{` 开始扫描答案框，按解码后的 token 前缀维护花括号深度。嵌套花括号会增加深度，奇数个反斜杠后的花括号视为转义，token 恰好包含首个闭合花括号时也计入结果。每个序列在首个完整答案框后独立停止。若 64 token 内没有闭合答案框，记 `truncated`。若 EOS 正好出现在最后一步，终止原因仍为 `eos`。首个 EOS 计入生成成本，右侧补齐不计。若无 EOS 且耗尽限额，记 `max_new_tokens`。其他未知停止原因会报错。

强制回答同时保存有效续写和原始停止审计字段。`generated_token_ids` 与 `generated_length` 截止首个完整答案框，`raw_generated_token_ids` 与 `raw_generated_length` 保留模型返回的原始序列，`raw_termination_reason` 保留原始终止信息，`effective_termination_reason` 可为 `answer_box`。Native 不安装答案框停止条件，协议保持原样。

用原始 ID 定位首个 `</think>`，解码保留特殊标记。`reasoning` 截止于关闭标记之前，`final_segment` 从其后开始，均不含终止 EOS。未关闭思考时最终区为空。总生成长度等于推理、关闭标记、最终回答和 EOS 四段长度之和。完整答案仅从最终区解析。缓存包括原始解答、规范化标准答案、原始模型文本和解析结果。

GSM8K 取 `####` 后的标准答案，完整与强制回答共用同一参考。按花括号配对提取最后一个 `\boxed{...}`，同时支持明确的答案前导词和单独数字。数值用有理数比较，绝对容差 $10^{-6}$，支持千分位、正负小数、百分比、分数和常见单位。MATH-500 采用数据集 answer 字段，另存 solution。非纯数值表达式由 [Math-Verify](https://github.com/huggingface/Math-Verify) 解析和验证，关闭字符串兜底和自动去单位，避免删除运算符或把代数变量当作单位。

GSM8K 额外识别单一数值后分隔的英文计数名词，如 `12\text{ students}` 和 `42 marbles`。除已知单位外，只接受一个符合常见复数形式的词、部分不规则复数或 1 后的少数常见单数名词。数字间的 LaTeX 薄空格按千分位解析，如 `1\,200`。含多项、运算符、附着的单字母变量或不合法数字分组时，不用此规则简化。MATH-500 不使用该扩展。

两套数据都支持 Markdown 标题 `**Answer:**` 与 `**Final Answer:**`，保留标题后的完整表达式。GSM8K 另识别 `1,\!350` 中的千位排版和 `40\ \text{minutes}` 中单位前的转义空格。仍检查数字分组和单位，不从任意句子猜取数字，也不做小时与分钟之间的换算。既有缓存保留采集时的标签，复核历史结果时请记录判分代码版本。新旧判分结果应放在不同目录。

判分状态为 `correct`、`incorrect`、`parse_failed` 或 `truncated`。后两种保守记为未答对并单列统计。即使截断前曾出现数字或答案框，也不将截断判为正确。人工分析应优先排除格式、解析或截断造成的错误，单独核查真实纠错行为。

## 自然候选与精确预算

按生成顺序对推理区原始 token IDs 做流式解码。`DecodeStream` 缓冲不完整的多字节字符，线索匹配只读取有界左侧上下文和当前 token。默认线索包括 wait、hmm、alternatively、let's check、let us check、double check、double-check 及空行。命中时保留整个 token，并用已选前缀解码校验展示边界。不会为判断右词界而查看下一个 token，因此一个尚未生成完的长词也可能在前缀上触发。

GSM8K Pilot 首个候选最早在第 32 个 token，间隔至少 24，最多 6 个，`earliest_tokens=[]`。MATH-500 Pilot 的完整生成上限为 4096，最早 96，间隔至少 96，最多 8 个，按序号限定最早位置 96、224、416、704、1088、1664、2560、3456。序列最终长度和答案区不参与选点。

精确预算取自配置的 `fixed_budgets`，随每题记录。GSM8K 预设为 64、128、256、512，MATH-500 为 256、512、1024。达到预算时恰好在该位置强制回答，未达到则按对应基线保留完整回答。空列表关闭固定预算。自然候选、预算和 Full-Short 在同题同一位置只续写一次，结果按用途分别记录。探针、自然覆盖率和 Oracle 都只考虑自然候选。

## 两个完整思考基线

- **Full-Native** 用原始完整生成和原判分结果。
- **Full-Short** 在自然闭合的题上取 $T=\text{reasoning\_token\_count}$，用 $X_T$ 生成。前缀恰好停在原始 `</think>` 之前，不保留原关闭标记或答案。沿用相同的 `forced_exit_suffix`、greedy、续写上限和判分器。独立保存 `full_short_answer`、`full_short_correct`、`full_short_status`、原始续写文本、IDs、终止原因和含 EOS 的续写长度 `full_short_generated_length`。基线续写本身不计早退。

当 `close_token_count == 1` 时，即使 $T=0$ 或原最终回答被截断也适用。思考未闭合时标记 `full_short_applicable=false`，短回答、标签、状态与长度为空。为保持两组分母相同，Short 对照在此类题上回退到 Native，并单列不适用题数和比例。已生成的短回答即使解析失败或截断也按自身状态计分。旧版 rollout 无法推断这些标签，需新目录重采。

## 同一前缀的特征

离线重用 $P\Vert G$，每批有候选的题共用一次因果主干 forward，不输入强制后缀。特征提取只在右侧补齐，并传入 attention mask，补齐位不参与选点。位置按原序列从 0 起算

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

自然预算策略只检查观察到的自然候选，取首个 $t\ge B$ 的候选，缺少该候选时回退 Full-Native。它不会使用未来的完整思考长度来合成退出点。Probe + Budget 按时间顺序在首个 $\hat p_t\ge\tau$ 或 $t\ge B$ 的自然候选处退出。两者都不满足时保留 Full-Native。

开发集完成后可使用 `train-independent --formal-independent` 固定正式配置和单一训练/验证拆分。配置为 `depth=all, epochs=100, batch_size=32, patience=10, max_harmful_exit_rate=0.1, hidden_dim=32, seed=42`。命令保存 probe 权重、StandardScaler 的 mean/scale、阈值、题目 ID、配置和表哈希。`predict` 只接受与开发题完全不相交的候选表。GSM8K 官方 test 100 题与 MATH-500 未使用的 50 题只在数据源层预留，本阶段不读取。

## 成本与双基线回放

对每个基线 $b$，记第 $i$ 题完整生成成本为 $F_i^b$，在 $t$ 位置强制续写长度为 $A_{it}$。Native 的成本为原 `generated_length`，Short 适用时为 $T_i+A_{iT_i}$。固定预算与探针在两组回放中使用相同的退出决定。未触发的题使用相应基线的成本和正确性。令 $D_i$ 为策略实际思考长度，按全部题的总量计算

$$
 (D_i,C_i^b)=\begin{cases}(t,t+A_{it})&\text{退出}\\ (T_i,F_i^b)&\text{未退出}\end{cases},\qquad
 R_{\rm think}=1-\frac{\sum_i D_i}{\sum_i T_i},\qquad
 R_{\rm total}^b=1-\frac{\sum_i C_i^b}{\sum_i F_i^b}.
$$

策略表顶层保留与 Native 比较的指标。`vs_full_native` 与 `vs_full_short` 各自给出回放总量、`accuracy`、`accuracy_delta`（策略准确率减基线准确率）、`thinking_token_reduction` 和 `token_reduction`。两个基线互相比时各自保留自身的回答。负节省如实保留，零分母返回 `null`。

- `thinking_tokens` 与 `final_answer_tokens` 相加等于 `total_generated_tokens`。这里的回答成本包含所有思考以外的生成 token，包括 Native 生成的关闭标记和实际生成的 EOS。原始轨迹的 `final_answer_token_count` 仍只记答案正文。
- `injected_suffix_tokens` 单列注入的输入。强制退出或使用短回答时各计一次 $|S|$。`processed_tokens` 为总生成加注入，`processed_token_reduction` 的基线也计入相应后缀。均不含公共 prompt、离线采集开销或探针开销，不能直接换算成 GPU 加速比。

策略摘要还报告原本正确而早停答错、原本有效错答而早停答对、原本截断而早停答对的计数，并把节省 token 按 Native 截断状态拆成 truncated / not_truncated 两组。每组保留题数、退出数、基线/实际/节省 token 和占总节省的比例。

## Probe 检查延迟微基准

`python -m scripts.benchmark_probe_latency` 不是在线解码实现。它在小样本上测量两条检查路径。复用路径读取已有逐题 FP16 hidden-state 缓存并调用冻结 probe，重新编码路径对同一批候选逐个使用 prompt 加上该候选之前的生成前缀，再调用同一个 probe。默认最多 30 个候选和 batch size 1，支持 warmup、CUDA 同步和概率一致性检查。输出复用/重编码延迟、每候选平均延迟、实际 forward 次数和额外处理 token，不使用 estimated FLOPs。

## Pilot 与保守 Oracle

对每个基线分别筛选。仅当该基线答对、自然候选强制回答也答对且生成成本严格更低时，选择总生成成本最低的候选，平局取最早位置。其余题沿用该基线。两项 `thinking_oracle_saving` 和 `total_oracle_saving` 分别将同一组 Oracle 决策代入上式的思考和总量节省率。两种基线的正确性和成本可能不同，允许选中不同候选。`oracle_token_saving` 保留 Native 总量口径。人工回归例中，两题各生成 1000 token，只有一题能在 100 处用 20 个续写 token 正确退出，节省率为 $1-(120+1000)/2000=44\%$。

独立指标 `earliest_correct_thinking_saving` 只使用自然候选的强制回答标签。令 $T_i$ 为原始思考长度，$t_i^*$ 为按 token 顺序首次答对的位置。没有候选或没有任何候选答对时，取 $t_i^*=T_i$，该题节省量为零。分母为组内全部题的原始思考 token 总数，若为零则返回 `null`。

旧版 Pilot 缓存可以使用 `replay-forced` 在 CPU 上派生 v4 结果。回放读取旧记录的原始强制续写 token，按同一答案框检查器截断到首个完整闭合点，然后重新判分。Full-Native 也使用当前 `grade()` 重判原始 `final_segment`，只更新统一判分标签，不修改原始轨迹和生成成本。输入 JSONL 保持不变，回放输出必须写到独立路径。在线生成通过停止条件记录答案框闭合长度，PAD 等于 EOS 时不会把补齐 token 记作真实 EOS。已有 Pilot50 缓存的 MATH-500 回放基准是 86 个自然候选、31 个正确强制回答，`earliest_correct_thinking_saving` 约为 40.19%。该数字用于协议回归检查，不代表重新生成。

$$
 R_{\rm earliest}=\frac{\sum_i (T_i-t_i^*)}{\sum_i T_i}.
$$

这一诊断允许完整回答错误，也允许最早答对时的总生成成本更高。它忽略最终回答和注入后缀的长度，使用事后标签，不参与实际退出、阈值校准或保守 Oracle 选点。

总体与 `by_dataset` 分组独立计算。混合组只评估各题共同配置的固定预算。思考长度分位数用线性插值，候选数分布含零候选题。按时间排列自然候选，首次正确位置分别按绝对 token 与从 1 起算的候选序号计数，未出现记为 `none`，各序号准确率只统计有该序号的题。翻转只看自然候选的强制回答，解析失败和截断按错处理。全对和全错分别计数，混合序列中只要有对后变错就归入“先对后错”，包括随后再次答对的情形。其余混合序列归入“延迟变对”。无候选单列。

## 有害退出与错误案例

记 $E_i$ 为触发退出，$B_i$ 为 Full-Native 正确，$Y_i$ 为实际策略正确。Accuracy 和退出率均按全部题计算。校准、回放顶层的有害退出统计和 HTML 仍共享以下定义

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
