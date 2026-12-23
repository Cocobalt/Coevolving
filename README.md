# Coevolving

MManager 研究如何用用户对**任务结果**的反馈，持续改进记忆的写入、修订与上下文压缩。在每个主题的独立库中，经验既可以指导 Manager 保留或省略哪段材料，也可以在当前任务确需时交给 Actor 执行。在线服务每个请求正式回答一次。

## 12 月 23 日审阅入口

**[方法、数据流、实现缺口及两阶段方案](docs/MManager_Review_20261223.md)** · [结果与图](results/20261223/README.md) · [归因和迁移回放](evaluation/memorybench_credit_20261223/) · [脱敏逐题数据](evaluation/memorybench_credit_20261223/data/)

| 范围 | 已经观察到什么 |
|---|---|
| 在线 v9.2 | 每域 600 次冷启动服务。818 道共同有效题上，服务后三轮平均 0.6328，v4_fixed 为 0.6251，Vanilla 为 0.6395 |
| 开发 v9.7 | 经验可参与原文选择及已有版本修订。433 个已选择的冻结位置上，方法交付相对移除均差 +0.00034，区间跨零。尚无全量在线分数 |
| 独立归因回放 | 39 个旧服务位置补入指定段相对补其他段 +0.2282。164 道跨材料新题上，加入归因相对直接归纳 −0.0171，区间跨零 |

**下一步待验证**　固定 Actor 和原始反馈，分别测试强模型只负责归因和强模型负责完整管理流程。先确认哪些变化能改善新任务，再用 4B 验证管理策略是否会被后续反馈持续改进。

### 从代码看一次请求

1. [选择是否查库](code/mmanager/continual_harness/feedback_prepare.py) → [用经验约束原文取舍](code/mmanager/continual_harness/feedback_evidence.py) → [核查实际交付并首答](code/mmanager/continual_harness/runtime.py)。
2. [解释对应原回答的反馈](code/mmanager/continual_harness/feedback_update.py) → [关联真实选材与使用轨迹](code/mmanager/continual_harness/feedback_trace.py) → [跨案例归纳](code/mmanager/continual_harness/feedback_cases.py) → [在一个库内维护任务经验与两类管理策略](code/mmanager/continual_harness/storage.py)。
3. [单独定位漏选](evaluation/memorybench_credit_20261223/attribution.py)及[新材料迁移](evaluation/memorybench_credit_20261223/transfer.py)仅用于开发回放，归因假设与原始用户反馈分开保存。

[运行开发版](#运行当前反馈策略) · [在线清单和版本](evaluation/memorybench_induction_20261215/README.md) · [反馈闭环检查](tests/test_feedback_cycle.py)

在仓库根目录复核数值无需模型服务。标准库可计算均值和计数，配对区间需要 NumPy。

```bash
python3 evaluation/memorybench_credit_20261223/summarize.py
```

## 12 月 16 至 19 日的历史对照

| 证据 | 观察 | 适用范围 |
|---|---|---|
| [12 月 16 日七组冷启动](results/20261216/README.md) · [实测代码](https://github.com/Cocobalt/Coevolving/tree/728a18cebdb650d319494b1971e01ae57d501ee8) | 817 道共同有效题上，旧版 Coevolving 第 1–5 轮平均比 Vanilla 低 0.02452，配对 95% 区间为 [−0.04028, −0.00985] | 持续更新任务经验，两类管理策略冻结 |
| [12 月 18 日联合归纳](results/20261218/README.md) · [回放代码](evaluation/memorybench_feedback_20261218/) | 72 条文字反馈中，开放联合判断产生 3 条依据不足的管理策略提议。要求依据后为 0 条，另有 8/8 条明确的构造指令写入正确视图 | DeepSeek V4 Flash 固定历史回放和独立写入对照 |
| [12 月 19 日反馈归因](results/20261219/README.md) · [匿名逐项数据及复算](evaluation/memorybench_attribution_20261219/) | 509 条服务反馈中，第二轮有 508 组直接归因共同完成。两模型原本共同指认的 206 次里，置换反馈后有 77 次仍共同指向原环节和版本 | 4B 和 9B 独立诊断，另有 60 个构造对照。置换衡量敏感度，不能直接估计错误率 |

可用 Python 标准库复核[七组逐题分数](evaluation/memorybench_cold_20261215/paired_scores.csv)和归因表格。匿名记录保留类别、版本对应关系和校验结果。未公开的原始对话和自由文本解释限制了独立语义复核。

```bash
python3 evaluation/memorybench_cold_20261215/check_scores.py
python3 evaluation/memorybench_attribution_20261219/verify.py
```

## 12 月 15 日反馈迁移审计

**[分析和下一步建议](docs/MManager_Transfer_Audit_and_Next_Steps_20261215.md)** · [开发实验与审计报告](results/20261215/README.md#transfer-audit) · [数值表与复算](evaluation/memorybench_transfer_20261215/) · [小规模三组对照](evaluation/memorybench_scoped_20261215/)

`m69@7` 表示当前库内记忆 69 的第 7 版。旧版的一次更新把第 7 版变成第 8 版，来源多了一条，正文仍沿用另一项研究的人名和机构。新版区分了每项反馈能修改的对象，但在 JRE-L 的两篇报道中，同类术语解释要求仍停留在单个案例。现有成绩尚未证明跨对象的净收益。

本次历史复核把旧版 3,000 次服务每两批合并，保留原始顺序和重复样本。后续五轮逐请求写回的结果见 [12 月 16 日报告](results/20261216/README.md)。

## 12 月 14 日离线与在线联合诊断

**[从分析稿开始阅读](docs/MManager_Offline_Online_Diagnosis_20261214.md)** · [在线逐轮结果与图](results/20261214/README.md#online) · [9,009 份评分与复算入口](evaluation/memorybench_online_20261214/) · [实际选材对照代码](evaluation/memorybench_online_20261214/replay.py)

离线 443 题全部能在在线 819 题中按原始请求匹配。共同的 443 题中，414 题的 Actor 输入从第 0 轮到第 10 轮从未改变。另有 101 道依赖语料的问答，主实验均分从 0.4178 降至 0.3198。在这 101 题的独立贪心回放中，固定计划和候选后，同一 4B 改成只选原文编号，均分从 0.3891 升至 0.4881。该对照检验原文选择，尚不能证明持久经验迁移。

## 12 月 14 日基础框架和双裁判结果

[完整方法与流程图](docs/MManager_Base_Harness_Method_20261214.md) · [为什么两类策略没有更新](docs/MManager_Base_Harness_Method_20261214.md#policy-audit) · [四组分区、九个数据集、配对区间与成本](results/20261214/README.md) · [逐题成绩和复核代码](evaluation/memorybench_base_20261214/)

在 MemoryBench 的同一批 443 道开发题上，每种方法每题只回答一次。两位裁判分别对全部 1,772 份答卷评分。下表是各方法的逐题均分，范围为 0–1。

| 裁判 | Vanilla | 反馈案例 RAG | MManager v6 | MManager 基础 TF |
| --- | ---: | ---: | ---: | ---: |
| Qwen3.5-27B | 0.5937 | 0.5884 | 0.5576 | 0.6014 |
| DeepSeek V4.1 Flash | 0.5790 | 0.5780 | 0.5550 | 0.5820 |

基础 TF 在两位裁判下均优于 v6。相对 Vanilla，两组均分差的 95% 配对区间都跨过零。基础 TF 在 1,770 条历史中有 1,205 条触发持久修改。4B 提出的 2,233 条可解析变化全部属于任务经验。386 题读到完整的任务版本，送审材料中没有引用任务版本的项目，11 题通过原始材料或其摘要获得补充。现有结果没有证实管理策略自我改进。

## 12 月 12 日 MemoryBench 全量结果

在九个按数据集独立建立的记忆库上，四组 MManager 各完成相同的 443 道冻结首答。下表是官方裁判给出的逐题均分，取值 0–1。总体按题数加权。

| 记忆策略 / 上下文策略 | SS（150） | SL（143） | LS（150） | 总体（443） |
| --- | ---: | ---: | ---: | ---: |
| Vanilla（Qwen3.5-9B） | 0.7213 | 0.6074 | 0.4307 | 0.5861 |
| 固定 / 固定 | 0.7107 | 0.5724 | 0.4327 | 0.5719 |
| 固定 / 动态 | 0.7013 | 0.5811 | 0.4260 | 0.5693 |
| 动态 / 固定 | 0.6887 | 0.5662 | 0.4140 | 0.5561 |
| 动态 / 动态 | 0.6887 | 0.5785 | 0.4320 | 0.5662 |

双动态组比 Vanilla 低 0.0199 分。这个设置在 1,770 条历史中未写入任务记忆或策略，却向 266/443 道题交付了历史材料。四组均未形成可供后续调用的策略版本。[完整报告、逐题成绩与读写统计](results/20261212/README.md)

## 阅读代码

| 要回答的问题 | 入口 |
| --- | --- |
| 一次请求、回答、反馈、重答和冻结首答如何衔接？ | [运行时与 9B 输入](code/mmanager/continual_harness/runtime.py) |
| 新版如何约束修改对象、分开召回和按编号交付？ | [按变化绑定旧版本](code/mmanager/continual_harness/scoped_update.py) · [参考语料与案例检索](code/mmanager/continual_harness/scoped_prepare.py) · [同输入复用](evaluation/memorybench_scoped_20261215/cache.py) |
| 4B 怎样提炼反馈、匹配旧版本并提交局部编辑？ | [基础流程与共享预算](code/mmanager/continual_harness/base_harness.py) · [Update](code/mmanager/continual_harness/base_update.py) |
| 两路检索、一次补读和材料审核如何执行？ | [基础 TF 与案例 RAG 共用的 Prepare](code/mmanager/continual_harness/base_prepare.py) · [v6 工具循环](code/mmanager/continual_harness/policy_1208.py) |
| 策略怎样读取、采用、关联反馈和修订？ | [三种用途与四臂冻结](code/mmanager/continual_harness/coevolution.py) · [新对象对照](code/mmanager/run_policy_transfer.py) |
| 怎样确认过去的用户反馈支持这条记忆，并且它适用于当前题？ | [反馈审核](code/mmanager/continual_harness/feedback_gate.py) |
| 来源、版本、容量、FTS5 与向量检索如何实现？ | [SQLite 存储与检索](code/mmanager/continual_harness/storage.py) |
| 既有对话如何转成历史请求、实际回答和反馈？ | [MemoryBench 数据适配](code/mmanager/continual_harness/memorybench.py) |
| 单库、混合库和两个读取策略怎样评测？ | [MemoryBench 评测入口](evaluation/memorybench.py) · [官方裁判适配](evaluation/score_memorybench.py) |
| Banking 怎样分块更新、逐窗冻结？ | [ServeLearnBench Banking 适配](evaluation/banking.py) |
| 教师示范和同状态分支如何采集？ | [采集入口](code/mmanager/run_collect_mmanager.py) · [分支实现](code/mmanager/continual_harness/collection_1208.py) |

## 最小运行

在 Linux 或 macOS 的仓库根目录运行。核心要求 Python 3.11+、支持 FTS5 与序列化的 SQLite，以及三个 OpenAI 兼容的服务。管理器需要支持 JSON Schema，向量服务需要支持 `/embeddings`。Banking 使用上游指定的 Python 3.12+。两个 tokenizer 目录应各含与部署模型一致的 `tokenizer.json`。

```bash
python -m pip install -r requirements.txt
python code/mmanager/run_mmanager.py --help

# Bash。将地址和 tokenizer 目录换成自己的部署。
export MANAGER_URL=http://127.0.0.1:8001/v1
export ACTOR_URL=http://127.0.0.1:8002/v1
export EMBEDDING_URL=http://127.0.0.1:8003/v1
models=(--manager-url "$MANAGER_URL" --actor-url "$ACTOR_URL" --embedding-url "$EMBEDDING_URL"
        --manager-tokenizer models/Qwen3.5-4B --actor-tokenizer models/Qwen3.5-9B)

python code/mmanager/run_mmanager.py stream "${models[@]}" \
  --work-dir runs/example --input examples/feedback.jsonl
```

示例先摄入一段包含真实角色顺序的虚构更正，再对一个新对象做冻结首答。终端输出包含实际交付材料和回答。每次独立服务流使用自己的工作目录。有鉴权的部署从环境变量 `MMANAGER_API_KEY` 读取凭据。服务入口默认为双路检索、独立引用消息和反馈审核。使用 `--no-feedback-gate` 开放交付。[示例输入](examples/feedback.jsonl) · [完整命令行](code/mmanager/run_continual_tf.py)

## 运行当前反馈策略

沿用上面的模型设置。默认反馈版本是 v7。下方显式运行 v9.7，自动使用 project 渲染。每种协议使用独立的空工作目录。两类管理策略可以分别选 `fixed` 或 `dynamic`。`--joint-feedback` 仅兼容历史命令。

```bash
python code/mmanager/run_mmanager.py stream "${models[@]}" \
  --base-harness scoped_induction_feedback --feedback-version v9.7 --max-answers 1 \
  --memory-policy dynamic --context-policy dynamic \
  --work-dir runs/feedback-v97 --input examples/feedback.jsonl
```

示例声明原请求、旧答和用户更正的对应关系。单条更正不会触发需要六个可索引事件的批量归纳。实际在线归因还需要保留当时的决策轨迹和真实交付结果。

## 运行 12 月 14 日基础框架

用上面的 `models` 设置运行 `feedback_case_base_v1`。基础 TF 会更新持久经验，案例 RAG 只归档历史。两者共用案例检索和上下文编译。只有服务流具备可信的单一用户身份时才可加 `--trusted-user-scope`，本轮 MemoryBench 关闭该选项。

```bash
python code/mmanager/run_mmanager.py stream "${models[@]}" --base-harness base_tf \
  --work-dir runs/base-example --input examples/feedback.jsonl
```

完成下文的 MemoryBench 数据准备后，按以下命令生成两个配置的冻结首答。已有逐题分数可直接用最后一行复算，无需模型服务。

```bash
for policy in case_rag base_tf; do
  for group in Short-Short Short-Long Long-Short; do
    python -m evaluation.memorybench "${models[@]}" --group "$group" \
      --bank-scope single --read-policy "$policy" --model-revision 1211 \
      --work-dir runs/memorybench || exit 1
  done
done
python evaluation/memorybench_base_20261214/summarize.py
```

## 运行 v6 反馈策略协议

v6 的协议为 `coevolution_feedback_provenance_v6`。终止 Update 分别决定本题的上下文与三个持久视图，能在原预算内纠正无效读取或任务条目的反馈来源遗漏。在线 Update 可以核对实际 Prepare 审核和省略的候选。对固定历史，系统只记录原回答及其反馈。[12 月 11 日四部分方法](docs/MManager_Feedback_Policy_Coevolution_20261211.md) · [12 月 8 日方法与 443 题结果](docs/MManager_Motivation_Method_20261208.md)

诊断小样本时，MemoryBench 评测入口可以加 `--collect-decisions`。建库阶段的采样保存在各库的 SQLite `decision_samples` 表中；冻结首答的逐次调用位于对应答卷 JSON 的同名字段。带采样的输出放在分区目录下的 `decision_capture/`，可与既有普通评测缓存并存。

在同一组模型端点上启用 `--policy-evolution`。每个请求正式回答一次，随后接收反馈。Update 优先检索旧任务版本。两类策略均可设为 `fixed` 或 `dynamic`，每个组合使用独立的工作目录。四组均可更新任务经验。服务流的 `delayed_feedback` 操作以请求 ID 和实际 `answer_ref` 绑定后来收到的反馈。

```bash
python code/mmanager/run_mmanager.py stream "${models[@]}" --policy-evolution \
  --memory-policy dynamic --context-policy dynamic --collect-decisions \
  --work-dir runs/feedback-policies --input examples/feedback.jsonl
python code/mmanager/run_policy_transfer.py "${models[@]}" --stream examples/transfer_fixture.json \
  --work-dir runs/transfer
```

MemoryBench 四臂入口使用 `--read-policy coevolution`，同时指定 `--memory-policy` 和 `--context-policy`。短续程采集在 JSON 环境配置中指定 `"protocol": "feedback-coevolution"`。Prepare 的四个候选对当题首答计分。Update 的四个候选共享当时的实际回答与反馈，再经历一条保有原回答和反馈的训练日志以及一道未来题。等效根动作复用后效，不同效果才可能产生非零优势。当前实测均为冻结权重。[采集入口](code/mmanager/run_collect_mmanager.py) · [资格与时序](code/mmanager/continual_harness/service_stream_1208.py) · [用例](tests/test_short_feedback_credit.py)

## MemoryBench

正式对照的 443 道题属于 SS（150）、SL（143）、LS（150），来自 9 个具名数据集、1,770 条历史。以下命令中的 `single` 按具名数据集建库，按种子 42 打乱各自训练对话。`mixed` 按长度组共享一个库，使用固定题单中的原顺序。相同建库方式下，`open` 与 `feedback` 读取同一个已冻结快照。每题独立作答一次，输出长度沿用该数据集的 UNO 上限。[题号、顺序和输出上限](evaluation/uno_manifest.json)

准备 MemoryBench 均衡版 Arrow 数据和上游源码。下面的 `hf` 命令来自 Hugging Face CLI。

```bash
git clone https://github.com/THUIR/MemoryBench.git benchmarks/MemoryBench/code
git -C benchmarks/MemoryBench/code checkout 0b34dc1b39ca23236f381df03de7fe20f77f8c15
hf download THUIR/MemoryBench --repo-type dataset --revision 3acd60a4bd35b43b408f0e6db4c5f1e88df5e96d \
  --local-dir benchmarks/MemoryBench/balanced
git -C benchmarks/MemoryBench/code worktree add ../judge 29e1012f165e7e8bb42bc4c6d97a9f799db2011d
```

沿用上面的 `models` 参数，在同一批独立库上依次生成两种策略的首答。改为 `--bank-scope mixed --read-policy open` 即可运行新版混合库开放交付。用 `Short-Long`、`Long-Short` 选择其他分组。

```bash
for policy in open feedback; do
  python -m evaluation.memorybench "${models[@]}" --group Short-Short \
    --bank-scope single --read-policy "$policy" --work-dir runs/memorybench
done
```

评分单独运行。安装上游裁判 checkout 的评测依赖，配置 `EVALUATE_BASE_URL` 与 `EVALUATE_API_KEY` 后执行以下命令。默认使用正式结果的 `deepseek-v4.1-flash-1017-B300-elastic` 服务名。裁判使用官方 rubric，每份有效评分绑定本次答卷。[官方评分分支](https://github.com/THUIR/MemoryBench/tree/29e1012f165e7e8bb42bc4c6d97a9f799db2011d)

```bash
python -m evaluation.score_memorybench --group Short-Short \
  --judge-code benchmarks/MemoryBench/judge --data-root benchmarks/MemoryBench/balanced \
  --predictions runs/memorybench/single/Short-Short/feedback/predict.json
```

下面的历史复现命令应在 12 月 12 日的 v4 代码快照运行（`git checkout dfe5121`）。沿用上面的模型、数据和裁判配置，每个组合单独建库，并在 SS、SL、LS 上生成和评分。[实验代码快照](https://github.com/Cocobalt/Coevolving/tree/dfe5121228e2aaa7439704be621826204b721c75)

```bash
for memory in fixed dynamic; do
  for context in fixed dynamic; do
    for group in Short-Short Short-Long Long-Short; do
      python -m evaluation.memorybench "${models[@]}" --group "$group" \
        --bank-scope single --read-policy coevolution \
        --memory-policy "$memory" --context-policy "$context" \
        --model-revision 1211 --work-dir runs/memorybench || exit 1
      arm_dir="runs/memorybench/single/$group/coevolution_explicit_views_v4/memory-${memory}_context-${context}"
      python -m evaluation.score_memorybench --group "$group" \
        --judge-code benchmarks/MemoryBench/judge --data-root benchmarks/MemoryBench/balanced \
        --predictions "$arm_dir/coevolution/predict.json" || exit 1
    done
  done
done
```

正式评分对同题、同答、相同评分设置复用有效评分（含 Vanilla）；上述命令在各自输出目录内复用评分。重新生成或重新判分可能产生数值差异。

## ServeLearnBench Banking

Banking L1 包含 W0–W3 共 336 笔服务和 178 道留出题。每 12 笔服务后，管理器根据当时实际处置、公开回执及末尾得分更新同一业务库。各窗结束时冻结库，留出题由官方业务环境判定是否成功。入口对应 12 月 11 日双路检索、开放交付的设置。[Banking 协议与逐窗成绩](docs/MManager_Motivation_Method_20261208.md#banking-results)

```bash
git clone https://github.com/Infini-AI-Lab/ServeLearnBench.git benchmarks/ServeLearnBench
git -C benchmarks/ServeLearnBench checkout 57aa919b5ae71d60c38a7ed559262447406f1e8b
python -m pip install -e benchmarks/ServeLearnBench
python -m evaluation.banking "${models[@]}" --work-dir runs/banking
```

## 12 月 10–11 日的历史对照

4B＋9B 的四个 MemoryBench 配置在相同 443 题上的均分分别为混合库旧版 0.5602、混合库新版开放交付 0.5638、单库开放交付 0.5571、单库反馈审核 0.5855，同一 9B 的 Vanilla 为 0.5861。Banking L1 上旧版、新版和 Vanilla 分别成功 93、86、91 题。旧版在这里保留历史成绩，当前评测入口实现 12 月 11 日协议。详细表格给出 LL 的覆盖情况、每种配置的写入和交付频率、逐数据集分数以及开发消融。[全部配置与成绩](docs/MManager_Motivation_Method_20261208.md#configuration-scores) · [聚合结果](evaluation/reported_20261211.json)

### 反馈策略的开发证据

- 相同 Qwen3.5-9B 回答四个新对象时，空交付答对 0/4，人工选取有依据的原文答对 4/4。更严格的人工策略干预用相同规则跨两组任务：退件两题在隐藏/显示读策略时为 0/2、2/2，海报两题均为 2/2。两次写策略干预中，4B 都声明采用规则，又都实际执行 KEEP。
- 在一次真实 4B 撤回输出中，旧版本的间接出处触发了误拒。修复后原输出能产生一条记忆策略。给同一后续回答相同的纠正，显示这条自主策略时，4B 退休了旧策略，又把新任务事实写成管理策略；隐藏时全部 KEEP。两侧都保留了过时的任务要求，最终两道新对象题均为 0/2。
- NFCats 和 WritingPrompts 各 3 条历史、各 2 道冻结测试题的小面板用于检验实际策略操作。间接来源修复后的 v3 均分为 Vanilla 0.750，固定/固定 0.700，固定/动态 0.600，动态/固定 0.650，动态/动态 0.650。每个 MManager 组有 12 次 Update，其中 6 次有与原回答关联的用户反馈，任务经验和两类策略都选择 KEEP。四组均向同一道电影题交付与问题无关的蜘蛛旧题。它们之间的分差来自另一道实际 Actor 输入完全相同的写作题。
- v4 在相同预算内给每份候选分别指定来源判断和当前用途。只有同时报告 `supported` 与 `useful` 才会交付，所有提议和省略理由保存在 `delivery_review`。同一四题面板的 Vanilla 为 0.750，四臂依次为 0.750、0.850、0.800、0.825；16/16 个 MManager 首答的 Actor 输入与 Vanilla 相同，6 次有反馈的更新全部 KEEP。这些分差不能证明学习收益。
- 在两个固定合成根上，v4 对 Prepare 独立采样四次，三种实际效果的四个采样得分为 0、1、0、1。其中一条把含正确代码的记忆判为受反证，运行时按其判断省略。Update 四个采样都是等效 KEEP，只有一次后续作答，四个优势均为零。25 项机制检查和原持续服务的 4 项回归通过，完成了冻结权重下的执行与信用检验。
