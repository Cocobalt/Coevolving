# Coevolving

MManager 用一个冻结的 Qwen3.5-4B 管理记忆，一个冻结的 Qwen3.5-9B 作答。4B 在过去的回答与反馈出现后运行 Refine，写入或修订有来源的记忆。在新请求到达时，4B 运行 Prepare，选择给 9B 的补充材料，也可以空交付。参数训练仍是研究设计。[1208 方法稿与完整结果](docs/MManager_Motivation_Method_20261208.md)

## 阅读代码

| 要回答的问题 | 入口 |
| --- | --- |
| 一次请求、回答、反馈、重答和冻结首答如何衔接？ | [运行时与 9B 输入](code/mmanager/continual_harness/runtime.py) |
| 4B 用什么提示、检索工具和动作修改记忆？ | [Prepare / Refine 策略](code/mmanager/continual_harness/policy_1208.py) |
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

## ServeLearnBench Banking

Banking L1 包含 W0–W3 共 336 笔服务和 178 道留出题。每 12 笔服务后，管理器根据当时实际处置、公开回执及末尾得分更新同一业务库。各窗结束时冻结库，留出题由官方业务环境判定是否成功。入口对应 12 月 11 日双路检索、开放交付的设置。[Banking 协议与逐窗成绩](docs/MManager_Motivation_Method_20261208.md#banking-results)

```bash
git clone https://github.com/Infini-AI-Lab/ServeLearnBench.git benchmarks/ServeLearnBench
git -C benchmarks/ServeLearnBench checkout 57aa919b5ae71d60c38a7ed559262447406f1e8b
python -m pip install -e benchmarks/ServeLearnBench
python -m evaluation.banking "${models[@]}" --work-dir runs/banking
```

## 已测范围

4B＋9B 的四个 MemoryBench 配置在相同 443 题上的均分分别为混合库旧版 0.5602、混合库新版开放交付 0.5638、单库开放交付 0.5571、单库反馈审核 0.5855，同一 9B 的 Vanilla 为 0.5861。Banking L1 上旧版、新版和 Vanilla 分别成功 93、86、91 题。旧版在这里保留历史成绩，当前评测入口实现 12 月 11 日协议。详细表格给出 LL 的覆盖情况、每种配置的写入和交付频率、逐数据集分数以及开发消融。[全部配置与成绩](docs/MManager_Motivation_Method_20261208.md#configuration-scores) · [聚合结果](evaluation/reported_20261211.json)
