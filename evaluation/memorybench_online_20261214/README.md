# MemoryBench 在线服务与首轮诊断

[离线和在线的共同问题](../../docs/MManager_Offline_Online_Diagnosis_20261214.md) · [汇报图表](../../results/20261214/README.md#online) · [固定历史评测](../memorybench.py)

## 从公开数据复算

从仓库根目录运行，复算只需要 Python 和 NumPy，不访问模型或评分服务。

```bash
python evaluation/memorybench_base_20261214/summarize.py
python evaluation/memorybench_online_20261214/summarize.py
```

第二个命令按题关联离线和在线记录，显示 11 轮均分、同题差值、输入变化、使用频次、写入统计、倒序干预和两组回放。W/T/L 代表升、平、降。离线四组按数据集内重采样，在线按同题联合重采样 10,000 次，种子 42。样本顺序、分层和区间算法会影响区间末位。

| 文件 | 数据和解释 |
| --- | --- |
| [panel.csv](data/panel.csv) | 819 题 × 11 轮。主键为 dataset、test_idx、step。input_id 和 answer_id 是每个题号内从零开始的等价类编号，只能在同一道题内比较。offline_group 为空表示未进入离线九个子集 |
| [batches.csv](data/batches.csv) | 三领域各 11 行，训练交互、实际回答和更新计数。capacity 是 failed 的子集 |
| [versions.json](data/versions.json) | 两种协议使用相同代码检查版本和来源，按库给出结果。未出现的计数为零，step10 包含 step01 |
| [compiler.csv](data/compiler.csv) | 101 题 × 17 种条件，复用贪心回答后的统一评审分数。gold_sent 仅在 LoCoMo 上有值 |
| [snapshots.csv](data/snapshots.csv) | 101 题 × 5 种条件。b 表示库快照，q 表示保存的计划。without_tasks 关闭派生经验召回。cand_gold 和 read_gold 是至少覆盖一条完整标注发言的标志 |
| [order.csv](data/order.csv) | 24 例 × 两种顺序 × 两个模型，sample 配对。refs 中只保留库内版本号。多动作与截断单列 |
| [首轮补充统计](data/first_batch.json) · [多消息评判](data/prompt_audit.json) | 首轮失去原文的阶段、反查、重试话术和复现情况。多消息评判按系统消息和用户消息的全文是否在评分提示中出现统计 |
| [运行标识](data/runs.json) · [辅助基准](data/banking_l1.json) | 生成、评分和诊断作业，算法和评审版本，以及 ServeLearnBench Banking L1 汇总 |

panel 中 candidate、read、task 分别计是否召回、是否完整展示、是否在最终材料中引用任务版本。proposed 表示存在待审材料，delivered 表示存在实际交付。indirect 表示交付引用与活动版本共享确切反馈来源。note 指编译出的有来源摘要，与说明字段 applicability 分开。noop 表示运行时失败，不能当作主动空交付。

### 编译条件

- `observed0/1` 保持主实验相应轮次保存的完整 Actor 输入，仅用贪心 Actor 重答。`strip0/1` 只移除对应的 applicability。`bare` 仅保留原始题面。
- `original` 固定第一轮检索计划后重新调用 4B 编译，`manager9` 仅替换最后编译的模型。`strip4/9` 分别移除这次新编译中的说明。
- `sources_first` 仅把已经打包的原文移到案例和经验之前。`instruction` 增加通用证据选择提示。`case_rag` 在相同第一轮快照上跳过任务经验召回，再打包和编译。它与离线独立建库的案例 RAG 是两个实验。
- `select4/9` 允许从同一批候选的可见原文片段中选择编号或留空。`select4raw` 再把输入限定为已读静态语料。`pass0/1` 交付相应轮次全部已读静态语料，对应交叉实验的 b0q0 和 b1q1。

## 模型回放

这是一组整理后的研究入口。生产算法沿用 [e9db01d](https://github.com/Cocobalt/Coevolving/tree/e9db01d1f782c9f0dbeada0c10f89577145ea355/code/mmanager)，共享的 Prepare 和 Update 在原目录。已将集群调度、模型路径和鉴权从研究逻辑中分离。原始会话、答案、裁判提示和 SQLite 库留在实验环境。重新生成需要准备自己的数据和模型服务。服务批处理和随机采样会带来新答案，历史统计以这里的逐题表为准。

按[仓库的数据准备步骤](../../README.md#memorybench)准备 MemoryBench 代码、评审分支、balanced Arrow、语料和上游运行依赖。使用 Linux、Python 3.11+ 和支持 SQLite 序列化的环境。设定四个 OpenAI 兼容的服务地址，均含 `/v1`。其中 `SIMULATOR_URL` 是 Qwen3-32B 用户模拟器。主实验使用冻结 4B、9B、Qwen3-Embedding-0.6B。以下命令在计算节点的仓库根目录执行，输出保留在已忽略的 runs 目录。

```bash
module=evaluation.memorybench_online_20261214
work=runs/online
models=(--manager-url "$MANAGER_URL" --actor-url "$ACTOR_URL" --embedding-url "$EMBEDDING_URL"
        --manager-tokenizer models/Qwen3.5-4B --actor-tokenizer models/Qwen3.5-9B)
for domain in Legal 'Academic&Knowledge' Open-Domain; do
  python -m "$module.online" "${models[@]}" --work-dir "$work" \
    --simulator-url "$SIMULATOR_URL" --domain "$domain"
done

python -m "$module.replay" "${models[@]}" --work-dir "$work" --output runs/read-replay
python -m "$module.order" "${models[@]}" --work-dir "$work" --output runs/write-replay
```

[online.py](online.py) 的默认阶段先做第 0 轮，随后完成十批。生成端只在服务训练请求上调用模拟器。首答后最多追问两次。已完成的批次复用快照，变更配置或数据时使用新的工作目录。[replay.py](replay.py) 读取开放域第 0、1 轮快照，保留计划和预算，用回滚事务构建候选。加 `--take 1` 可检查一题。[order.py](order.py) 只对每域八个满足条件的首答反馈执行编辑提议，不提交。加 `--inputs-only` 可只重建模型输入。新轨迹的合格样本量可能不够八个。

[grade.py](grade.py) 在另一个进程中工作，使用 `EVALUATE_BASE_URL` 和按服务需要配置的 `EVALUATE_API_KEY`。已发布的在线分数使用 `last-user` 口径。若核查多消息差异，可另用 `upstream` 传完整消息。目录按口径隔离，不合并两类分数。

```bash
python -m "$module.grade" --work-dir "$work" --output runs/grades-main --prompt-mode last-user
python -m "$module.grade" --replay runs/read-replay --output runs/grades-replay --prompt-mode last-user
python -m "$module.grade" --work-dir "$work" --output runs/grades-main --prompt-mode upstream
```

## 复核范围

- [audit_versions.py](audit_versions.py) 可直接对新生成的三域快照执行 `--online runs/online/memorybench --out runs/versions.json`。如有已经按分区和数据集整理的离线九库，可加 `--offline-banks`。
- [export_tables.py](export_tables.py) 与 [audit_inputs.py](audit_inputs.py) 是本次归档的提取程序，依赖原始实验目录及已核验的历史评分、轨迹和标注覆盖中间表。新评分入口输出独立的 scores.json。公开表可直接复算文中统计，无法只凭公开表重建历史提示、逐字判断语义支持或再次调用原始服务。
- 本次整理后复算了发布表，在实际快照上重放一题的 22 种条件，并逐项核对 24 个写入样本的输入和输出约束。完整在线运行和评判结果来自已完成的原实验。
