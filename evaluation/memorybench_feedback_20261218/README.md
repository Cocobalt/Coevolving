# MemoryBench 固定反馈回放

本目录提供 [12 月 18 日分析实验](../../results/20261218/README.md) 的候选恢复、提议比较、引文检查和聚合计数。原始请求、答案、反馈、数据库和服务连接配置不随仓库发布。可用公开计数核对表格，逐条复查语义需要原始日志。

## 复核计数

- [summary.csv](summary.csv) 给出有文字反馈、有早期案例、三组共同有效以及各主题的统计。各子集有交叠。每行的 `n` 代表该范围内的事件数，`valid` 包含主动放弃。四类操作分列计数，`cites` 只计引用旧反馈的任务方法。一次提议可涉及多个操作。总计行的 `edited_events` 与 `no_change` 之和等于 `valid`。分主题未单列这两项，留空。
- [route.csv](route.csv) 按共享初判拆分。每组包括初判为局部修改的 24 条与初判放弃的 48 条。这里的 `policies` 合并两类管理策略。
- 固定反馈源为 `20261216T041601907127Z-e78d44b83d1d`，首次回放为 `flash_pair_01` 和 `flash_basis_01`。空库正对照为 `flash_control_01` 及 `flash_basis_01` 中对应构造样例。隐藏初判检查为 `flash_evidence_01`。两次失败复查 `flash_recheck_01`、`flash_recheck_02` 均未替换原值。

## 复用回放逻辑

在仓库根目录按项目依赖配置环境，并将 `code/mmanager` 加入 `PYTHONPATH`。调用方提供有权使用的本地数据和模型函数。下例中的 `generate(messages, limit)` 应按给定输出上限生成一个 JSON 对象，返回项目的 `continual_harness.Reply`，其中包含模型返回的文本、输入与输出 token 数和停止原因。

```python
from evaluation.memorybench_feedback_20261218.cases import rows
from evaluation.memorybench_feedback_20261218.replay import proposals, shared_operation

def inspect(directory, generate):
    for row in rows(directory):
        if row["feedback"].strip():
            yield list(proposals(generate, row)), shared_operation(generate, row)
```

[cases.py](cases.py) 读取已关闭的 `Legal.sqlite`、`Academic&Knowledge.sqlite`、`Open-Domain.sqlite`。输入须为记录了 `support_map`、`induction_read`、`read_versions` 和 `allowed_targets` 的同格式任务库快照。按事件顺序核对回答归属、历史案例和版本。历史请求和回答分别最多保留 576 和 672 个字符。当前请求的用户文本、回答及反馈完整保留。代码不重建历史向量排序。

[replay.py](replay.py) 复用一次初判，分别执行提前分类、联合判断、要求依据的联合判断。每组初判与复核合计最多输出 2,048 token。后两组可以修正初判。旧联合接口在 [initial_joint.py](initial_joint.py)，依据检查与当前实现共用 [feedback_update.py](../../code/mmanager/continual_harness/feedback_update.py)。独立的 `shared_operation` 在有旧案例时额外调用一次，最多输出 1,024 token，只检查当前与先前反馈能否支持共同操作。引文可定位不保证结论正确。

发布版以回调替代批次运行环境，按单个事件组织逻辑。首次实验中要求依据的一组另批复用已存初判与候选。固定日志回放仅生成和核验提议，不写入新库。失败复查仅在报告中提供汇总。

## 显式指令正对照

[controls.csv](controls.csv) 收录原先自行构造的 8 条指令及预期视图。使用上文相同的回调即可运行，无需 MemoryBench 快照。

```python
from evaluation.memorybench_feedback_20261218.controls import controls

for result in controls(generate):
    print(result)
```

[controls.py](controls.py) 固定一组虚构的交接说明问答，按指令共享初判，再分别向两种联合接口提问。模型看不到预期标签。每个分支在独立空库执行提交，重新打开后核对活动版本、反馈来源及回答归属。仅写入目标视图时 `correct` 为真。两组各 8 次，全部成功时共调用模型 24 次。样例使用字符计容量，不运行向量检索。
