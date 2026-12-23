# MemoryBench 的反馈归因与跨材料迁移回放

这里检验一个问题。固定实际回答及其原始反馈后，先定位可能的选材失误，再跨材料归纳，能否改善新题的原文取舍？这是离线开发回放。归纳出的策略只参与本次选材，没有写回长期库。

- [归因](attribution.py) 中的 `diagnose` 直接预测环节，`preview=True` 只截取每段前 128 tokens。`locate` 先找原文与实际回答的具体差异，再按实际交付记录区分漏选和执行问题。程序核对原文子串、反馈动作与段号。通过核对仍可能误判语义。`unknown` 表示无法定位。
- [迁移](transfer.py) 对服务位置 201–1000 的首次出现题目，只从前 200 位取同域、同权限、已可见、不同题且不同材料的历史。按请求字符三元组相似度取六道不同题，每份材料至多三条。
- `none` 直接选材。`raw` 从原轨迹归纳，`trace` 额外提供归因假设。两者保留相同的原始反馈。策略须引用至少两份材料，没有策略就复用 `none` 的选择。Actor 只收到当前请求和最多三段当前原文。
- [实验解读](../../results/20261223/README.md) 与 [脱敏统计](data/) 供核对，[汇总入口](summarize.py) 独立于模型调用。公开统计不含重放所需的对话与模型轨迹。

## 接口

在仓库根目录将 `.`、`code` 和 `code/mmanager` 加入 `PYTHONPATH`。调用者提供 `chat(messages, limit, response_schema=...)`，返回具有 `text/finish/input_tokens/output_tokens` 的 Reply。两个计数器分别使用 Manager 和 Actor 的 TokenCounter。单次序列化用户页上限 8192 tokens，输出上限 512 tokens。请单独检查 `cost.status`，预算不足或调用截断不能计为正常决策。

`history` 以 key 索引，须从原始服务日志按事件关联构建。每条含以下几部分。

- `key, prompt, answer, feedback, actions, answer_ref, feedback_ref` 记录实际问答与对应反馈，actions 是动作列表。
- `references` 按原始候选编号映射到含 text 的片段，`kept` 是实际交付的候选编号，`extra` 是其他已交付内容。
- `ctx, choice, delivered, ids` 分别为当时的 Actor 消息、选材理由、带 ref 的交付清单、候选编号到原文 ref 的映射。
- `domain, boundary, pos, item, material, need_available_from, linked, withdrawn, usable` 用于时序和归属过滤。

`target` 只需 `key, prompt, domain, boundary, pos, item, material, input_refs, first_item`。`page` 为当前已记录的选材输入，要求 `request` 末条与 prompt 一致，`references` 非空，`turns` 为空。

```python
from evaluation.memorybench_credit_20261223.attribution import locate
from evaluation.memorybench_credit_20261223.transfer import prepare, learn, compare_arms

task, group = prepare(target, page, history, manager_counter, actor_counter, batch=0)
claims = {k: locate(history[k], chat, manager_counter) for k in group["sources"]}
assert all(c["cost"]["status"] == "stop" for c in claims.values())
raw = learn(group, history, chat, manager_counter, arm="raw")
trace = learn(group, history, chat, manager_counter, arm="trace", claims=claims)
decisions = compare_arms(task, raw, trace, chat, manager_counter)
actor_messages = decisions["trace"]["messages"]
```

批量回放时按历史 key 复用归因，按排序后的六个来源 key 分配唯一 batch 并复用同组归纳。比较先行的变体在相应的 `learn` 调用设置 `compare=True`，让模型在决定前先对照案例。此处保留提示、结构化输出、校验与选材逻辑。原作业的 SQLite 导出、模型启动、并行调度、Actor 生成与评分由外部承担。

## 复算范围

在仓库根目录运行 `python evaluation/memorybench_credit_20261223/summarize.py`。标准库可算均值与计数，安装 NumPy 后同时输出 5,000 次按整份材料配对重采样的区间。在线以题目整条轨迹为单位先取后三轮均值。回放保留按位置的权重。编号仅用于表内匹配，三张开发回放表共用匿名编号，与在线表相互独立。

| 文件 | 每行含义 | 主要字段 |
|---|---|---|
| [online](data/online.csv) | 每个在线检查点的一道有效题 | `step=0` 为服务前，`score` 为 v9.2，`v4` 为 v4_fixed，`t0_input_changed` 按 Actor 实际输入比较 |
| [audit](data/audit.csv) | 旧服务流的一次语料问答 | `gold/shown/kept` 为标注、候选完整命中、交付完整命中的发言条数。仅 `labeled=1` 可核对。三组 `flag/hit` 分别表示判为漏选和指中遗漏 |
| [restore](data/restore.csv) | 一次有效漏选指认的同题干预 | `original/other/restore` 为原输入、补其他段、补指定段得分。`added/control` 为两段长度。两行方案有部分事件重合 |
| [transfer](data/transfer.csv) | 一个首次服务的新问题 | 四列得分及各自命中条数、段数、片段 tokens、是否有策略。每个 `batch` 为一组历史。`history_hit/cited_hit` 表示六例中含有、策略实际引用了事后核实的旧漏选。`changed` 比较 linked 与 raw 的 Actor 输入 |

`short` 仅看预览，`full` 看完整候选，`linked` 同时标出交付状态并由运行时定位环节。表中标注只用于事后核验。原始服务对话、模型自由文本、评分请求与模型权重未公开，不能用这些表重新生成回答或独立判定每条解释的语义。
