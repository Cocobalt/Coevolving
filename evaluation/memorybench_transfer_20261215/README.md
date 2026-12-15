# 迁移审计的复算范围

[分析与下一步](../../docs/MManager_Transfer_Audit_and_Next_Steps_20261215.md) · [完整结果表](../../results/20261215/README.md#transfer-audit) · [新版服务流](../memorybench_scoped_20261215/)

在仓库根目录使用 Python 3.11 或更高版本，只读取公开表。无需启动模型、裁判或用户模拟器。

```bash
python evaluation/memorybench_transfer_20261215/summarize.py
```

## 如何核查

1. [services.csv](data/services.csv) 每行是 12 月 14 日一次服务，含原领域、领域内请求序号、原批次、两批合并后的组号、数据集和训练行号。保留同一行反复出现的情况。按领域与序号定位一次交互。用数据集与训练行号区分首次出现和重复题。每个领域 1,000 次服务，每个新分组 200 次。
2. [versions.csv](data/versions.csv) 每行对应一次落库。用领域、记忆 ID 和版本唯一定位。每库内条件和正文逐字相同的记录共享 `text_class`。不同库的值不可比较。`sources` 只统计引用条数。`inactive_from` 为首次不再活动的批次，末轮后仍活动填 11。若创建和失效发生在同一批，期间可以影响后续写入，批末的测试读取不到它。
3. [summarize.py](summarize.py) 按 ID 检查相邻版本，并逐批还原活动集合。统计一项写入是否仍可找到相同文本时，允许在库内其他 ID 上命中。这无法辨别语义等价改写。新旧题相同与否按训练数据行号和数据集判断。
4. [feedback_deliveries.csv](data/feedback_deliveries.csv) 收录测试中直接交付反馈原文的 11 个槽位。通过[历史面板](../memorybench_online_20261214/data/panel.csv)的题号与批次核对。同期版本仍引用同一反馈时 `indirect=1`。该反馈最初生成的版本自身仍在关联集合中时 `exact_version=1`。两者都不能证明这条规则是答案变化的原因。
5. [recurring.csv](data/recurring.csv) 在三个事后选定的主题中，对每道训练题只看首次服务的首答反馈。筛选表达式见 [features.py](features.py)。`previous` 和 `previous_group` 分别检查更早批次和更早合并组中有无另一个不同训练题提出相同要求。来源标记空白的主题未做该项检查。
6. [nearest.csv](data/nearest.csv) 收录 15 个数据集各 4 对题。对每个训练 ID 取第一次带文字反馈的交互，按原顺序构建抽样池，随机种子 61215。使用小写英文词、数字和中文双字组，库内以对数词频和逆文档频率加权，按余弦相似度选一条同数据集测试题。匹配只使用请求。每行标记配对之后是否曾看到版本或反馈。
7. [limitgen.csv](data/limitgen.csv) 以论文评价子类进行事后核对，按请求里的评审维度、原标签、训练反馈关键词和不同标题前缀筛选。每行对应一道测试题，在十个更新后检查点上取“至少一次”。`eligible`、`wrote`、`keep_cue`、`survives`、`read` 分别代表有同类线索、有写入、写入文字发生变化且含子类关键词、该版本活动、该版本被读到。`orig_read` 单独标记原始反馈。标签不进入服务流程。
8. [qwen27_full_prompt.csv](data/qwen27_full_prompt.csv) 收录 JuDGE 和 LimitGen-Syn 各 50 道题的完整消息补评，含离线四组及在线第 0 至 10 轮。相同题目与回答去重后为 1,061 对。其余 719 题保留原 DeepSeek 结果，两列分开统计。
9. [counts.json](data/counts.json) 提供其他聚合计数、对应作业 ID 和两个案例的引用关系。`m69` 的旧专名匹配标记来自原交互，`latest_example` 来自 12 月 15 日 JRE-L 组 C，不与旧版合并。

## 数据边界

[export.py](export.py) 记录从本地审计中间表到发布表的转换。执行导出需要原实验环境的审计文件和完整消息评分文件。仓库不含原始用户请求、回答全文、完整模型轨迹或 SQLite 库。公开表可以复算版本存活率、分组、读写标记和分数，无法从中重新判定反馈的语义支持、还原私有文本或重走模型决策。

[旧版离线标记](../memorybench_base_20261214/read_flags.csv) 和 [旧版在线面板](../memorybench_online_20261214/data/panel.csv) 已在前次提交中发布。表中 0、2、4、6、8、10 是原十轮中选出的检查点。新算法的五轮全量实验尚未启动。
