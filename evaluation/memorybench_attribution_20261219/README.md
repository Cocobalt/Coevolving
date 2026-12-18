# MemoryBench 回答反馈归因诊断

[12 月 19 日报告](../../results/20261219/README.md)研究一次回答的反馈能否定位到写入、选材或回答执行。两个模型独立判断。只在构造对照中有已知答案，历史服务记录只能评估轨迹约束、判断一致性和对反馈的敏感度。

## 离线复核

从仓库根目录运行，使用 Python 3 标准库，无需模型、网络或原始对话。

```bash
python3 evaluation/memorybench_attribution_20261219/verify.py
```

脚本将 [panel.csv](data/panel.csv)、[decisions.csv](data/decisions.csv) 和 [构造对照](controls.py) 按样本与接口配对，重算报告中的三张表、两模型一致数、盲审票数、同请求复用和置换后保留数，对照[第一轮汇总](data/summary.json)与[第二轮汇总](data/perturbed_summary.json)。[覆盖数](data/coverage.json)来自三份冻结快照，匿名面板只含抽中的 509 条，不能反推未抽中记录。

- `panel.csv` 用随机重编的 `pNNN` 标识一次服务。`path` 依次区分直接交付、只参与选材、只有候选、无候选。`shown` 为展示数。`direct`、`used` 和 `same_request` 是交付、参与选材、旧反馈来自相同请求的版本编号，编号只在本条记录内有效。两列审阅标签留空表示未抽中。
- `decisions.csv` 中每行对应一次评估条件。两个模型按 4B、9B 排列。第一轮 `feedback` 隐去轨迹，`selection` 加入选材记录，`full` 再加旧反馈。第二轮 `base`、`quotes` 表示直接归因、先引用，`_swap` 表示同主题置换，`donor` 为提供本次反馈的匿名编号。`quoted` 仅用于第二轮构造题，构造题用 `u` 开头的独立编号。
- `cause` 是核验前的类别，`failed` 表示未完整生成。`slot` 为所指候选，空值表示未给编号，候选外非空字符串统一记为 `other`。`compatible` 为当时的运行时校验结果。配对分母要求两侧完成，只有通过校验的具体指认计入分子。第一轮隐藏轨迹的列单独展示校验前指认。相同输入在同轮、同接口去重，所以调用数与评估行数不同。
- [export.py](export.py) 仅导出匿名编号、类别、结构关系和校验位。公开数据不含历史对话、模型的自由文本、引文或审阅理由，无法据此重判引文真实性或归因是否正确。

## 可选的重新推理

[diagnose.py](diagnose.py) 与 [perturb.py](perturb.py) 保留两轮的提示词、结构化输出、校验及随机种子。默认只运行 12 组虚构中英文对照。下列命令需要自备兼容聊天补全接口的推理服务，支持 JSON Schema、seed 和关闭思考。`CHAT_URL` 是完整的聊天补全 URL，`MODEL` 是服务端的模型名。每次使用新的输出目录。

```bash
cd evaluation/memorybench_attribution_20261219
python3 diagnose.py "$OUT/first" --model "$MODEL" --endpoint "$CHAT_URL"
python3 perturb.py "$OUT/second" --model "$MODEL" --endpoint "$CHAT_URL"
```

如有自行生成的同格式 Coevolving 冻结库，可用 `python3 real.py "$SNAPSHOTS" "$PRIVATE"` 恢复记录。输入目录中按主题放置 `Legal.sqlite`、`Academic&Knowledge.sqlite`、`Open-Domain.sqlite`。两轮命令各追加 `--records "$PRIVATE/real.jsonl"` 才会加入历史回放，使用有权处理这些数据的推理服务，并将输出保存在仓库外。原始输入、每次生成的引文及审阅记录均应留在私有目录。

第一轮按主题全取有交付或参与选材的记录，再分别抽 36 条仅有候选和 12 条无候选。第二轮在主题内一一置换反馈，要求请求、反馈都不同。盲审从第一轮两模型同环节同版本指认中按写入、选材、执行分别随机取 1、15、4 条，使用随机种子 201812，隐藏原判断。重跑推理即使解码温度为零也可能产生不同输出。
