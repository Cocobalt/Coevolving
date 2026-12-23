# MemoryBench 在线运行与版本选择

同名的 `Coevolving` 组在不同代码版本中使用不同策略。复核成绩时先选定代码版本。以下命令都从对应版本的仓库根目录运行。

| 目标 | 代码与选项 | 证据 |
|---|---|---|
| 重建 12 月 16 日的在线对照 | [`728a18c`](https://github.com/Cocobalt/Coevolving/tree/728a18cebdb650d319494b1971e01ae57d501ee8) 下的 `--arms Coevolving` 使用 `scoped_induction_coevolving`，两类管理策略冻结 | [冷启动完整报告](../../results/20261216/README.md) |
| 历史开发版 | 先选视图的 `feedback_semantic_v2` 和早期联合决策 `feedback_joint_v1` 需要对应历史代码 | [读取与写入开发验证](../../results/20261216/README.md)及[历史对照](../../results/20261218/README.md) |
| 默认协议 | `--arms Coevolving` 选择 `scoped_induction_feedback`，默认 `--feedback-version v7`。兼容参数 `--joint-feedback` 不切换协议 | 局部修订可即时提交，每 6 条可索引反馈触发分组归纳 |
| 12 月 23 日协议 | `--feedback-version v9.2` 选择 `demand`，`v9.7` 选择 `task_evidence`。两者自动采用 `project` | [三轮在线与开发回放](../../results/20261223/README.md)。这里提供同协议入口。实际三轮运行使用单独的服务调度器，每域取前 600 个位置。下方默认清单涵盖五轮，无法直接复现那次作业 |

## 准备服务清单

参照[仓库说明](../../README.md)安装依赖并准备 MemoryBench 的代码、balanced 数据、两个 tokenizer 和模型服务。在线脚本还需要上游用户模拟器的依赖及与 Qwen3-32B 对应的服务。运行环境为 Linux，以下示例使用 Bash。

```bash
out=runs/cold
bench=benchmarks/MemoryBench
python -m evaluation.memorybench_induction_20261215.manifest \
  --benchmark-root "$bench" --warm 0 --dev 0 --seven-arms --output "$out/plans"
```

[清单构造器](manifest.py)只从[训练服务序号](../memorybench_transfer_20261215/data/services.csv)和[冻结题单](../memorybench_online_20261214/data/panel.csv)读取主题、位置、数据集和题号。3,000 个事件来自 2,024 道不同训练题，与 819 道冻结题没有相同的数据集与题号组合。清单记录可见材料的分组依据，便于按材料重采样。每次服务后立即处理反馈，每主题每完成 200 次服务冻结读出一次。

`--seven-arms` 对应原实验在启动前把五组清单扩展到七组的操作。省略此选项保留早期五组冷启动。省略整组冷启动参数则默认每主题 64 条暖启动历史、24 条检索调参材料，不能与冷启动共用输出目录。

## 运行一条服务流

各协议使用独立工作目录与 Manager 缓存。Qwen3.5-4B Manager 的 vLLM 0.17.1 部署可追加 `--structured-outputs-config '{"backend":"xgrammar","disable_any_whitespace":true}'`，限制 JSON 字段之间的空白。下方显式选择 v9.7 开发版。其他对照组请去掉 `--feedback-version`。

按仓库示例设置 `models` 参数数组以及单独的 `SIMULATOR_URL`。模型服务和模板发生变化时使用新的版本标识和输出目录。示例只运行一个主题的一组。

```bash
domain=Legal
arm=Coevolving
python -m evaluation.memorybench_induction_20261215.run "${models[@]}" \
  --benchmark-root "$bench" --plan "$out/plans/$domain/plan.json" \
  --template-revision native-qwen35-1211 --model-revision 1211 \
  --simulator-url "$SIMULATOR_URL" --simulator Qwen3-32B \
  --cache-dir "$out/cache/$domain" --work-dir "$out/streams/$domain/$arm" \
  --arms "$arm" --feedback-version v9.7
```

主题为 `Legal`、`Academic&Knowledge`、`Open-Domain`。七组分别是 `Vanilla`、`A`、`C`、`RAG`、`AutoSkill`、`Coevolving`、`MemRSI`。每个主题与组使用各自的工作目录。AutoSkill 依赖上游 SDK，免训练 MemRSI 依赖作者代码，将 `MEMRSI_ROOT` 指向其本地检出目录。示例中的每个服务事件会调用本组自己的 Actor 和反馈机制。冻结测试复用相同输入与配置的回答，不向服务库写入测试反馈。

在当前开发版中可分别指定 `--memory-policy fixed` 和 `--context-policy fixed`，未指定时均为 `dynamic`。管理策略限 Manager 读取。运行时只验证版本、来源、权限、预算及操作结构。策略是否被正确归纳、实际改变行为、最终改善回答，需要分别验证。

[七组评分说明](../memorybench_cold_20261215/README.md) · [逐题评分入口](../memorybench_online_20261214/grade.py) · [冻结答案缓存](../memorybench_scoped_20261215/cache.py)。评分依赖自备的上游裁判和相应服务。历史成绩采用完整评分输入。重新生成答案或更换裁判会产生差异。
