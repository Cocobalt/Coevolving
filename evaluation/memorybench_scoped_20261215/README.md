# MemoryBench 限定反馈范围的对照实验

[开发结果](../../results/20261215/README.md) · [逐题配对分数](data/paired.csv) · [汇总与调用成本](data/aggregate.json) · [Update](../../code/mmanager/continual_harness/scoped_update.py) · [Prepare](../../code/mmanager/continual_harness/scoped_prepare.py)

共享冻结的 Qwen3.5-4B Manager、Qwen3.5-9B Actor、Qwen3-Embedding-0.6B 和阶段预算。两类管理策略均冻结。每个流在看见服务请求前确定暖启动前缀和测试面板。三组保留参考语料与新交互案例。

| 组 | 读写路径 | 初始经验 | 吸收新反馈时的规则操作 |
|---|---|---|---|
| A | `scoped_cases` | 不可见 | 只留案例 |
| B | `scoped_frozen` | 读取 | 冻结正文、范围与来源，选材可忽略过时内容 |
| C | `scoped_tf` | 与 B 相同 | 逐条提炼、查找兼容版本、局部修订或保持 |

初始经验为空时省去 B。固定日志沿用原始回答与反馈，在线服务每个请求只答一次，由 Qwen3-32B 对各组自己的回答生成反馈。在线 C − B 包含后续反馈和案例差异。主指标是各题在更新后检查点的 C − B 平均值，再跨题平均。区间以整条题目轨迹为单位配对重采样。

## 在计算节点运行

从仓库根目录运行。`BENCH` 下应有 `code` 和 `balanced`，`MODELS` 指向本地分词器目录。模型地址均为 OpenAI 兼容的 `/v1` 地址。请为不同配置指定独立的输出目录，模型或模板发生变化时同步更改版本参数。

```bash
export PYTHONPATH="$PWD:$BENCH/code"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHON_DOTENV_DISABLED=1
common=(
  --benchmark-root "$BENCH" --warm 4 --steps 2 --batch 2 --seed 42 --workers 6
  --manager-url "$MANAGER_URL" --actor-url "$ACTOR_URL" --embedding-url "$EMBEDDING_URL"
  --manager-tokenizer "$MODELS/Qwen3.5-4B" --actor-tokenizer "$MODELS/Qwen3.5-9B"
  --model-revision 1211 --template-revision native-qwen35-1211
)
python -m evaluation.memorybench_scoped_20261215.run "${common[@]}" \
  --mode online --simulator-url "$SIMULATOR_URL" --datasets JRE-L --panel 6 \
  --work-dir "$WORK/online"
python -m evaluation.memorybench_scoped_20261215.run "${common[@]}" \
  --mode fixed --datasets Locomo-0 Locomo-2 --panel 10 --work-dir "$WORK/fixed"
```

仅复核读出时沿用相同参数，增加 `--replay-from "$WORK/online"` 并使用新的 `--work-dir`。这会读取原先的暖启动和服务快照。缓存只用于冻结读出，按完整消息、模型、模板、解码、长度以及 Manager 的结构化约束匹配。服务首答和反馈独立生成。

## 评分与汇总

在单独进程使用固定版本的 MemoryBench 评分代码。`JUDGE_CODE` 指向包含 `memorybench.py` 的评分目录，`EVALUATE_BASE_URL` 指向裁判服务的 `/v1`。下面给出与开发实验本地裁判相同的主要生成参数。原实验使用独立的集群驱动。新入口已检查参数和截断重试，未用它重新跑全部答卷。

```bash
export PYTHONPATH="$PWD"
for part in online fixed; do
  trial="$WORK/$part"
  python -m evaluation.memorybench_online_20261214.grade \
    --work-dir "$trial" --judge-code "$JUDGE_CODE" --data-root "$BENCH/balanced" \
    --model Qwen3.5-27B --judge-revision 1211 --local-27b --prompt-mode upstream \
    --output "$trial/judge" --workers 48
  python -m evaluation.memorybench_scoped_20261215.summary \
    "$trial" "$trial/judge/upstream/scores.json" "$trial/summary.json"
done
```

本地裁判关闭思考，默认温度 0、top_p 0.1、种子 42，输出至少预留 8192 token，截断时增至 16384。原生评分器可指定采样参数。评分缓存还匹配题目、完整评分输入、答案、rubric 和裁判设置。使用其他裁判时去掉 `--local-27b`，单独指定模型、版本和输出目录。

补评历史在线答卷可用 `--dataset JuDGE LimitGen-Syn --step 0 1 10`，省略 `--step` 时读取全部检查点。历史离线答卷用 `--offline` 代替 `--work-dir`。筛选输出单独命名，仅完整面板用于上述配对汇总。

## 使用边界

在有可信身份的服务中，`MManager(..., base_harness="scoped_tf", scope_keys={"project": "p", "user": "u"})` 可绑定真实项目和用户，也可提供 `object` 标识。缺少的字段应省略。评测库名不能证明用户身份。规则绑定与显式禁止目前使用中英文词面匹配及模型判断，无法保证覆盖所有改写。适用范围过窄会损失迁移机会。测试题参与过方法选择，结论限于开发诊断。
