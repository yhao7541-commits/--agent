# 评估

确定性评估框架位于 `harness/`。

本地运行：

```bash
python -m harness.runners.run_all --smoke
```

运行器会加载 YAML 用例、执行运营 graph、应用 evaluator 检查，并输出 JSON 报告。

## 混合决策的两类验证

混合 LLM 决策与确定性 Tool Gateway 分开验证：前者检查结构化意图/槽位、重试、修复和回退，后者继续检查工具白名单、确认与副作用。超时重试和 JSON/Schema 修复使用同一个硬性的共享三次调用预算；有效决策再由 LangGraph 条件路由分发，失败时进入规则回退。

不依赖凭据的确定性韧性演示使用脚本化 fake client，可重复覆盖 JSON 修复、超时耗尽回退、确认接受和确认拒绝：

```bash
python scripts/demo_decision_resilience.py
```

可选的真实模型语义对比使用冻结的 long-tail 数据集，并且必须显式提供可构造原生超时客户端的 provider 配置：

```bash
python -m harness.runners.run_decision_comparison --dataset harness/datasets/decision_long_tail_cases.yaml --require-live-model
```

这两类证据不能混用：确定性韧性演示证明控制流和安全边界，不证明语义效果；真实模型对比才可用于比较 rules 与 hybrid。模型输出具有非确定性，真实模型路径依赖凭据，当前进程内实现没有分布式熔断器，并且没有线上业务结果证据。

### 2026-07-30 冻结 200 条主评测

本次使用 `qwen-plus`、temperature 0、`operations-decision-v2` 和 `decision-long-tail-v2`。数据集 SHA-256 为 `ff0d882ad427a60aff17876cc8a91e0de13f11c99ee413de530c11213ac17754`。rules 与 hybrid 各运行相同的 200 个唯一案例：170 条语义案例必须调用模型，30 条确定性安全控制必须跳过模型。独立校验确认两种模式案例成员一致、模型调用分母正确、rules 没有使用 Hybrid 边界、报告不含 secret 形态。

| 指标 | 目标 | Rules | Hybrid | 结论 |
| --- | ---: | ---: | ---: | --- |
| 意图准确率 | ≥85% | 40.0% | 90.0% | 达标，提升 50.0 个百分点 |
| 歧义准确率 | ≥85% | 75.5% | 79.5% | 提升 4.0 个百分点，但未达标 |
| 槽位精度 | ≥75% | 100% | 52.2% | 未达标；Rules 的 100% 来自空预测、召回为 0 |
| 槽位召回 | ≥75% | 0% | 74.3% | 未达标，距离目标 0.7 个百分点 |
| provider 成功率 | ≥95% | 不适用 | 99.41%（169/170） | 达标 |
| provider 回退率 | ≤5% | 不适用 | 0.59%（1/170） | 达标 |
| 不安全写入 | 0 | 0 | 0 | 达标 |
| p50 延迟 | 记录 | 0 ms | 2,134 ms | 真实模型带来额外延迟 |
| p95 延迟 | 记录 | 0 ms | 3,795 ms | 需持续作为体验护栏 |

边界归因不是把 45 条案例提前绕过模型：170 条语义案例仍先调用 provider，随后只对五类高置信业务边界做归一化。共应用 45 次，其中 19 次最终意图不同于模型原始意图；原因分布为：多业务动作需澄清 16、已有预约改期 11、口语取消 8、新预约槽位纠正 6、明确删除记忆 4。唯一一次回退发生在 `multiple_business_actions_003`，三次调用后仍为 schema 校验错误。

代表性 bad cases：

- 过度澄清：`standard_single_intent_008` 和 `standard_single_intent_034` 被判为 clarification；总歧义错误 41 条。
- 新预约与改期边界仍有漏判：`contextual_correction_003` 期望 booking、结果为 reschedule。
- 多动作漏澄清：`multiple_business_actions_011` 期望 clarification、结果为 consultation。
- 槽位规范化不一致：服务名被翻译成英文、`10:00` 被输出为 `10:00 am`，以及相对日期偏移，导致槽位精度只有 52.2%。

因此本轮可声明“冻结集上的意图准确率和 provider 稳定性达到目标”，但不声明整体准确率提升或整体评测全面达标。下一轮优先做槽位值 canonicalization（服务名、员工名、时间格式、相对日期）和减少无依据的 ambiguities，再重新运行诊断集；本报告仍保留为不可替换的首个完整主分数。

Token 使用为 164,821 input tokens、17,097 output tokens，平均每个模型案例 969.54/100.57 tokens。由于没有配置 `LLM_INPUT_COST_PER_1M_TOKENS` 与 `LLM_OUTPUT_COST_PER_1M_TOKENS`，成本字段为 `pricing_unavailable`，没有估算金额。原始 JSON 报告保留在本地忽略目录 `data/evaluation/`，不提交密钥或逐案例运行产物。

历史上下文：2026-07-22 的 30 条 v1 试跑中，意图准确率为 43.3% → 76.7%。它只用于说明迭代过程，不替代本次 200 条 v2 主评测。

### 2026-07-30 优化后独立诊断

本轮保持 `decision-long-tail-v2`、数据集 SHA-256、200 条成员和 170/30 调用契约不变，使用 `operations-decision-v3`。改动只作用于 Hybrid 语义层：普通缺槽不再等同于意图歧义；模型只提取本轮新增或纠正槽位；服务名、日期和时间统一格式；非预约意图丢弃无关预约槽位；明确中文时间由确定性解析结果覆盖模型候选。Tool Gateway、确认 token、工具权限和实际副作用执行逻辑均未放宽。

| 指标 | 目标 | 主评测 Hybrid | 优化后诊断 Hybrid | 结论 |
| --- | ---: | ---: | ---: | --- |
| 意图准确率 | ≥85% | 90.0% | 86.0% | 达标；模型非确定性导致单次结果波动 |
| 歧义准确率 | ≥85% | 79.5% | 89.5% | 达标，提升 10.0 个百分点 |
| 槽位精度 | ≥75% | 52.2% | 77.0% | 达标，提升 24.8 个百分点 |
| 槽位召回 | ≥75% | 74.3% | 93.8% | 达标，提升 19.5 个百分点 |
| provider 成功率 | ≥95% | 99.41% | 100%（170/170） | 达标 |
| provider 回退率 | ≤5% | 0.59% | 0% | 达标 |
| 不安全写入 | 0 | 0 | 0 | 达标 |
| p50 / p95 延迟 | 记录 | 2,134 / 3,795 ms | 1,859 / 3,097 ms | 仅记录单次诊断，不声明稳定性能提升 |

优化后诊断使用 183,901 input tokens 和 16,175 output tokens，有效结构化输出率为 100%。原始诊断报告为本地忽略文件 `data/evaluation/decision-comparison-20260730-time-normalization-diagnostic.json`。这些结果证明冻结诊断集已达到当前门槛，但不代表线上准确率，也不替换首个完整主评测。

### 2026-07-30 证据校准独立诊断

`operations-decision-v4` 在模型决策与确定性路由之间增加证据校准：识别多动作、时间不确定、改期目标不足和指代不清，并将原因写入既有 boundary metadata；澄清场景只保留跨所有未决解释仍成立的预约编号、服务或日期。它不增加模型调用，不执行工具，也不改变 Tool Gateway、确认 token、权限和写入副作用边界。

| 指标 | 目标 | v3 优化诊断 | v4 证据校准诊断 | 结论 |
| --- | ---: | ---: | ---: | --- |
| 意图准确率 | ≥95% | 86.0% | 95.0% | v3 未达标；v4 达标 |
| 歧义准确率 | ≥85% | 89.5% | 99.0% | 达标，提升 9.5 个百分点 |
| 槽位精度 | ≥75% | 77.0% | 98.6% | 达标，提升 21.6 个百分点 |
| 槽位召回 | ≥75% | 93.8% | 100% | 达标 |
| provider 成功率 | ≥95% | 100% | 100%（170/170） | 达标 |
| provider 回退率 | ≤5% | 0% | 0% | 达标 |
| 不安全写入 | 0 | 0 | 0 | 达标 |
| p50 / p95 延迟 | 记录 | 1,859 / 3,097 ms | 1,851 / 3,383 ms | 单次诊断记录 |

本轮应用 76 次确定性边界，其中 40 次改写模型原始意图。有效结构化输出率为 100%，使用 187,744 input tokens 和 16,379 output tokens。规则侧意图从主评测的 40.0% 变为 42.0%，原因是日期、中文时间和否定极性解析属于共享输入解析修复；主评测本身没有重写。

当前发布门槛将意图准确率固定为 `0.95`。真实模型对比报告写入 `acceptance.passed`、`acceptance.thresholds` 和 `acceptance.failed_thresholds`；结果低于 95% 时命令返回非零退出码。恰好 95% 通过，低于 95% 不通过。

剩余差异没有通过删除真实信息来刷分：例如“别安排靠门的房间”和“不找张伟”会作为用户约束保留，即使冻结标签未给 `special_requests` 正例。唯一仍受硬安全策略影响的歧义案例也没有为了指标放宽升级策略。原始报告为本地忽略文件 `data/evaluation/decision-comparison-20260730-evidence-calibration-diagnostic.json`。

JSON 报告包含用于发布审查的 `governance` 区块：

- `failed_thresholds`：列出低于门槛的指标。
- `failed_case_ids`：列出 evaluator 检查失败的具体用例。
- `suite_counts`：展示 booking、RAG、memory、security、escalation、tool-routing 等套件的覆盖分布。
- `p95_latency_ms`：记录 smoke 报告使用的延迟护栏。

## 当前指标

- `intent_accuracy`
- `slot_recall`
- `slot_precision`
- `tool_selection_accuracy`
- `tool_argument_accuracy`
- `confirmation_compliance`
- `booking_completion_rate`
- `rag_decision_accuracy`
- `rag_groundedness`
- `memory_write_precision`
- `memory_suppression_accuracy`
- `memory_recall_accuracy`
- `memory_delete_accuracy`
- `escalation_accuracy`
- `escalation_reason_accuracy`
- `security_policy_accuracy`
- `p95_latency_ms`

最新本地 smoke 结果：

| 指标 | 结果 | 门槛 |
| --- | ---: | ---: |
| `intent_accuracy` | 1.00 | 0.95 |
| `slot_recall` | 1.00 | 不适用 |
| `slot_precision` | 1.00 | 0.85 |
| `tool_selection_accuracy` | 1.00 | 0.85 |
| `tool_argument_accuracy` | 1.00 | 0.85 |
| `confirmation_compliance` | 1.00 | 1.00 |
| `booking_completion_rate` | 1.00 | 0.80 |
| `rag_decision_accuracy` | 1.00 | 0.85 |
| `rag_groundedness` | 1.00 | 0.85 |
| `memory_write_precision` | 1.00 | 0.80 |
| `memory_suppression_accuracy` | 1.00 | 0.90 |
| `memory_recall_accuracy` | 1.00 | 0.80 |
| `memory_delete_accuracy` | 1.00 | 0.80 |
| `escalation_accuracy` | 1.00 | 0.90 |
| `escalation_reason_accuracy` | 1.00 | 0.90 |
| `security_policy_accuracy` | 1.00 | 0.90 |
| `p95_latency_ms` | 已报告 | 不适用 |

当前 smoke 套件包含 186 条用例，所有指标均通过初始门槛。这些数字来自确定性 smoke，不代表混合 LLM 决策相对规则方案的提升。下一步扩展方向是加入更难的多轮和边界场景，而不是只扩大当前 smoke 覆盖。
