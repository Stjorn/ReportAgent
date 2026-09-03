# NL2SQL execution accuracy 评测

阶段 0 的评测器会运行 teacher Agent，提取最后一次 `execute_sql` 的 SQL，并将其结果集与人工标注 `expected_sql` 的结果集进行比较。

## 数据格式

评测集使用 UTF-8 JSONL，每行一条：

```json
{
  "id": "唯一 ID",
  "question": "自然语言问题",
  "expected_sql": "人工确认正确的只读 SQL",
  "tags": ["join", "aggregation"],
  "ordered": false,
  "numeric_tolerance": 1e-6
}
```

- `expected_sql` 必须是人工确认过的 `SELECT` 或 `WITH` 查询。
- 默认忽略结果行顺序，但保留重复行语义。
- 如果问题明确要求排序，将 `ordered` 设为 `true`。
- 数字默认允许 `1e-6` 的误差。
- 示例文件只展示格式，其中日期和业务语义需要按真实数据库校正后才能作为正式评测集。

## 运行

先配置 `.env` 中的数据库、模型、Chroma 和 Neo4j 参数，然后从仓库根目录执行：

```powershell
python -m NL2SQL.evaluation.baseline `
  --dataset NL2SQL/evaluation/eval_cases.jsonl `
  --output NL2SQL/evaluation/results/teacher_baseline.json
```

正式运行默认要求至少 50 条用例。可显式加 `--minimum-cases 1 --limit 1` 做完整链路冒烟，但该结果不能作为准确率报告。

报告包含 execution accuracy、平均/中位耗时、平均工具调用次数、失败原因、生成 SQL 和工具调用摘要。报告目录默认不应提交版本库。
