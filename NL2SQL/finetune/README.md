# NL2SQL 微调流水线

这套流水线对应 `微调方案.md` 的阶段 1–4。Teacher 使用现有 qwen3-max ReAct Agent；训练和 student 推理使用 Qwen 原生 tool-calling 格式。

先运行环境预检：

```powershell
python -m NL2SQL.finetune.preflight --mode all
```

预检只报告配置是否存在，不输出数据库密码或 API key。

## 1. 准备种子问题

复制 `seeds.example.jsonl` 为自己的种子集。每行至少包含：

```json
{"id":"case_001","question":"用户问题","expected_sql":"人工确认的正确 SQL","tags":["join"]}
```

`expected_sql` 强烈建议提供。只判断“可执行且非空”无法证明 SQL 语义正确。

## 2. 采集 teacher trace

```powershell
python -m NL2SQL.finetune.collect_teacher_traces `
  --seeds NL2SQL/finetune/seeds.jsonl `
  --accepted NL2SQL/finetune/outputs/teacher_accepted.jsonl `
  --rejected NL2SQL/finetune/outputs/teacher_rejected.jsonl
```

过滤条件：

- Agent 必须调用 `execute_sql`；
- SQL 必须是单条只读 `SELECT/WITH`；
- SQL 必须执行成功；
- 默认结果不能为空、不能全部为 NULL；
- 默认必须调用 `retrieve_rules_docs`；
- 提供 `expected_sql` 时，两个结果集必须等价。

拒绝样本会保留原因和 trace，便于补数据或调整问题。

## 3. 校验、拆分和检查 mask

```powershell
python -m NL2SQL.finetune.validate_dataset `
  --input NL2SQL/finetune/outputs/teacher_accepted.jsonl

python -m NL2SQL.finetune.split_conversations `
  --input NL2SQL/finetune/outputs/teacher_accepted.jsonl `
  --output NL2SQL/finetune/outputs/all_decisions.jsonl `
  --final-weight 3

python -m NL2SQL.finetune.split_train_eval `
  --input NL2SQL/finetune/outputs/all_decisions.jsonl `
  --train-output NL2SQL/finetune/outputs/train_split.jsonl `
  --validation-output NL2SQL/finetune/outputs/eval_split.jsonl

python -m NL2SQL.finetune.inspect_dataset `
  --data NL2SQL/finetune/outputs/train_split.jsonl `
  --model NL2SQL/models/qwen3-0_6b `
  --count 5
```

拆分后每条样本截止到一个 assistant 决策，训练只对最后一个 assistant 段计算 loss。训练/验证集按原始问题 ID 分组，避免同一 trace 的不同决策泄漏到两侧。正式训练前必须肉眼检查若干条 mask。

## 4. LoRA 训练与合并

安装依赖后运行：

```powershell
python -m NL2SQL.finetune.train_lora `
  --train-file NL2SQL/finetune/outputs/train_split.jsonl `
  --eval-file NL2SQL/finetune/outputs/eval_split.jsonl `
  --model NL2SQL/models/qwen3-0_6b `
  --output NL2SQL/finetune/outputs/lora_adapter

python -m NL2SQL.finetune.merge_lora `
  --base NL2SQL/models/qwen3-0_6b `
  --adapter NL2SQL/finetune/outputs/lora_adapter `
  --output NL2SQL/finetune/outputs/merged_model
```

默认参数为 bf16 LoRA、r=32、alpha=64、全 projection、lr=2e-4、3 epochs、gradient checkpointing。显卡不支持 bf16 时使用 `--no-bf16 --fp16`。

`run_pipeline.ps1` 可以依次运行采集、校验、拆分、mask 检查和训练，但建议第一次逐步执行并审核中间产物。

## 5. SGLang 部署

SGLang 通常部署在 Linux/WSL CUDA 环境：

```powershell
./NL2SQL/finetune/serve_sglang.ps1 `
  -ModelPath NL2SQL/finetune/outputs/merged_model
```

启动脚本显式启用 `--tool-call-parser qwen3`。若部署的是较旧 SGLang
版本且没有该 parser，应升级 SGLang；不要静默退回纯文本解析，否则
OpenAI 客户端收不到结构化 `tool_calls`。

随后启动原生 tool-calling 服务：

```powershell
uvicorn NL2SQL.finetune.student_service:app --host 0.0.0.0 --port 8002
```

student 服务没有继续使用旧的 LangChain Structured ReAct parser，因为它与训练使用的 Qwen 原生 `tool_calls` 格式不同。

## 6. 对比评测

Teacher：

```powershell
python -m NL2SQL.evaluation.baseline `
  --dataset NL2SQL/evaluation/eval_cases.jsonl `
  --output NL2SQL/evaluation/results/teacher.json
```

Student：

```powershell
python -m NL2SQL.evaluation.student_baseline `
  --dataset NL2SQL/evaluation/eval_cases.jsonl `
  --output NL2SQL/evaluation/results/student.json `
  --base-url http://127.0.0.1:30000/v1 `
  --model nl2sql-qwen3-0.6b
```

比较 execution accuracy、平均耗时、平均工具调用次数，并按失败原因补充训练数据。

## 尚需真实环境执行的工作

仓库内已经提供完整命令和实现，但以下产物必须由真实业务数据/API/GPU 生成，不能在离线代码检查中伪造：

- 人工审核的正式评测集和种子问题；
- qwen3-max teacher traces；
- LoRA adapter 和合并模型；
- SGLang 实测吞吐、显存和 execution accuracy 报告。
