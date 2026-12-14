# 水文 NL2SQL 工具调用数据集

这是为公开复现实验制作的**合成数据集**。站点、行政区、预报单位、观测和阈值均为虚构。问题、工具调用和回答由规则构造，查询结果来自配套数据库。它不包含交付项目的实测记录，也不是项目复盘中提到的线上教师模型轨迹。

| 文件 | 内容 |
| --- | --- |
| [train.jsonl](train.jsonl) | 2025 年 5–7 月，870 个问题，4,231 个训练样本 |
| [validation.jsonl](validation.jsonl) | 8 月，131 个问题，644 个验证样本 |
| [eval_cases.jsonl](eval_cases.jsonl) | 9 月，96 个独立问题及参考 SQL |
| [hydrology.sqlite3](hydrology.sqlite3) | 7 张表，6 个县、3 条河流、36 个测站 |

每行是一个 UTF-8 JSON 对象。训练和验证样本包含 `conversation` 和 `tools`，只监督最后一条助手消息。`metadata.source_id` 关联同一问题的各个步骤，`assistant_index` 从 0 开始。不要把这些步骤重新随机拆分。评测时只把 `question` 提交给模型；`expected_sql` 仅用于结果对比。

雨量按时段截止时间统计，左开右闭。日雨量截至 08 时，缺报不补零。水位单位为米，流量为立方米每秒。示例覆盖部分业务场景，不能据此推断真实业务准确率。

在仓库根目录运行。第一条命令把参考 T-SQL 转成 SQLite 可执行的查询，只检查配套数据，不会调用模型。后两条需要安装训练依赖并配置本地基座 `QWEN_MODEL_DIR`。

```sh
python -m experiments.evaluation.offline
python -m experiments.finetune.training.inspect --data experiments/finetune/data/train.jsonl --count 3
python -m experiments.finetune.training.train --train-file experiments/finetune/data/train.jsonl --eval-file experiments/finetune/data/validation.jsonl --output .local/finetune/lora_adapter
```
