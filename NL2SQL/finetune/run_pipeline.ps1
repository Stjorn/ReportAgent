param(
    [Parameter(Mandatory = $true)]
    [string]$Seeds,
    [string]$WorkDir = "NL2SQL/finetune/outputs",
    [string]$ModelPath = "NL2SQL/models/qwen3-0_6b"
)

$ErrorActionPreference = "Stop"
$accepted = Join-Path $WorkDir "teacher_accepted.jsonl"
$rejected = Join-Path $WorkDir "teacher_rejected.jsonl"
$expanded = Join-Path $WorkDir "expanded.jsonl"
$train = Join-Path $WorkDir "train.jsonl"
$validation = Join-Path $WorkDir "validation.jsonl"
$adapter = Join-Path $WorkDir "lora_adapter"

python -m NL2SQL.finetune.collect_teacher_traces `
    --seeds $Seeds --accepted $accepted --rejected $rejected
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

python -m NL2SQL.finetune.validate_dataset --input $accepted
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

python -m NL2SQL.finetune.split_conversations `
    --input $accepted --output $expanded --final-weight 3
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

python -m NL2SQL.finetune.split_train_eval `
    --input $expanded --train-output $train --validation-output $validation `
    --validation-ratio 0.1 --seed 42
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

python -m NL2SQL.finetune.inspect_dataset `
    --data $train --model $ModelPath --count 3
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

python -m NL2SQL.finetune.train_lora `
    --train-file $train --eval-file $validation --model $ModelPath --output $adapter
