param(
    [Parameter(Mandatory = $true)]
    [string]$ModelPath,
    [string]$ServedModelName = "nl2sql-qwen3-0.6b",
    [int]$Port = 30000,
    [int]$ContextLength = 16384
)

python -m sglang.launch_server `
    --model-path $ModelPath `
    --served-model-name $ServedModelName `
    --host 0.0.0.0 `
    --port $Port `
    --context-length $ContextLength `
    --tool-call-parser qwen3 `
    --trust-remote-code
