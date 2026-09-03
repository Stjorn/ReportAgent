# Local model artifacts

Model weights are deployment artifacts and are intentionally excluded from Git.

From the repository root, install the project and download the required snapshots:

```powershell
python -m pip install -e ".[training]"
python -m NL2SQL.scripts.download_models
```

Defaults:

- `BAAI/bge-small-zh` → `NL2SQL/models/bge-small-zh`
- `Qwen/Qwen3-0.6B` → `NL2SQL/models/qwen3-0_6b`

For a reproducible deployment, pass immutable Hugging Face commit revisions through
`BGE_MODEL_REVISION` and `QWEN_MODEL_REVISION`. The downloader records repository IDs,
resolved revisions and file SHA-256 values in each local model directory.

Changing the embedding model requires rebuilding both Chroma collections before startup.
