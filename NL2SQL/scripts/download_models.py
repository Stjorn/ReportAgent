from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

from huggingface_hub import snapshot_download

from NL2SQL.config.settings import PACKAGE_ROOT


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_model(repo_id: str, destination: Path, revision: str | None) -> dict[str, Any]:
    destination.mkdir(parents=True, exist_ok=True)
    resolved = snapshot_download(
        repo_id=repo_id,
        revision=revision,
        local_dir=str(destination),
        local_dir_use_symlinks=False,
    )
    files = {
        str(path.relative_to(destination)).replace("\\", "/"): _sha256(path)
        for path in sorted(destination.rglob("*"))
        if path.is_file() and path.name != ".model_info.json"
    }
    metadata = {
        "repo_id": repo_id,
        "requested_revision": revision,
        "resolved_path": resolved,
        "files": files,
    }
    (destination / ".model_info.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="下载并校验 ReportAgent 本地模型")
    parser.add_argument("--bge-repo", default="BAAI/bge-small-zh")
    parser.add_argument("--qwen-repo", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--skip-bge", action="store_true")
    parser.add_argument("--skip-qwen", action="store_true")
    args = parser.parse_args()
    reports = []
    if not args.skip_bge:
        reports.append(
            download_model(
                args.bge_repo,
                PACKAGE_ROOT / "models" / "bge-small-zh",
                os.getenv("BGE_MODEL_REVISION") or None,
            )
        )
    if not args.skip_qwen:
        reports.append(
            download_model(
                args.qwen_repo,
                PACKAGE_ROOT / "models" / "qwen3-0_6b",
                os.getenv("QWEN_MODEL_REVISION") or None,
            )
        )
    print(json.dumps(reports, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
