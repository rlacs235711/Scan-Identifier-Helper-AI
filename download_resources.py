"""Download foundation-model resources for prototype v4.

MedGemma repos are gated. Before downloading them, accept the model terms on
Hugging Face and authenticate with either `huggingface-cli login` or HF_TOKEN.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download
from huggingface_hub.utils import GatedRepoError, HfHubHTTPError, RepositoryNotFoundError


ROOT = Path(__file__).resolve().parent
SOURCES_PATH = ROOT / "resources" / "model_sources.json"
DEFAULT_CACHE_DIR = ROOT / "model_cache"


def load_sources() -> dict:
    with SOURCES_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


def check_access(repo_id: str, token: str | None) -> tuple[bool, str]:
    try:
        HfApi(token=token).model_info(repo_id)
        return True, "ok"
    except GatedRepoError:
        return False, "gated: accept the model terms on Hugging Face and authenticate."
    except RepositoryNotFoundError:
        return False, "repo not found or inaccessible with current credentials."
    except HfHubHTTPError as exc:
        return False, f"huggingface error: {exc}"
    except Exception as exc:
        return False, f"access check failed: {exc}"


def download_model(name: str, cache_dir: Path, token: str | None, dry_run: bool = False) -> dict:
    sources = load_sources()
    if name not in sources:
        raise ValueError(f"Unknown model key {name!r}. Available: {', '.join(sorted(sources))}")

    info = sources[name]
    repo_id = info["repo_id"]
    ok, message = check_access(repo_id, token)
    if not ok:
        return {"name": name, "repo_id": repo_id, "status": "skipped", "message": message}
    if dry_run:
        return {"name": name, "repo_id": repo_id, "status": "available", "message": "dry run"}

    local_dir = cache_dir / name
    try:
        local_path = snapshot_download(
            repo_id=repo_id,
            local_dir=local_dir,
            local_dir_use_symlinks=False,
            token=token,
        )
    except GatedRepoError:
        return {
            "name": name,
            "repo_id": repo_id,
            "status": "skipped",
            "message": "gated files: accept the model terms on Hugging Face and authenticate.",
        }
    except HfHubHTTPError as exc:
        return {"name": name, "repo_id": repo_id, "status": "failed", "message": str(exc)}
    return {"name": name, "repo_id": repo_id, "status": "downloaded", "local_path": local_path}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        choices=["all", "biomedclip", "medgemma_4b_it", "medgemma_4b_pt"],
        default="all",
    )
    parser.add_argument("--cache_dir", default=str(DEFAULT_CACHE_DIR))
    parser.add_argument("--token", default=os.environ.get("HF_TOKEN"))
    parser.add_argument("--dry_run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    names = list(load_sources()) if args.model == "all" else [args.model]
    results = [download_model(name, cache_dir, args.token, args.dry_run) for name in names]
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
