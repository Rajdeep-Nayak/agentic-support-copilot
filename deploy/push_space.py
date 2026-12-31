"""Push the app to a Hugging Face Space (Docker SDK). Run by .github/workflows/deploy.yml.

    HF_TOKEN=... HF_SPACE=user/support-copilot python deploy/push_space.py

Uploads only what the image needs (Dockerfile, pyproject.toml, app/, mcp_server/, data/) plus the
Space card in deploy/space/README.md. The Space builds the image and restarts on each push."""

import os
import shutil
import tempfile
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parent.parent
FILES = ["Dockerfile", "pyproject.toml", "requirements.lock"]
DIRS = ["app", "mcp_server", "data"]


def main() -> None:
    space, token = os.environ["HF_SPACE"], os.environ["HF_TOKEN"]
    api = HfApi(token=token)
    api.create_repo(space, repo_type="space", space_sdk="docker", exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp)
        for f in FILES:
            shutil.copy2(ROOT / f, stage / f)
        for d in DIRS:
            shutil.copytree(ROOT / d, stage / d, ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copy2(ROOT / "deploy" / "space" / "README.md", stage / "README.md")
        sha = os.environ.get("GITHUB_SHA", "local")[:7]
        api.upload_folder(
            repo_id=space,
            repo_type="space",
            folder_path=stage,
            commit_message=f"Deploy {sha} from GitHub",
            delete_patterns=[f"{d}/**" for d in DIRS],  # drop files removed from the repo
        )
    print(f"pushed {sha} to https://huggingface.co/spaces/{space}")


if __name__ == "__main__":
    main()
