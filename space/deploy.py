"""Publish the model and the demo Space to Hugging Face. Log in first with `hf auth login`.

    python space/deploy.py            # model + Space
    python space/deploy.py --space-only
"""
import argparse
import sys
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models" / "banglat5-ancholik"
SRC_FILES = ["app.py", "translate.py", "winfix.py", "ui.html"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--space-only", action="store_true", help="skip the 1 GB model upload")
    args = ap.parse_args()

    api = HfApi()
    user = api.whoami()["name"]
    model_repo, space_repo = f"{user}/banglat5-ancholik", f"{user}/ancholik"

    def fill(name: str) -> bytes:
        text = (ROOT / "space" / name).read_text(encoding="utf-8")
        return text.replace("__MODEL_REPO__", model_repo).replace("__SPACE_REPO__", space_repo).encode("utf-8")

    if not args.space_only:
        print(f"Uploading the model to {model_repo} ...", flush=True)
        api.create_repo(model_repo, repo_type="model", exist_ok=True)
        api.upload_file(path_or_fileobj=fill("MODEL_CARD.md"), path_in_repo="README.md", repo_id=model_repo,
                        commit_message="Add model card")
        api.upload_folder(repo_id=model_repo, folder_path=str(MODEL_DIR), commit_message="Add model")

    print(f"Uploading the Space to {space_repo} ...", flush=True)
    api.create_repo(space_repo, repo_type="space", space_sdk="docker", exist_ok=True)
    api.upload_file(path_or_fileobj=fill("README.md"), path_in_repo="README.md", repo_id=space_repo,
                    repo_type="space", commit_message="Update Space card")
    for name in SRC_FILES:
        api.upload_file(path_or_fileobj=str(ROOT / "src" / name), path_in_repo=f"src/{name}", repo_id=space_repo,
                        repo_type="space", commit_message=f"Update {name}")
    # The Dockerfile goes last: it is what triggers a build that needs the files above.
    api.upload_file(path_or_fileobj=fill("Dockerfile"), path_in_repo="Dockerfile", repo_id=space_repo,
                    repo_type="space", commit_message="Update Dockerfile")

    print(f"Model: https://huggingface.co/{model_repo}")
    print(f"Space: https://huggingface.co/spaces/{space_repo}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
