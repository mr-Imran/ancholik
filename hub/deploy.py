"""Publish the model and the browser demo to Hugging Face. Log in first with `hf auth login`.

    python hub/deploy.py              # model, browser (ONNX) files and the demo Space
    python hub/deploy.py --space-only # only the demo page

The demo is a static Space: the page in web/ runs the ONNX model in the visitor's browser.
"""
import argparse
import sys
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models" / "banglat5-ancholik"
ONNX_DIR = ROOT / "models" / "banglat5-ancholik-onnx"   # made by hub/export_onnx.py
WEB_FILES = ["index.html", "worker.js", "normalizer.js"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--space-only", action="store_true", help="skip the model uploads")
    args = ap.parse_args()

    api = HfApi()
    user = api.whoami()["name"]
    model_repo, space_repo = f"{user}/banglat5-ancholik", f"{user}/ancholik"

    def fill(name: str) -> bytes:
        text = (ROOT / "hub" / name).read_text(encoding="utf-8")
        return text.replace("__MODEL_REPO__", model_repo).replace("__SPACE_REPO__", space_repo).encode("utf-8")

    if not args.space_only:
        print(f"Uploading the model to {model_repo} ...", flush=True)
        api.create_repo(model_repo, repo_type="model", exist_ok=True)
        api.upload_file(path_or_fileobj=fill("MODEL_CARD.md"), path_in_repo="README.md", repo_id=model_repo,
                        commit_message="Update model card")
        api.upload_folder(repo_id=model_repo, folder_path=str(MODEL_DIR), commit_message="Add model")
        api.upload_folder(repo_id=model_repo, folder_path=str(ONNX_DIR), commit_message="Add ONNX files for the browser")

    # The page loads the model at this exact commit; see REVISION in web/index.html.
    revision = api.model_info(model_repo).sha
    print(f"Uploading the demo to {space_repo} (model commit {revision[:7]}) ...", flush=True)
    api.create_repo(space_repo, repo_type="space", space_sdk="static", exist_ok=True)
    api.upload_file(path_or_fileobj=fill("SPACE_CARD.md"), path_in_repo="README.md", repo_id=space_repo,
                    repo_type="space", commit_message="Update Space card")
    for name in WEB_FILES:
        text = (ROOT / "web" / name).read_text(encoding="utf-8").replace("mrimranbd/banglat5-ancholik", model_repo).replace("mrimranbd/ancholik", space_repo).replace('const REVISION = "main"', f'const REVISION = "{revision}"')
        api.upload_file(path_or_fileobj=text.encode("utf-8"), path_in_repo=name, repo_id=space_repo,
                        repo_type="space", commit_message=f"Update {name}")

    api.upload_file(path_or_fileobj=str(ROOT / "media" / "og-image.png"), path_in_repo="og-image.png", repo_id=space_repo,
                    repo_type="space", commit_message="Update link-preview image")

    print(f"Model: https://huggingface.co/{model_repo}")
    print(f"Demo:  https://huggingface.co/spaces/{space_repo}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
