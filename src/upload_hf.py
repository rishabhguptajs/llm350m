"""Push the exported models to the Hugging Face Hub from Modal, so the large files never pass through a laptop.

  modal secret create hf-write HF_TOKEN=<write token>
  modal run src/upload_hf.py --user <hub username>              # private repos
  modal run src/upload_hf.py --user <hub username> --public
"""
from pathlib import Path

import modal

from release import MODELS, OUT, RUNS_DIR, VOL, export_image, vol

app = modal.App("llm350m-upload")


@app.function(image=export_image, timeout=40 * 60, volumes={VOL: vol},
              secrets=[modal.Secret.from_name("hf-write", required_keys=["HF_TOKEN"])],
              cpu=(2.0, 2.0), memory=(8192, 8192), max_containers=1, retries=0, scaledown_window=2)
def upload(user: str, public: bool = False):
    """Create the two model repos and push weights, original checkpoints and cards in one commit each."""
    import os
    from huggingface_hub import CommitOperationAdd, HfApi
    api = HfApi(token=os.environ["HF_TOKEN"])
    if api.whoami()["name"] != user:
        raise RuntimeError(f"Token belongs to {api.whoami()['name']}, not {user}")
    urls = {}
    for name, run in MODELS.items():
        repo = f"{user}/llm350m-{name}"
        api.create_repo(repo, private=not public, exist_ok=True)
        folder, card = Path(f"{OUT}/llm350m-{name}"), Path(f"/root/hf/{name}")
        files = {p.name: p for p in folder.iterdir() if p.name != "llm350m_source.json"}
        files |= {p.relative_to(card).as_posix(): p for p in card.rglob("*") if p.is_file()}
        files[f"llm350m-{name}.pt"] = Path(f"{RUNS_DIR}/{run}/final_model.pt")
        if name == "base":
            files["pre_decay.pt"] = Path(f"{RUNS_DIR}/{run}/pre_decay.pt")
        ops = [CommitOperationAdd(path_in_repo=k, path_or_fileobj=str(v)) for k, v in sorted(files.items())]
        api.create_commit(repo, operations=ops, commit_message="llm350m release")
        urls[name] = f"https://huggingface.co/{repo}"
        print(repo, sorted(files))
    return urls
