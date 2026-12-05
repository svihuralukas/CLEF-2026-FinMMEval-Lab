"""Phase 2 notebook on Modal instead of Colab (same code, same GPU type: A100 40 GB).

The notebook stage2/notebooks/phase2_method.ipynb at --commit is downloaded from GitHub and its code cells run in
order in one Python namespace. The only change is storage: Google Drive is not mounted, the Modal volume
"clef-stage2" is linked to /content/drive/MyDrive instead, so every path of the notebook stays as it is.
Volume layout (as on Drive):
  CLEF_2026_stage2/inputs/public_task1_train_clean.jsonl, CLEF_2026_stage2/inputs/dev_gold.jsonl
  output_model_qwen_LoRA/final_adapter/                (E0, stage-1 Qwen adapter)
  CLEF_2026_stage2/phase2/                             (teacher cache, adapters, eval, summary; written by the run)
Run detached, so the run continues when this computer sleeps:
  modal run --detach stage2/modal/phase2_modal.py --commit <commit of stage2-method>
"""
import modal

app = modal.App("clef-phase2")
vol = modal.Volume.from_name("clef-stage2", create_if_missing=True)

# Python 3.12 and torch as pinned in the notebook (TORCH_PINS); the notebook installs the remaining pins itself.
image = (modal.Image.debian_slim(python_version="3.12")
         .apt_install("git")
         .pip_install("torch==2.14.1", "torchvision==0.29.1", "torchaudio==2.11.0",
                      index_url="https://download.pytorch.org/whl/cu130")
         .pip_install("jinja2", "sentencepiece", "protobuf"))

REPO_RAW = "https://raw.githubusercontent.com/svihuralukas/CLEF-2026-FinMMEval-Lab"


@app.function(image=image, gpu="A100-40GB", volumes={"/vol": vol}, timeout=24 * 3600, cpu=4, memory=32768)
def run_notebook(commit: str):
    import json
    import os
    import urllib.request

    nb = json.loads(urllib.request.urlopen(f"{REPO_RAW}/{commit}/stage2/notebooks/phase2_method.ipynb").read())
    os.makedirs("/content/drive", exist_ok=True)
    if not os.path.exists("/content/drive/MyDrive"):
        os.symlink("/vol", "/content/drive/MyDrive")
    ns = {"__name__": "__main__"}
    cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    for i, cell in enumerate(cells, 1):
        src = "".join(l for l in cell["source"] if "google.colab" not in l and "drive.mount(" not in l)
        print(f"\n===== bunka {i}/{len(cells)} =====", flush=True)
        try:
            exec(compile(src, f"<bunka {i}>", "exec"), ns)
        finally:
            vol.commit()


@app.function(image=image, volumes={"/vol": vol})
def check_env():
    """CPU check before the GPU run: torch pins and the inputs on the volume."""
    import os
    import subprocess
    print([l for l in subprocess.check_output("pip freeze", shell=True, text=True).splitlines() if l.startswith("torch")])
    for root, _, files in os.walk("/vol"):
        for f in files:
            print(os.path.join(root, f), os.path.getsize(os.path.join(root, f)))


@app.local_entrypoint()
def main(commit: str):
    run_notebook.remote(commit)
