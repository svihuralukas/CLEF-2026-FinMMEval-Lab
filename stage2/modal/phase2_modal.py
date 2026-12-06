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

# Python 3.13 (as on Colab), torch as pinned in the notebook (TORCH_PINS), and the pinned libraries with their dependencies at the
# versions of the Colab runtime of the phase-2 run (phase2/env/pip_freeze.txt), installed without dependency
# resolution, so the Colab versions are kept exactly. The notebook's own pip install
# then finds everything in place, as on Colab.
COLAB = """
transformers==5.24.0 peft==0.22.0 accelerate==1.16.0 datasets==4.8.5 bitsandbytes==0.50.2 mistral_common==1.13.1
tokenizers==0.23.3 safetensors==0.8.0 huggingface_hub==1.33.0 pandas==2.2.3 numpy==2.4.6
filelock==4.3.1 fsspec==2025.12.0 hf-xet==1.8.0 httpx==0.28.1 httpcore==1.0.9 h11==0.16.0 anyio==4.16.0 sniffio==1.3.1
certifi==2026.11.20 idna==3.20 packaging==26.4 PyYAML==6.0.4 regex==2025.11.3 tqdm==4.67.3 typing_extensions==4.16.0
typer==0.29.2 click==8.5.1 rich==13.9.4 markdown-it-py==4.3.0 mdurl==0.1.2 Pygments==2.21.0 shellingham==1.5.4
annotated-doc==0.0.7 psutil==5.9.5 pyarrow==23.0.1 dill==0.4.1 multiprocess==0.70.19 xxhash==4.1.0
requests==2.32.4 charset-normalizer==3.4.9 urllib3==2.5.0 aiohttp==3.14.5 aiohappyeyeballs==2.7.1 aiosignal==1.4.0
attrs==26.1.0 frozenlist==1.8.0 multidict==7.2.1 propcache==0.5.4 yarl==1.25.1 python-dateutil==2.9.0.post0
pytz==2025.2 tzdata==2026.6 six==1.17.0 pydantic==2.14.4 pydantic_core==2.50.5 pydantic-extra-types==2.11.1
annotated-types==0.8.0 typing-inspection==0.4.5 pycountry==26.2.16 jsonschema==4.26.0
jsonschema-specifications==2025.9.1 referencing==0.37.0 rpds-py==2026.9.1 pillow==13.0.0 sentencepiece==0.2.3
tiktoken==0.14.0 Jinja2==3.1.6 MarkupSafe==3.0.4 protobuf==6.33.6
scipy==1.16.3 pdfplumber==0.11.11 pdfminer.six==20260107 pypdfium2==5.15.2 cryptography==50.0.2 cffi==2.1.1 pycparser==3.12
""".split()
image = (modal.Image.debian_slim(python_version="3.13")
         .apt_install("git")
         .pip_install("torch==2.14.1", "torchvision==0.29.1", "torchaudio==2.11.0",
                      index_url="https://download.pytorch.org/whl/cu130")
         .pip_install(*COLAB, extra_options="--no-deps"))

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
    print(subprocess.run("pip check", shell=True, text=True, capture_output=True).stdout)
    pins = " ".join(f'"{p}"' for p in COLAB[:11])
    r = subprocess.run(f"pip install --dry-run {pins}", shell=True, text=True, capture_output=True)
    print("notebook pip install:", r.returncode, (r.stdout + r.stderr)[-1500:])
    print(subprocess.run("python -c 'import transformers, peft, datasets, accelerate, pandas, mistral_common; print(\"import ok\")'",
                         shell=True, text=True, capture_output=True))
    for root, _, files in os.walk("/vol"):
        for f in files:
            print(os.path.join(root, f), os.path.getsize(os.path.join(root, f)))


@app.local_entrypoint()
def main(commit: str):
    run_notebook.remote(commit)
