"""Train and evaluate the JEPA on a Modal GPU.

    modal run modal_app.py --name quick --epochs 2 --limit 2000   # check it works
    modal run --detach modal_app.py --name full                   # full CIFAR-10
    modal run --detach modal_app.py --name nette --data imagenette --epochs 100 \\
        --extra="--img-size 96 --patch 12"

Your own images: upload them once, then name the folder.
    modal volume put jepa ~/my_images /images/my_images
    modal run --detach modal_app.py --name mine --images my_images

Anything else train.py accepts goes in --extra:
    modal run modal_app.py --name big --extra="--dim 384 --heads 6 --batch 512"

Checkpoints stay on the "jepa" volume under runs/<name>. Plots are copied to
modal_runs/<name> here, if this command is still connected when the run ends.
"""
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

# This client needs a newer image builder than older workspaces default to.
# Set here, before importing modal, so it only affects this project.
os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")

import modal  # noqa: E402

CODE = Path("/root")
VOL = Path("/vol")
LOCAL_IMAGES = Path("/tmp/images")
CPUS = 8

app = modal.App("jepa")
volume = modal.Volume.from_name("jepa", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("torch==2.16.0", "torchvision==0.29.2", "matplotlib", "pillow")
    .add_local_python_source("jepa", "data", "evaluate", "train")
)


@app.function(image=image, gpu="L4", cpu=CPUS, memory=8192,
              timeout=6 * 60 * 60, volumes={str(VOL): volume})
def run(name, epochs, limit, data, images, resume, extra):
    env = {**os.environ, "JEPA_DATASETS": str(VOL / "datasets")}
    source = data
    if data == "imagenette":
        # Many small files: unpack to the local disk on each run (about 100 MB).
        env["JEPA_DATASETS"] = "/tmp/datasets"
    if images:
        # Many small files read slowly from a volume, so use the local disk.
        source = str(LOCAL_IMAGES / images)
        shutil.copytree(VOL / "images" / images, source, dirs_exist_ok=True)

    train = [sys.executable, "-u", str(CODE / "train.py"), "--name", name,
             "--data", source, "--epochs", str(epochs), "--limit", str(limit),
             "--workers", str(CPUS)]
    if resume:
        train.append("--resume")
    # train.py and evaluate.py use runs/ in the current folder: the volume.
    subprocess.run(train + shlex.split(extra), cwd=VOL, env=env, check=True)
    volume.commit()  # keep the checkpoint even if evaluation fails
    out = VOL / "runs" / name
    subprocess.run([sys.executable, "-u", str(CODE / "evaluate.py"),
                    str(out / "checkpoint.pt"), "--workers", str(CPUS)],
                   cwd=VOL, env=env, check=True)
    volume.commit()
    return {f: (out / f).read_bytes()
            for f in ("curves.png", "neighbours.png", "history.csv")}


@app.local_entrypoint()
def main(name: str = "default", epochs: int = 50, limit: int = 0,
         data: str = "cifar10", images: str = "", resume: bool = False, extra: str = ""):
    files = run.remote(name, epochs, limit, data, images, resume, extra)
    out = Path("modal_runs") / name
    out.mkdir(parents=True, exist_ok=True)
    for filename, content in files.items():
        (out / filename).write_bytes(content)
    print(f"Plots saved in {out}/")
    print(f"Checkpoint: modal volume get jepa runs/{name}/checkpoint.pt {out}/")
