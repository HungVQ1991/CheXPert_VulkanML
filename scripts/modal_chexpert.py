import json
import os
import shlex
import struct
import subprocess
import threading
import time
import urllib.request
import modal

LOCAL_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

app = modal.App("chexpert-vulkanml")

data_vol = modal.Volume.from_name("chexpert-data", create_if_missing=True)
out_vol = modal.Volume.from_name("chexpert-output", create_if_missing=True)

IGNORE_PATTERNS = [
    "data",
    "data/**",
    "output",
    "output/**",
    "build",
    "build/**",
    "build_release",
    "build_release/**",
    "logs",
    "logs/**",
    ".git",
    ".git/**",
    ".vscode",
    ".vscode/**",
    "__pycache__",
    "**/__pycache__",
    "*.pptx",
    "*.docx",
    "*.nnck",
    "*.bin",
    "*.idx",
    "*.jpg",
    "*.jpeg",
    "*.png",
    "*.log",
]

image = (
    modal.Image.from_registry("ubuntu:24.04", add_python="3.11")
    .apt_install(
        "g++",
        "cmake",
        "ninja-build",
        "libvulkan1",
        "libvulkan-dev",
        "vulkan-tools",
        "glslc",
        "libshaderc-dev",
        "libglm-dev",
        "libxext6",
        "libgl1",
        "libegl1",
    )
    .env(
        {
            "VK_DRIVER_FILES": "/etc/vulkan/icd.d/nvidia_icd.json",
            "LD_LIBRARY_PATH": "/app/build_release:/app/build_release/bin",
            "DEBIAN_FRONTEND": "noninteractive",
            "VULKANML_MAX_IM2COL_MB": "1024",
            "VULKANML_SPLITK_TARGET_WGS": "256",
        }
    )
    .add_local_dir(LOCAL_ROOT, remote_path="/app", copy=True, ignore=IGNORE_PATTERNS)
    .run_commands(
        (
            "ls -la /usr/lib/x86_64-linux-gnu/libshaderc* && "
            "SHADERC_SO=\"\" && "
            "for cand in "
            "/usr/lib/x86_64-linux-gnu/libshaderc_shared.so "
            "/usr/lib/x86_64-linux-gnu/libshaderc.so "
            "/usr/lib/x86_64-linux-gnu/libshaderc_shared.so.1 "
            "/usr/lib/x86_64-linux-gnu/libshaderc.so.1; do "
            "if [ -e \"$cand\" ]; then SHADERC_SO=\"$cand\"; break; fi; "
            "done && "
            "echo \"Using SHADERC_LIB=$SHADERC_SO\" && "
            "test -n \"$SHADERC_SO\" && "
            "cmake -S /app -B /app/build_release -DCMAKE_BUILD_TYPE=Release "
            "-DVULKANML_BUILD_SHADERS=OFF -DSHADERC_LIB=\"$SHADERC_SO\""
        ),
        "cmake --build /app/build_release --target vulkanml_core chexlocalize_ext train_chexpert train_chexpert_resnet34d vulkanml_tests -j 4",
    )
)


@app.function(
    image=image,
    gpu="L40S",
    cpu=8,
    memory=32768,
    timeout=1800,
)
def run_tests(test_regex: str = ""):
    subprocess.run(["nvidia-smi"], cwd="/app", check=False)
    subprocess.run(["sh", "-c", "vulkaninfo --summary | head -n 45"], cwd="/app", check=False)
    cmd = ["ctest", "--test-dir", "/app/build_release", "--output-on-failure"]
    if test_regex:
        cmd.extend(["-R", test_regex])
    res = subprocess.run(cmd, cwd="/app")
    if res.returncode != 0:
        raise RuntimeError(f"ctest failed with exit code {res.returncode}")


@app.function(
    image=image,
    gpu="L40S",
    cpu=8,
    memory=32768,
    timeout=36000,
    volumes={
        "/vol/data": data_vol,
        "/vol/output": out_vol,
    },
)
def run_job(binary: str, cli_args: list[str]):
    allowed_bins = {"train_chexpert", "train_chexpert_resnet34d"}
    if binary not in allowed_bins:
        raise ValueError(f"Unsupported binary '{binary}'. Expected one of {sorted(allowed_bins)}")

    data_vol.reload()
    out_vol.reload()

    exe_path = os.path.join("/app/build_release/bin", binary)
    cmd = [exe_path] + cli_args
    print("Executing:", " ".join(cmd), flush=True)

    stop_event = threading.Event()
    commit_lock = threading.Lock()

    def scan_nnck():
        found = {}
        for root_dir, _, files in os.walk("/vol/output"):
            for fname in files:
                if not fname.endswith(".nnck"):
                    continue
                fpath = os.path.join(root_dir, fname)
                try:
                    st = os.stat(fpath)
                except OSError:
                    continue
                found[fpath] = (st.st_mtime_ns, st.st_size)
        return found

    init_snap = scan_nnck()
    init_time = time.time()
    last_seen = {p: (sig, init_time) for p, sig in init_snap.items()}
    committed = dict(init_snap)

    def checkpoint_watcher():
        while not stop_event.wait(30.0):
            try:
                now = time.time()
                pending_commits = {}
                for fpath, sig in scan_nnck().items():
                    prev = last_seen.get(fpath)
                    if prev is None or prev[0] != sig:
                        last_seen[fpath] = (sig, now)
                    elif committed.get(fpath) != sig and (now - prev[1]) >= 2.0:
                        pending_commits[fpath] = sig
                if pending_commits:
                    with commit_lock:
                        out_vol.commit()
                    committed.update(pending_commits)
                    print("[Modal] Auto-committed updated checkpoints to chexpert-output", flush=True)
            except Exception as exc:
                print(f"[Modal] Checkpoint watcher warning: {exc}", flush=True)

    watcher = threading.Thread(target=checkpoint_watcher, daemon=True)
    watcher.start()
    try:
        res = subprocess.run(cmd, cwd="/app")
        if res.returncode != 0:
            raise RuntimeError(f"{binary} failed with exit code {res.returncode}")
    finally:
        stop_event.set()
        watcher.join(timeout=60.0)
        with commit_lock:
            out_vol.commit()
        print("Committed Modal output volume: chexpert-output", flush=True)


@app.function(
    image=image,
    cpu=2,
    memory=2048,
    timeout=900,
    volumes={
        "/vol/data": data_vol,
    },
)
def fetch_pretrained(
    repo_id: str = "timm/resnet34d.ra2_in1k",
    filename: str = "model.safetensors",
    dest_name: str = "resnet34d.safetensors",
):
    data_vol.reload()
    os.makedirs("/vol/data", exist_ok=True)
    dest_path = os.path.join("/vol/data", dest_name)
    tmp_path = dest_path + ".tmp"
    url = f"https://huggingface.co/{repo_id}/resolve/main/{filename}"
    print(f"Downloading {url} -> {dest_path} ...", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(req, timeout=300) as resp, open(tmp_path, "wb") as out_f:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                out_f.write(chunk)
        size_bytes = os.path.getsize(tmp_path)
        if size_bytes < 50 * 1024 * 1024:
            raise RuntimeError(f"Downloaded file too small: {size_bytes} bytes")
        with open(tmp_path, "rb") as f:
            hdr_len_bytes = f.read(8)
            if len(hdr_len_bytes) != 8:
                raise RuntimeError("Invalid SafeTensors file: missing header length")
            hdr_len = struct.unpack("<Q", hdr_len_bytes)[0]
            if hdr_len == 0 or hdr_len > 16 * 1024 * 1024:
                raise RuntimeError(f"Unexpected SafeTensors header size: {hdr_len}")
            hdr_json = json.loads(f.read(hdr_len).decode("utf-8"))
            if not isinstance(hdr_json, dict) or not hdr_json:
                raise RuntimeError("Invalid SafeTensors JSON header")
        os.replace(tmp_path, dest_path)
    except Exception:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise
    data_vol.commit()
    print(f"Saved {dest_path} ({size_bytes / (1024 * 1024):.2f} MB) and committed chexpert-data", flush=True)


def build_default_args(action: str, target_bin: str) -> list[str]:
    if action == "train":
        if target_bin == "train_chexpert_resnet34d":
            return [
                "--pretrained",
                "/vol/data/resnet34d.safetensors",
                "--train-bin",
                "/vol/data/chexpert_train_320x320.bin",
                "--mask-cache",
                "/vol/data/chexpert_masks_80x80.bin",
                "--val-bin",
                "/vol/data/chexpert_val_internal_320x320.bin",
                "--out-dir",
                "/vol/output/chexpert_resnet34d",
                "--batch-size",
                "32",
                "--accum-steps",
                "4",
                "--epochs",
                "10",
                "--freeze-epochs",
                "2",
                "--lr",
                "2e-4",
                "--unfreeze-lr",
                "5e-5",
                "--sampling",
                "shuffle",
                "--uncertainty",
                "u-selective",
                "--ema-decay",
                "0.992",
                "--cutout-prob",
                "0.25",
                "--warmup-frac",
                "0.25",
                "--loss-scale",
                "1024",
                "--max-train",
                "0",
            ]
        return [
            "--train",
            "--train-bin",
            "/vol/data/chexpert_train_320x320.bin",
            "--mask-channel",
            "--mask-cache",
            "/vol/data/chexpert_masks_80x80.bin",
            "--val-bin",
            "/vol/data/chexpert_val_internal_320x320.bin",
            "--out-dir",
            "/vol/output/chexpert",
            "--batch-size",
            "64",
            "--accum-steps",
            "2",
            "--epochs",
            "8",
            "--sampling",
            "shuffle",
            "--uncertainty",
            "u-selective",
            "--ema-decay",
            "0.992",
            "--tta",
        ]
    if action == "eval":
        return [
            "--optimize-thresholds",
            "--resume",
            "/vol/output/chexpert/chexpert_csra_best.nnck",
            "--val-bin",
            "/vol/data/chexpert_val_internal_320x320.bin",
            "--max-val-samples",
            "4000",
            "--tta",
        ]
    if action == "finetune":
        return [
            "--resume",
            "/vol/output/chexpert_resnet34d/chexpert_resnet34d_best.nnck",
            "--train-bin",
            "/vol/data/chexpert_train_320x320.bin",
            "--mask-cache",
            "/vol/data/chexpert_masks_80x80.bin",
            "--val-bin",
            "/vol/data/chexpert_val_internal_320x320.bin",
            "--out-dir",
            "/vol/output/chexpert_resnet34d_v2",
            "--reset-optimizer",
            "--epochs",
            "8",
            "--freeze-epochs",
            "0",
            "--batch-size",
            "32",
            "--accum-steps",
            "4",
            "--lr",
            "1e-4",
            "--lr-scales",
            "0.1,0.25,0.5,1.0,3.0",
            "--asl-gamma-pos",
            "0.0",
            "--asl-gamma-neg",
            "1.0",
            "--asl-clip-margin",
            "0.02",
            "--label-smoothing",
            "0.05",
            "--self-train-uncertain",
            "--train-label-hierarchy",
            "--swa-start",
            "5",
            "--sampling",
            "shuffle",
            "--uncertainty",
            "u-selective",
            "--ema-decay",
            "0.992",
            "--cutout-prob",
            "0.25",
            "--warmup-frac",
            "0.25",
            "--loss-scale",
            "1024",
            "--max-train",
            "0",
        ]
    raise ValueError(f"Unsupported action '{action}'")


@app.local_entrypoint()
def main(
    action: str = "test",
    target_bin: str = "train_chexpert",
    test_regex: str = "",
    extra_args: str = "",
):
    if action == "test":
        run_tests.remote(test_regex)
        return
    if action == "fetch-pretrained":
        fetch_pretrained.remote()
        return
    if action in {"train", "finetune", "eval"}:
        cli_args = shlex.split(extra_args) if extra_args.strip() else build_default_args(action, target_bin)
        run_job.remote(target_bin, cli_args)
        return
    raise ValueError("action must be one of: test, fetch-pretrained, train, finetune, eval")
