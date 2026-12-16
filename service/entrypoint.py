"""
aify-llamacpp — Entrypoint

1. Downloads the model from HuggingFace if not cached
2. Launches llama-server (official llama.cpp server) as a subprocess
3. Starts a lightweight FastAPI proxy for /health, /ready, /info, /v1/models
   The llama-server handles /v1/chat/completions, /v1/completions, /v1/embeddings natively
"""

import json
import logging
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger("entrypoint")


def load_model_config(model_name: str, config_dir: str) -> dict:
    config_path = Path(config_dir) / "models" / f"{model_name}.json"
    if not config_path.exists():
        available = [p.stem for p in (Path(config_dir) / "models").glob("*.json")]
        logger.error(f"Model config not found: {config_path}. Available: {available}")
        sys.exit(1)
    with open(config_path) as f:
        return json.load(f)


def download_artifact(repo: str, filename: str, model_dir: str, hf_token: str = "") -> str:
    artifact_path = Path(model_dir) / filename
    if artifact_path.exists():
        logger.info(f"Artifact cached: {artifact_path}")
        return str(artifact_path)

    logger.info(f"Downloading {filename} from {repo}...")
    os.makedirs(model_dir, exist_ok=True)

    from huggingface_hub import hf_hub_download
    kwargs = {"repo_id": repo, "filename": filename, "local_dir": model_dir}
    if hf_token:
        kwargs["token"] = hf_token

    path = hf_hub_download(**kwargs)
    logger.info(f"Downloaded: {path}")
    return str(path)


SPLIT_NAME = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$")


def split_siblings(filename: str) -> list:
    """The other files of a split GGUF, named from its first split; [] for a single file.

    llama-server opens split 1 and looks for the rest next to it under the same
    numbering, so every one of them has to be on disk before it starts.
    """
    match = SPLIT_NAME.search(filename)
    if not match:
        return []
    index, count = int(match.group(1)), int(match.group(2))
    if index != 1:
        raise ValueError(f"{filename}: the catalog must name split 00001, not split {index}")
    prefix = filename[:match.start()]
    return [f"{prefix}-{i:05d}-of-{count:05d}.gguf" for i in range(2, count + 1)]


def fetch_split(name: str, model_config: dict, model_dir: str, hf_token: str) -> str:
    """Put one split on disk under the name llama-server expects.

    Most repos ship every split side by side. Some ship a split once for all
    their quants under another name (ISTA-DASLab's shared n-gram table); a
    `split_sources` entry fetches that file and links it in under the split name.
    """
    source = model_config.get("split_sources", {}).get(name)
    if source is None:
        return download_artifact(model_config["repo"], name, model_dir, hf_token)

    target = download_artifact(source.get("repo", model_config["repo"]), source["filename"], model_dir, hf_token)
    link = Path(model_dir) / name
    if not link.exists():
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to(os.path.relpath(target, link.parent))
        logger.info(f"Linked split {name} -> {source['filename']}")
    return str(link)


def download_model(model_config: dict, model_dir: str, hf_token: str = "") -> str:
    """Download the model file and, for a split GGUF, every other split."""
    filename = model_config["filename"]
    siblings = split_siblings(filename)
    unknown = set(model_config.get("split_sources", {})) - set(siblings)
    if unknown:
        raise ValueError(f"split_sources names files that are not splits of {filename}: {sorted(unknown)}")

    model_path = download_artifact(model_config["repo"], filename, model_dir, hf_token)
    for name in siblings:
        fetch_split(name, model_config, model_dir, hf_token)
    return model_path


def build_server_args(model_path: str, model_config: dict) -> list:
    """Build llama-server command-line arguments."""
    port = os.getenv("SERVICE_PORT", "8080")
    gpu_layers = int(os.getenv("GPU_LAYERS", "-1"))
    ctx = int(os.getenv("CONTEXT_LENGTH", "0"))
    # Env first, then the catalog -- same precedence as ctx below. The catalog is
    # what actually propagates: it is synced to the shared volume and re-read on
    # every start, whereas environment is fixed when the container is CREATED, so
    # an env-only setting silently keeps its old value across a stop/start. That
    # cost a benchmark arm: the catalog said 2048 and the process ran 512.
    n_batch = int(os.getenv("N_BATCH", "0")) or int(model_config.get("n_batch", 512))
    n_threads = int(os.getenv("N_THREADS", "0")) or int(model_config.get("n_threads", 0))
    flash_attn = os.getenv("FLASH_ATTENTION", "true").lower() == "true"

    if ctx == 0:
        ctx = model_config.get("context_length", 4096)

    args = [
        "llama-server",
        "--model", model_path,
        "--port", port,
        "--host", "0.0.0.0",
        "--ctx-size", str(ctx),
        "--batch-size", str(n_batch),
        "--n-gpu-layers", str(gpu_layers),
    ]

    if n_threads > 0:
        args.extend(["--threads", str(n_threads)])

    if flash_attn:
        args.extend(["--flash-attn", "on"])

    # Embedding model: enable embedding endpoint
    if model_config.get("type") == "embedding":
        args.append("--embedding")

    mmproj_filename = model_config.get("mmproj_filename")
    if mmproj_filename:
        mmproj_repo = model_config.get("mmproj_repo", model_config["repo"])
        mmproj_path = str(Path(os.getenv("MODEL_DIR", "/data/models")) / mmproj_filename)
        logger.info(f"Enabling multimodal projector: {mmproj_filename} from {mmproj_repo}")
        args.extend(["--mmproj", mmproj_path])

    # Extra args from model config (e.g. --reasoning-budget, --no-mmap, --jinja, --cache-type-k)
    extra = model_config.get("extra_args", [])
    if extra:
        # Filter out args already set via env vars to avoid duplicates
        skip_next = False
        for i, arg in enumerate(extra):
            if skip_next:
                skip_next = False
                continue
            # Skip --flash-attn (handled above), --n-gpu-layers (handled above)
            if arg in ("--flash-attn", "-fa", "--n-gpu-layers", "-ngl"):
                skip_next = True  # skip the value too
                continue
            args.append(arg)

    return args


def main():
    model_name = os.getenv("MODEL_NAME", "")
    if not model_name:
        logger.error("MODEL_NAME not set")
        sys.exit(1)

    config_dir = os.getenv("CONFIG_DIR", "/app/config")
    model_dir = os.getenv("MODEL_DIR", "/data/models")
    hf_token = os.getenv("HF_TOKEN", "")

    # 1. Load config
    model_config = load_model_config(model_name, config_dir)
    logger.info(f"Model: {model_name} — {model_config.get('description', '')}")

    # 2. Download model
    model_path = download_model(model_config, model_dir, hf_token)

    mmproj_filename = model_config.get("mmproj_filename")
    mmproj_path = None
    if mmproj_filename:
        mmproj_path = download_artifact(
            model_config.get("mmproj_repo", model_config["repo"]),
            mmproj_filename,
            model_dir,
            hf_token,
        )

    # 3. Build and launch llama-server
    args = build_server_args(model_path, model_config)
    logger.info(f"Starting: {' '.join(args)}")

    # Write model info for the management sidecar
    info_path = Path("/tmp/model_info.json")
    info_path.write_text(json.dumps({
        "name": model_name,
        "type": model_config.get("type", "chat"),
        "description": model_config.get("description", ""),
        "context_length": model_config.get("context_length", 4096),
        "embedding_dims": model_config.get("embedding_dims"),
        "model_path": model_path,
        "multimodal": bool(mmproj_filename),
        "mmproj_path": mmproj_path,
    }))

    # Forward signals to child process
    process = subprocess.Popen(args)

    def handle_signal(sig, frame):
        process.send_signal(sig)

    signal.signal(signal.SIGTERM, handle_signal)
    signal.signal(signal.SIGINT, handle_signal)

    # Wait for process to exit
    sys.exit(process.wait())


if __name__ == "__main__":
    main()
