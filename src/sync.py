import argparse
import os
from pathlib import Path
import shutil
import subprocess

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / "output"
SYNCED_DIR = OUTPUT_DIR / "synced"


def _load_azure_config():
    load_dotenv(BASE_DIR / ".env")
    host = os.getenv("AZURE_VM_HOST", "").strip()
    user = os.getenv("AZURE_VM_USER", "azureuser").strip()
    ssh_key = os.getenv("AZURE_SSH_KEY", "").strip()
    remote_dir = os.getenv("AZURE_QUEUE_DIR", "~/queue").strip()
    if not host:
        raise RuntimeError(
            "AZURE_VM_HOST is not configured in .env (see .env.example)"
        )
    return {
        "host": host,
        "user": user,
        "ssh_key": ssh_key,
        "remote_dir": remote_dir,
    }


def _find_ready_pairs():
    """Returns sorted list of (mp4_path, json_path) pairs sitting in output/ or batch subdirs."""
    pairs = []
    if not OUTPUT_DIR.exists():
        return pairs
    for mp4 in sorted(OUTPUT_DIR.rglob("*.mp4")):
        if SYNCED_DIR in mp4.parents:
            continue
        meta = mp4.with_suffix(".json")
        if meta.exists():
            pairs.append((mp4, meta))
    return pairs


def sync_output_to_azure(mp4_path=None, json_path=None, dry_run=False):
    """Pushes ready .mp4 + .json pairs to Azure VM ~/queue/ via rsync (or scp fallback)."""
    if mp4_path and json_path:
        pairs = [(Path(mp4_path), Path(json_path))]
    else:
        pairs = _find_ready_pairs()

    if not pairs:
        print("No ready (.mp4 + .json) pairs found in output/ to sync.")
        return []

    cfg = _load_azure_config()
    remote_target = f"{cfg['user']}@{cfg['host']}:{cfg['remote_dir'].rstrip('/')}/"
    ssh_opts = ["ssh", "-o", "StrictHostKeyChecking=accept-new"]
    if cfg["ssh_key"]:
        ssh_opts += ["-i", str(Path(cfg["ssh_key"]).expanduser())]

    has_rsync = shutil.which("rsync") is not None
    synced = []

    if not dry_run:
        # Ensure remote queue directory exists on Azure VM
        subprocess.run([*ssh_opts, f"{cfg['user']}@{cfg['host']}", f"mkdir -p {cfg['remote_dir']}"], check=True)
        SYNCED_DIR.mkdir(parents=True, exist_ok=True)

    for mp4, meta in pairs:
        if not mp4.exists() or not meta.exists():
            raise FileNotFoundError(f"Missing pair files: {mp4}, {meta}")

        if has_rsync:
            ssh_cmd = " ".join(ssh_opts)
            cmd = ["rsync", "-avz", "--progress", "-e", ssh_cmd, str(mp4), str(meta), remote_target]
        else:
            scp_opts = ["-i", str(Path(cfg["ssh_key"]).expanduser())] if cfg["ssh_key"] else []
            cmd = ["scp", *scp_opts, str(mp4), str(meta), remote_target]

        if dry_run:
            print("[DRY-RUN] Would run:", " ".join(cmd))
        else:
            subprocess.run(cmd, check=True)
            mp4.rename(SYNCED_DIR / mp4.name)
            meta.rename(SYNCED_DIR / meta.name)
            print(f"Synced and archived locally -> {mp4.name}")
        synced.append((mp4, meta))

    return synced


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Push ready Shorts from output/ to Azure VM queue")
    parser.add_argument("--dry-run", action="store_true", help="Print sync commands without transferring")
    args = parser.parse_args()
    sync_output_to_azure(dry_run=args.dry_run)

