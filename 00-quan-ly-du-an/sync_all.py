#!/usr/bin/env python3
"""Token-efficient 1-command sync to GitHub (main) + Google Drive 5 TB (antigravity/).

Usage:
  python3 00-quan-ly-du-an/sync_all.py -m "Short commit message"
  python3 00-quan-ly-du-an/sync_all.py --heavy /path/to/model.onnx --drive-folder 03-flash-models
"""
import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
MAP_PATH = REPO / "00-quan-ly-du-an" / "drive_map.json"
MAX_GITHUB_BYTES = 50 * 1024 * 1024


def run(cmd, cwd=None):
    p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"CMD FAILED ({p.returncode}): {' '.join(cmd)}\n{p.stderr.strip() or p.stdout.strip()}")
    return p.stdout.rstrip("\r\n")


def extract_id(out: str) -> str:
    m = re.search(r"\{.*\}", out, re.S)
    if m:
        try:
            obj = json.loads(m.group(0))
            if "id" in obj:
                return obj["id"]
        except Exception:
            pass
    m2 = re.search(r"ID:\s*([A-Za-z0-9_-]+)", out)
    if m2:
        return m2.group(1)
    raise RuntimeError(f"Could not parse Drive ID from output: {out[:200]}")


def ensure_folder(dmap: dict, key: str) -> str:
    if key in dmap["folders"]:
        return dmap["folders"][key]
    out = run(["gdrive", "mutate", "mkdir", key, "--parent", dmap["folders"]["root"], "--json"])
    fid = extract_id(out)
    dmap["folders"][key] = fid
    return fid


def route_folder(rel_path: str) -> str:
    if rel_path == "AGENTS.md" or rel_path.startswith("00-quan-ly-du-an/"):
        return "00-quan-ly-du-an"
    if rel_path.startswith(("01-ban-giao/", "02-bao-cao/")):
        return "01-tai-lieu-va-ban-giao"
    if rel_path.startswith("05-models/"):
        return "03-flash-models"
    return "06-repo-sync"


def sync_file_to_drive(dmap: dict, key: str, local_path: Path, folder_key: str) -> str:
    if key in dmap["files"]:
        run(["gdrive", "mutate", "update", dmap["files"][key], str(local_path)])
        return "updated"
    parent_id = ensure_folder(dmap, folder_key)
    out = run(["gdrive", "mutate", "upload", str(local_path), "--parent", parent_id])
    dmap["files"][key] = extract_id(out)
    return "uploaded"


def git_changed_files() -> list[str]:
    out = run(["git", "status", "--porcelain"], cwd=REPO)
    files = []
    for line in out.splitlines():
        if not line.strip():
            continue
        status = line[:2]
        if "D" in status:
            continue
        path = line[3:].strip()
        if " -> " in path:
            path = path.split(" -> ", 1)[1]
        path = path.strip('"')
        full = REPO / path
        if full.is_file():
            files.append(path)
    return files


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-m", "--message", default="Sync project updates")
    ap.add_argument("--heavy", action="append", default=[], help="Heavy file(s) to sync to Drive only")
    ap.add_argument("--drive-folder", default="03-flash-models", help="Target folder key in drive_map.json for --heavy")
    ap.add_argument("--no-git", action="store_true", help="Skip git commit/push")
    args = ap.parse_args()

    dmap = json.loads(MAP_PATH.read_text(encoding="utf-8"))
    updated, uploaded = 0, 0

    # 1. Sync heavy files to Drive only
    for h in args.heavy:
        hp = Path(h).expanduser().resolve()
        if not hp.is_file():
            raise FileNotFoundError(f"Heavy file not found: {hp}")
        key = f"heavy:{args.drive_folder}/{hp.name}"
        action = sync_file_to_drive(dmap, key, hp, args.drive_folder)
        if action == "updated":
            updated += 1
        else:
            uploaded += 1

    # 2. Sync changed repo files to Drive (excluding drive_map.json until after map update)
    changed = [] if args.no_git else git_changed_files()
    for rel in changed:
        if rel == "00-quan-ly-du-an/drive_map.json":
            continue
        full = REPO / rel
        if full.stat().st_size > MAX_GITHUB_BYTES:
            raise RuntimeError(f"File >50MB in repo ({rel}); move outside repo and use --heavy")
        action = sync_file_to_drive(dmap, rel, full, route_folder(rel))
        if action == "updated":
            updated += 1
        else:
            uploaded += 1

    # Save and sync drive_map.json itself if anything changed
    if updated or uploaded or "00-quan-ly-du-an/drive_map.json" in changed:
        MAP_PATH.write_text(json.dumps(dmap, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        action = sync_file_to_drive(dmap, "00-quan-ly-du-an/drive_map.json", MAP_PATH, "00-quan-ly-du-an")
        if action == "updated":
            updated += 1
        else:
            uploaded += 1
        # Persist map ID if newly uploaded
        MAP_PATH.write_text(json.dumps(dmap, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # 3. Single quiet git commit + push
    git_summary = "skipped"
    if not args.no_git:
        final_changed = git_changed_files()
        if final_changed:
            run(["git", "add", "-A"], cwd=REPO)
            run(["git", "commit", "-q", "-m", args.message], cwd=REPO)
            run(["git", "push", "-q", "origin", "main"], cwd=REPO)
            sha = run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO)
            git_summary = f"{sha} ({len(final_changed)} files)"
        else:
            git_summary = "clean"

    print(f"SYNC OK | git={git_summary} | drive={updated} updated, {uploaded} uploaded")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"SYNC ERROR: {e}", file=sys.stderr)
        sys.exit(1)
