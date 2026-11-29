#!/usr/bin/env python
"""Resolve, pin and download the round-6 candidate models. No model is loaded here.

    python scripts/local/fetch_models.py --resolve [--keys q35_2b,q35_4b] [--include-gated]
    python scripts/local/fetch_models.py --download [--keys ...] [--formats gguf,mlx] [--quants q4_k_m]
    python scripts/local/fetch_models.py --verify

--resolve writes configs/local_model_pins.yaml. For every candidate and format it records:
- the first preferred repo that exists (configs/local_models.yaml candidates:);
- its commit (revision), licence and gated flag;
- every file to fetch, with its size and checksum (LFS sha256, or the git blob id for small files).
Review and commit that file before --download.

--download fetches exactly those files at that revision into models/hf/<key>-<format>/ and verifies every checksum; a
mismatch deletes the file. Only weights and tokenizer/config files are accepted: no pickles (.bin/.pt) and no code
(.py). Gated repos (Gemma) need the licence accepted on Hugging Face and HF_TOKEN in .env.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
from pathlib import Path

import yaml

from toyrec.config import ROOT, load

PINS = ROOT / "configs" / "local_model_pins.yaml"
ALLOWED = (".gguf", ".safetensors", ".json", ".txt", ".jinja", ".model", ".tiktoken")
DENIED = (".bin", ".pt", ".pth", ".pkl", ".pickle", ".py", ".ckpt", ".h5", ".msgpack", ".onnx")
SKIP = ("README.md", ".gitattributes")


def token() -> str | None:
    if os.environ.get("HF_TOKEN"):
        return os.environ["HF_TOKEN"]
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            if line.startswith("HF_TOKEN=") and line.split("=", 1)[1].strip():
                return line.split("=", 1)[1].strip()
    return None


def license_of(info) -> str | None:
    lic = (getattr(info, "card_data", None) or {}).get("license") if getattr(info, "card_data", None) else None
    return lic or next((t.split(":", 1)[1] for t in (info.tags or []) if t.startswith("license:")), None)


def pick_files(info, fmt: str, quants: dict) -> dict:
    """GGUF: one file (or split parts) per wanted quant, no vision projector. MLX: weights + tokenizer/config."""
    sib = [s for s in info.siblings if not s.rfilename.endswith(DENIED) and s.rfilename not in SKIP]
    entry = lambda s: {"name": s.rfilename, "size": s.size, "sha256": s.lfs.sha256 if s.lfs else None,  # noqa: E731
                       "blob_id": None if s.lfs else s.blob_id}
    if fmt == "mlx":
        files = [entry(s) for s in sib if s.rfilename.endswith(ALLOWED) and "/" not in s.rfilename]
        return {"all": files} if any(f["name"].endswith(".safetensors") for f in files) else {}
    out = {}
    ggufs = [s for s in sib if s.rfilename.endswith(".gguf") and "mmproj" not in s.rfilename.lower()
             and not Path(s.rfilename).name.lower().startswith("mtp-")]   # vision projector / MTP draft add-ons
    for q, patterns in quants.items():
        hit = [s for s in ggufs if any(p in Path(s.rfilename).name for p in patterns)]
        if hit:
            out[q] = sorted((entry(s) for s in hit), key=lambda f: f["name"])
    return out


def resolve(keys: list[str], include_gated: bool, update: bool = False) -> dict:
    from huggingface_hub import HfApi
    cfg = load("local_models")
    api, tok = HfApi(), token()
    pins = yaml.safe_load(PINS.read_text()) if PINS.exists() else {}
    pins.setdefault("models", {})
    for key in keys:
        cand = cfg["candidates"][key]
        if cand.get("gated") and not (include_gated and tok):
            print(f"{key}: gated ({cand['label']}) - skipped (accept the licence on Hugging Face, put HF_TOKEN in .env, "
                  f"and pass --include-gated)")
            continue
        rec = {"label": cand["label"], "params_b": cand["params_b"], "roles": cand["roles"],
               "chat_template_kwargs": cand.get("chat_template_kwargs") or {}}
        old = pins["models"].get(key, {})
        for fmt in ("gguf", "mlx"):
            for repo in cand.get(fmt, []):
                # re-resolving keeps an existing pin's revision (so verified downloads stay valid) unless --update
                rev = (old.get(fmt) or {}).get("revision") if (old.get(fmt) or {}).get("repo") == repo and not update else None
                try:
                    info = api.model_info(repo, revision=rev, files_metadata=True, token=tok)
                except Exception as e:  # noqa: BLE001 - missing or private repo: try the next one
                    print(f"{key}: {repo} not usable ({e.__class__.__name__})")
                    continue
                files = pick_files(info, fmt, cfg["gguf_quants"])
                if not files:
                    print(f"{key}: {repo} has no suitable {fmt} files")
                    continue
                rec[fmt] = {"repo": repo, "revision": info.sha, "license": license_of(info), "gated": bool(info.gated),
                            "files": files, "local_dir": f"{cfg['download_dir']}/{key}-{fmt}"}
                sizes = {q: round(sum(f["size"] or 0 for f in fs) / 1024**3, 3) for q, fs in files.items()}
                print(f"{key}: {fmt} {repo}@{info.sha[:12]} licence={rec[fmt]['license']} sizes(GB)={sizes}")
                break
        if "gguf" in rec or "mlx" in rec:
            pins["models"][key] = rec
    PINS.write_text("# Generated by scripts/local/fetch_models.py --resolve - review before --download; do not edit by hand.\n"
                    + yaml.safe_dump(pins, sort_keys=False, width=120))
    print(f"wrote {PINS.relative_to(ROOT)}")
    return pins


def git_blob_id(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def verify_file(path: Path, f: dict) -> bool:
    if f.get("sha256"):
        h = hashlib.sha256()
        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 24), b""):
                h.update(chunk)
        return h.hexdigest() == f["sha256"]
    return git_blob_id(path.read_bytes()) == f.get("blob_id")


def download(keys: list[str], formats: list[str], quants: list[str]) -> bool:
    from huggingface_hub import hf_hub_download
    pins = yaml.safe_load(PINS.read_text())["models"]
    ok = True
    for key in keys:
        for fmt in formats:
            pin = pins.get(key, {}).get(fmt)
            if not pin:
                continue
            groups = pin["files"]["all"] if fmt == "mlx" else [f for q in quants for f in pin["files"].get(q, [])]
            dest = ROOT / pin["local_dir"]
            for f in groups:
                if not f["name"].endswith(ALLOWED):
                    sys.exit(f"refusing {f['name']}: not an accepted file type")
                target = dest / f["name"]
                if target.exists() and verify_file(target, f):
                    continue
                print(f"{key}: downloading {pin['repo']}@{pin['revision'][:12]}/{f['name']} ({(f['size'] or 0) / 1024**3:.2f} GB)")
                path = Path(hf_hub_download(pin["repo"], f["name"], revision=pin["revision"], local_dir=dest, token=token()))
                if not verify_file(path, f):
                    path.unlink()
                    print(f"  CHECKSUM MISMATCH - deleted {path}")
                    ok = False
    return ok


def verify(keys: list[str]) -> bool:
    pins = yaml.safe_load(PINS.read_text())["models"]
    ok = True
    for key in keys:
        for fmt in ("gguf", "mlx"):
            pin = pins.get(key, {}).get(fmt)
            if not pin:
                continue
            for files in pin["files"].values():
                for f in files:
                    p = ROOT / pin["local_dir"] / f["name"]
                    if p.exists():
                        good = verify_file(p, f)
                        ok &= good
                        print(f"{'ok ' if good else 'BAD'} {key}/{fmt}/{f['name']}")
    return ok


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--resolve", action="store_true")
    g.add_argument("--download", action="store_true")
    g.add_argument("--verify", action="store_true")
    ap.add_argument("--keys", default="", help="comma-separated candidate keys (default: all)")
    ap.add_argument("--include-gated", action="store_true")
    ap.add_argument("--update", action="store_true", help="with --resolve: move pins to the latest revision")
    ap.add_argument("--formats", default="gguf,mlx")
    ap.add_argument("--quants", default="q4_k_m")
    args = ap.parse_args()
    keys = [k for k in args.keys.split(",") if k] or list(load("local_models")["candidates"])
    if args.resolve:
        resolve(keys, args.include_gated, args.update)
    elif args.download:
        sys.exit(0 if download(keys, args.formats.split(","), args.quants.split(",")) else 1)
    else:
        sys.exit(0 if verify(keys) else 1)


if __name__ == "__main__":
    main()
