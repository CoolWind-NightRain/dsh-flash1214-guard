#!/usr/bin/env python3
"""Non-destructive layer-15 subspace projection patcher for official DeepSeek `inference/model.py`.

Uses only the Python standard library (torch is only needed later inside the patched model process).
Marker protocol is byte-compatible with `src/patcher.ts` and the DSH `flash1214_guard` tool:
  - patches in place ONLY after writing `<model.py>.l15-1214.bak` (never overwritten once created)
  - validates with `ast.parse` BEFORE replacing the target file (atomic os.replace)
  - restores by surgically removing marker blocks (or `--force` from `.bak`), verifying SHA-256

Examples:
  python l15_official_patch.py apply   --model-py /weights/inference/model.py
  python l15_official_patch.py check   --model-py /weights/inference/model.py
  python l15_official_patch.py restore --model-py /weights/inference/model.py
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path

BASIS_FILENAME = "subspace_L15_1214.pt"
BASIS_SHA256 = "7c323207748da41b8a653bf81c77b9f888a557741bdf46c4a26edd066d643297"

LOAD_BEGIN = "# >>> dsh-flash1214-l15-projection:load >>>"
LOAD_END = "# <<< dsh-flash1214-l15-projection:load <<<"
BODY_BEGIN = "# >>> dsh-flash1214-l15-projection:body >>>"
BODY_END = "# <<< dsh-flash1214-l15-projection:body <<<"

LOOP_RE = re.compile(r"^([ \t]*)for\s+i\s*,\s*layer\s+in\s+enumerate\(\s*self\.layers\s*\)\s*:")
CALL_RE = re.compile(r"^([ \t]*)h\s*,\s*pre_mix\s*=\s*layer\(")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def default_basis() -> Path:
    return Path(__file__).resolve().parent.parent / "assets" / BASIS_FILENAME


def atomic_write(target: Path, data: bytes, mode: int | None = None) -> None:
    tmp = target.with_name(f".l15-py-{os.getpid()}-{time.time_ns()}.tmp")
    tmp.write_bytes(data)
    if mode is not None:
        try:
            os.chmod(tmp, mode)
        except OSError:
            pass
    os.replace(tmp, target)


def inspect_source(text: str) -> dict:
    if LOAD_BEGIN in text or BODY_BEGIN in text:
        return {"ok": True, "already_patched": True}
    if not re.search(r"^[ \t]*class\s+Transformer\b", text, re.M):
        return {"ok": False, "reason": "missing `class Transformer` (expected official DeepSeek inference/model.py)"}
    lines = text.splitlines(keepends=True)
    loop_idx = -1
    loop_ind = ""
    for i, line in enumerate(lines):
        stripped = line.rstrip("\r\n")
        m = LOOP_RE.match(stripped)
        if m:
            loop_idx, loop_ind = i, m.group(1)
            break
    if loop_idx < 0:
        return {"ok": False, "reason": "missing `for i, layer in enumerate(self.layers):` loop anchor"}
    for i in range(loop_idx + 1, len(lines)):
        stripped = lines[i].rstrip("\r\n")
        ind = stripped[: len(stripped) - len(stripped.lstrip(" \t"))]
        if len(ind) <= len(loop_ind):
            return {"ok": False, "reason": "left layer loop before finding `h, pre_mix = layer(...)`"}
        if CALL_RE.match(stripped):
            if not stripped.rstrip().endswith(")"):
                return {"ok": False, "reason": "multi-line layer() call; patch manually"}
            return {"ok": True, "already_patched": False, "loop_idx": loop_idx, "call_idx": i, "loop_ind": loop_ind, "call_ind": ind}
    return {"ok": False, "reason": "missing `h, pre_mix = layer(...)` inside Transformer.forward"}


def build_load_block(indent: str, eol: str, basis_path: Path) -> str:
    p = json.dumps(str(basis_path.resolve()).replace("\\", "/"))
    return eol.join([
        indent + LOAD_BEGIN,
        f"{indent}_l15_fix = torch.load({p}, map_location=\"cpu\")",
        f"{indent}_l15_basis_cache = {{}}",
        indent + LOAD_END,
        "",
    ])


def build_body_block(indent: str, eol: str) -> str:
    inner = indent + "    "
    return eol.join([
        indent + BODY_BEGIN,
        f"{indent}if i == _l15_fix[\"layer\"]:",
        f"{inner}# Project concatenated Hyper-Connection residuals over all positions (incl. BOS).",
        f"{inner}_l15_b = _l15_basis_cache.get(\"basis\")",
        f"{inner}if _l15_b is None or _l15_b.device != h.device:",
        f"{inner}    _l15_b = _l15_fix[\"basis\"].to(device=h.device, dtype=torch.float32)",
        f"{inner}    _l15_basis_cache[\"basis\"] = _l15_b",
        f"{inner}_l15_v = h.reshape(*h.shape[:2], -1).float()",
        f"{inner}_l15_v = _l15_v - (_l15_v @ _l15_b.T) @ _l15_b",
        f"{inner}h = _l15_v.reshape(h.shape).to(h.dtype)",
        indent + BODY_END,
        "",
    ])


def cmd_apply(model_py: Path, basis: Path) -> dict:
    src_bytes = model_py.read_bytes()
    src = src_bytes.decode("utf-8")
    info = inspect_source(src)
    if not info["ok"]:
        return {"ok": False, "changed": False, "message": info["reason"]}
    if info["already_patched"]:
        return {"ok": True, "changed": False, "message": "already patched"}
    if not basis.is_file():
        return {"ok": False, "changed": False, "message": f"basis missing: {basis}"}

    target_basis = model_py.parent / BASIS_FILENAME
    if target_basis.resolve() != basis.resolve():
        if target_basis.exists():
            if sha256_bytes(target_basis.read_bytes()) != sha256_bytes(basis.read_bytes()):
                return {"ok": False, "changed": False, "message": f"{target_basis} exists with different sha256; refusing overwrite"}
        else:
            shutil.copyfile(basis, target_basis)

    eol = "\r\n" if "\r\n" in src else "\n"
    lines = src.splitlines(keepends=True)
    patched = (
        "".join(lines[: info["loop_idx"]])
        + build_load_block(info["loop_ind"], eol, target_basis)
        + "".join(lines[info["loop_idx"] : info["call_idx"] + 1])
        + build_body_block(info["call_ind"], eol)
        + "".join(lines[info["call_idx"] + 1 :])
    )
    # Fail before touching model.py if syntax is invalid.
    ast.parse(patched, filename=str(model_py))

    backup = model_py.with_name(model_py.name + ".l15-1214.bak")
    meta_p = model_py.with_name(model_py.name + ".l15-1214.json")
    if not backup.exists():
        backup.write_bytes(src_bytes)
    orig_sha = sha256_bytes(src_bytes)
    mode = model_py.stat().st_mode
    atomic_write(model_py, patched.encode("utf-8"), mode)
    meta = {
        "schema": 1,
        "patcher": "l15_official_patch.py",
        "originalSha256": orig_sha,
        "patchedSha256": sha256_bytes(model_py.read_bytes()),
        "basisPath": str(target_basis),
        "basisSha256": sha256_bytes(target_basis.read_bytes()),
    }
    meta_p.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return {"ok": True, "changed": True, "message": "patched; restart serving process", "metadata": meta}


def strip_block(text: str, begin: str, end: str) -> tuple[str, int]:
    lines = text.splitlines(keepends=True)
    out, inside, removed = [], False, 0
    for line in lines:
        s = line.rstrip("\r\n")
        if not inside and begin in s:
            inside = True
            removed += 1
            continue
        if inside:
            removed += 1
            if end in s:
                inside = False
            continue
        out.append(line)
    if inside:
        return text, 0
    return "".join(out), removed


def cmd_restore(model_py: Path, force: bool) -> dict:
    text = model_py.read_bytes().decode("utf-8")
    if LOAD_BEGIN not in text and BODY_BEGIN not in text:
        backup = model_py.with_name(model_py.name + ".l15-1214.bak")
        if force and backup.exists():
            atomic_write(model_py, backup.read_bytes(), model_py.stat().st_mode)
            return {"ok": True, "changed": True, "message": "restored from backup (force)"}
        return {"ok": True, "changed": False, "message": "not patched"}
    s1, n1 = strip_block(text, LOAD_BEGIN, LOAD_END)
    s2, n2 = strip_block(s1, BODY_BEGIN, BODY_END)
    if n1 == 0 or n2 == 0:
        return {"ok": False, "changed": False, "message": "partial markers; manual inspection needed"}
    atomic_write(model_py, s2.encode("utf-8"), model_py.stat().st_mode)
    meta_p = model_py.with_name(model_py.name + ".l15-1214.json")
    identical = None
    try:
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        identical = sha256_bytes(model_py.read_bytes()) == meta.get("originalSha256")
    except Exception:
        pass
    if meta_p.exists():
        meta_p.unlink()
    return {"ok": True, "changed": True, "byte_identical_to_original": identical, "message": "removed hook markers; restart serving process"}


def main() -> int:
    ap = argparse.ArgumentParser(description="Layer-15 subspace projection patcher (DeepSeek-V4.1-Flash-1214)")
    ap.add_argument("command", choices=["apply", "check", "restore", "verify-basis"])
    ap.add_argument("--model-py", type=Path, help="Path to official inference/model.py")
    ap.add_argument("--basis", type=Path, default=default_basis(), help="Path to subspace_L15_1214.pt")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    if args.command == "verify-basis":
        b = args.basis
        sha = sha256_bytes(b.read_bytes()) if b.is_file() else None
        print(json.dumps({"ok": sha == BASIS_SHA256, "path": str(b), "sha256": sha, "expected": BASIS_SHA256}, indent=2))
        return 0 if sha == BASIS_SHA256 else 1

    if not args.model_py:
        ap.error("--model-py is required")
    mp = args.model_py.resolve()
    if args.command == "apply":
        res = cmd_apply(mp, args.basis.resolve())
    elif args.command == "restore":
        res = cmd_restore(mp, args.force)
    else:
        t = mp.read_bytes().decode("utf-8")
        info = inspect_source(t)
        res = {"ok": True, "patched": info.get("already_patched", False), "anchorRecognized": info["ok"]}
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0 if res.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
