#!/usr/bin/env python3
"""Fail-closed SHA-256 verified fetcher/extractor for pinned ONNX Runtime CPU archives.

Zero unverified downloads: every archive URL and lowercase SHA-256 digest is read from
tools/ort-version.json, verified before extraction, and extracted safely under .build/ort/
(gitignored; never commit native binaries).
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import re
import shutil
import stat
import sys
import tarfile
import tempfile
import urllib.error
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = ROOT / "tools" / "ort-version.json"
DEFAULT_DEST = ROOT / ".build" / "ort"
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
ALLOWED_URL_PREFIX = "https://github.com/microsoft/onnxruntime/releases/download/"
VERIFIED_MANIFEST_NAME = ".ortcpu-verified-manifest.json"


def detect_platform_key() -> str:
    sys_name = platform.system().lower()
    machine = platform.machine().lower()
    if sys_name == "linux" and machine in ("x86_64", "amd64"):
        return "linux-x64"
    if sys_name == "windows" and machine in ("amd64", "x86_64"):
        return "win-x64"
    raise SystemExit(
        f"Unsupported platform for pinned ONNX Runtime CPU binary: {sys_name}/{machine} "
        "(supported: linux-x64, win-x64)"
    )


def load_manifest(path: Path) -> dict:
    if not path.is_file():
        raise SystemExit(f"Missing ORT version manifest: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema_version") != 1:
        raise SystemExit(f"Unsupported ORT manifest schema_version: {data.get('schema_version')!r}")
    if not isinstance(data.get("api_version"), int) or data["api_version"] <= 0:
        raise SystemExit("Invalid api_version in ORT manifest")
    platforms = data.get("platforms")
    if not isinstance(platforms, dict) or not platforms:
        raise SystemExit("Missing platforms map in ORT manifest")
    for key, entry in platforms.items():
        url = str(entry.get("url", ""))
        sha = str(entry.get("sha256", "")).lower()
        if not url.startswith(ALLOWED_URL_PREFIX):
            raise SystemExit(f"Untrusted URL for {key}: {url!r}")
        if not SHA256_RE.fullmatch(sha):
            raise SystemExit(f"Invalid SHA-256 pin for {key}: {sha!r}")
        vfiles = entry.get("verified_files")
        if not isinstance(vfiles, dict) or not vfiles:
            raise SystemExit(f"Missing verified_files SHA-256 map for {key}")
        for rel, fsha in vfiles.items():
            if not SHA256_RE.fullmatch(str(fsha).lower()):
                raise SystemExit(f"Invalid verified_files SHA-256 pin for {key}:{rel}: {fsha!r}")
        for req_rel in (entry.get("lib_relpath"), entry.get("header_relpath")):
            if req_rel not in vfiles:
                raise SystemExit(f"Missing required verified_files pin {req_rel!r} for {key}")
    return data


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def verify_archive_sha256(archive_path: Path, expected_sha: str) -> None:
    actual = sha256_file(archive_path)
    if actual != expected_sha.lower():
        raise SystemExit(
            f"SHA-256 mismatch for {archive_path.name}: got {actual}, expected {expected_sha.lower()}"
        )


def read_verified_archive_bytes(url: str, dest_archive: Path, expected_sha: str) -> bytes:
    """Return immutable archive bytes proven to match expected_sha (0-TOCTOU)."""
    expected = expected_sha.lower()
    dest_archive.parent.mkdir(parents=True, exist_ok=True)
    if dest_archive.is_file():
        cached = dest_archive.read_bytes()
        if hashlib.sha256(cached).hexdigest() == expected:
            return cached
        dest_archive.unlink()

    with tempfile.NamedTemporaryFile(dir=dest_archive.parent, prefix=".ort-dl-", delete=False) as tf:
        tmp_path = Path(tf.name)
    moved = False
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "radoxv-ortcpu-fetch/0.1.0"})
        buf = bytearray()
        h = hashlib.sha256()
        with urllib.request.urlopen(req, timeout=180) as resp, tmp_path.open("wb") as out:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                h.update(chunk)
                out.write(chunk)
                buf.extend(chunk)
        actual = h.hexdigest()
        if actual != expected:
            raise SystemExit(
                f"SHA-256 mismatch downloading {url}: got {actual}, expected {expected}"
            )
        tmp_path.replace(dest_archive)
        moved = True
        return bytes(buf)
    finally:
        if not moved:
            tmp_path.unlink(missing_ok=True)


def _check_member_relpath(raw: str) -> Path:
    if not raw or raw.startswith(("/", "\\")) or ":" in raw:
        raise SystemExit(f"Refusing unsafe archive member path: {raw!r}")
    p = Path(raw)
    if ".." in p.parts:
        raise SystemExit(f"Refusing path-traversal archive member: {raw!r}")
    return p


def safe_extract_tgz_bytes(archive_bytes: bytes, dest_dir: Path) -> None:
    dest_resolved = dest_dir.resolve()
    with tarfile.open(fileobj=io.BytesIO(archive_bytes), mode="r:gz") as tf:
        for member in tf.getmembers():
            rel = _check_member_relpath(member.name)
            target = (dest_resolved / rel).resolve()
            if target != dest_resolved and dest_resolved not in target.parents:
                raise SystemExit(f"Refusing escaping tar member: {member.name!r}")
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
            elif member.isreg():
                target.parent.mkdir(parents=True, exist_ok=True)
                src = tf.extractfile(member)
                if src is None:
                    raise SystemExit(f"Unreadable tar member: {member.name!r}")
                with src, target.open("wb") as out:
                    shutil.copyfileobj(src, out)
                perm = member.mode & 0o755
                if perm:
                    os.chmod(target, perm)
            elif member.issym():
                link_target = member.linkname
                if link_target.startswith(("/", "\\")) or ".." in Path(link_target).parts:
                    raise SystemExit(f"Refusing unsafe symlink in tar: {member.name!r} -> {link_target!r}")
                resolved_link = (target.parent / link_target).resolve()
                if dest_resolved not in resolved_link.parents:
                    raise SystemExit(f"Refusing escaping symlink in tar: {member.name!r} -> {link_target!r}")
                target.parent.mkdir(parents=True, exist_ok=True)
                if target.is_symlink() or target.exists():
                    target.unlink()
                target.symlink_to(link_target)
            else:
                raise SystemExit(f"Refusing unsupported tar member type: {member.name!r}")


def safe_extract_tgz(archive: Path, dest_dir: Path) -> None:
    safe_extract_tgz_bytes(archive.read_bytes(), dest_dir)


def safe_extract_zip_bytes(archive_bytes: bytes, dest_dir: Path) -> None:
    dest_resolved = dest_dir.resolve()
    with zipfile.ZipFile(io.BytesIO(archive_bytes), "r") as zf:
        for info in zf.infolist():
            rel = _check_member_relpath(info.filename)
            unix_mode = info.external_attr >> 16
            if stat.S_ISLNK(unix_mode):
                raise SystemExit(f"Refusing symlink member in zip: {info.filename!r}")
            target = (dest_resolved / rel).resolve()
            if target != dest_resolved and dest_resolved not in target.parents:
                raise SystemExit(f"Refusing escaping zip member: {info.filename!r}")
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info, "r") as src, target.open("wb") as out:
                    shutil.copyfileobj(src, out)


def safe_extract_zip(archive: Path, dest_dir: Path) -> None:
    safe_extract_zip_bytes(archive.read_bytes(), dest_dir)


@contextmanager
def cache_lock(dest_root: Path):
    dest_root.mkdir(parents=True, exist_ok=True)
    lock_path = dest_root / ".ortcpu-fetch.lock"
    fh = lock_path.open("a+b")
    locked_win = False
    try:
        if sys.platform == "win32":
            import msvcrt  # type: ignore

            fh.seek(0, os.SEEK_END)
            if fh.tell() == 0:
                fh.write(b"\x00")
                fh.flush()
            fh.seek(0)
            msvcrt.locking(fh.fileno(), msvcrt.LK_LOCK, 1)
            locked_win = True
        else:
            import fcntl  # type: ignore

            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        yield
    finally:
        if locked_win:
            import msvcrt  # type: ignore

            fh.seek(0)
            msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
        elif sys.platform != "win32":
            import fcntl  # type: ignore

            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        fh.close()


def _verify_extracted_against_pins(extracted_dir: Path, verified_files: dict[str, str]) -> bool:
    """Authenticate every pinned extracted file directly against committed tools/ort-version.json."""
    for rel, expected_sha in verified_files.items():
        p = extracted_dir / rel
        if not p.is_file():
            return False
        if sha256_file(p) != expected_sha.lower():
            return False
    return True


def _assert_extracted_pins(extracted_dir: Path, verified_files: dict[str, str]) -> None:
    for rel, expected_sha in verified_files.items():
        p = extracted_dir / rel
        if not p.is_file():
            raise SystemExit(f"Missing required extracted file: {p}")
        actual = sha256_file(p)
        if actual != expected_sha.lower():
            raise SystemExit(
                f"Extracted file SHA-256 mismatch for {rel}: got {actual}, expected {expected_sha.lower()}"
            )


def ensure_platform(manifest: dict, platform_key: str, dest_root: Path, verify_only: bool = False) -> Path:
    platforms = manifest["platforms"]
    if platform_key not in platforms:
        raise SystemExit(f"Platform {platform_key!r} not declared in manifest")
    entry = platforms[platform_key]
    expected_sha = str(entry["sha256"]).lower()
    verified_files: dict[str, str] = entry["verified_files"]
    extracted_dir = dest_root / entry["extracted_dir"]
    lib_path = extracted_dir / entry["lib_relpath"]
    archive_path = dest_root / "archives" / entry["asset"]

    with cache_lock(dest_root):
        if verify_only:
            if not archive_path.is_file():
                raise SystemExit(f"Missing cached archive for --verify-only: {archive_path}")
            verify_archive_sha256(archive_path, expected_sha)
            _assert_extracted_pins(extracted_dir, verified_files)
            return lib_path

        # Authoritative check against committed SHA-256 member pins (no mutable adjacent metadata trusted!).
        if _verify_extracted_against_pins(extracted_dir, verified_files):
            return lib_path

        archive_bytes = read_verified_archive_bytes(entry["url"], archive_path, expected_sha)

        stage_dir = dest_root / f".stage-{platform_key}-{os.getpid()}"
        if stage_dir.exists():
            shutil.rmtree(stage_dir)
        stage_dir.mkdir(parents=True, exist_ok=True)
        try:
            if entry["archive_type"] == "tgz":
                safe_extract_tgz_bytes(archive_bytes, stage_dir)
            elif entry["archive_type"] == "zip":
                safe_extract_zip_bytes(archive_bytes, stage_dir)
            else:
                raise SystemExit(f"Unsupported archive_type: {entry['archive_type']!r}")
            staged_root = stage_dir / entry["extracted_dir"]
            _assert_extracted_pins(staged_root, verified_files)
            if extracted_dir.exists():
                shutil.rmtree(extracted_dir)
            shutil.move(str(staged_root), str(extracted_dir))
        finally:
            if stage_dir.exists():
                shutil.rmtree(stage_dir)

        return lib_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--dest", type=Path, default=DEFAULT_DEST)
    parser.add_argument("--platform", default="auto", choices=("auto", "linux-x64", "win-x64"))
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--print-lib-path", action="store_true")
    parser.add_argument("--print-include-dir", action="store_true")
    args = parser.parse_args()

    manifest = load_manifest(args.manifest.resolve())
    plat = detect_platform_key() if args.platform == "auto" else args.platform
    lib_path = ensure_platform(manifest, plat, args.dest.resolve(), verify_only=args.verify_only)
    if args.print_lib_path:
        print(lib_path.resolve())
    elif args.print_include_dir:
        entry = manifest["platforms"][plat]
        inc = (args.dest.resolve() / entry["extracted_dir"] / entry["header_relpath"]).parent
        print(inc.resolve())
    else:
        print(
            json.dumps(
                {
                    "provider": manifest["provider"],
                    "version": manifest["version"],
                    "api_version": manifest["api_version"],
                    "platform": plat,
                    "lib_path": str(lib_path.resolve()),
                    "sha256": manifest["platforms"][plat]["sha256"],
                },
                indent=2,
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
