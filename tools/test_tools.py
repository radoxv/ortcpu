#!/usr/bin/env python3
"""Unit tests for tools/fetch_ort.py and tools/make_test_models.py."""

from __future__ import annotations

import hashlib
from pathlib import Path
import sys
import tarfile
import tempfile
import unittest
import zipfile

TOOLS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS_DIR))

import fetch_ort  # noqa: E402
import make_test_models  # noqa: E402


class FetchOrtTests(unittest.TestCase):
    def test_manifest_loads_and_pins_exact_version(self) -> None:
        manifest = fetch_ort.load_manifest(TOOLS_DIR / "ort-version.json")
        self.assertEqual(manifest["provider"], "microsoft/onnxruntime")
        self.assertEqual(manifest["version"], "1.32.0")
        self.assertEqual(manifest["api_version"], 32)
        self.assertIn("linux-x64", manifest["platforms"])
        self.assertIn("win-x64", manifest["platforms"])
        for plat in ("linux-x64", "win-x64"):
            self.assertEqual(len(manifest["platforms"][plat]["sha256"]), 64)

    def test_sha256_mismatch_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "fake.tgz"
            p.write_bytes(b"corrupted-archive")
            with self.assertRaises(SystemExit):
                fetch_ort.verify_archive_sha256(p, "0" * 64)

    def test_safe_extract_rejects_tar_path_traversal(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            archive = td_path / "evil.tgz"
            with tarfile.open(archive, "w:gz") as tf:
                payload = td_path / "x.txt"
                payload.write_bytes(b"hi")
                tf.add(payload, arcname="../escape.txt")
            with self.assertRaises(SystemExit):
                fetch_ort.safe_extract_tgz(archive, td_path / "out")

    def test_safe_extract_rejects_zip_path_traversal(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            archive = td_path / "evil.zip"
            with zipfile.ZipFile(archive, "w") as zf:
                zf.writestr("../escape.txt", b"hi")
            with self.assertRaises(SystemExit):
                fetch_ort.safe_extract_zip(archive, td_path / "out")

    def test_verify_only_detects_tampered_extracted_library(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            arc_dir = td_path / "archives"
            arc_dir.mkdir()
            arc_path = arc_dir / "fake-ort.tgz"
            with tarfile.open(arc_path, "w:gz") as tf:
                for rel, payload in (
                    ("fake-ort/lib/libonnxruntime.so.1.32.0", b"GOOD_LIB_BYTES"),
                    ("fake-ort/include/onnxruntime_c_api.h", b"GOOD_HDR_BYTES"),
                ):
                    p = td_path / Path(rel).name
                    p.write_bytes(payload)
                    tf.add(p, arcname=rel)
            arc_sha = fetch_ort.sha256_file(arc_path)
            manifest = {
                "schema_version": 1,
                "provider": "microsoft/onnxruntime",
                "version": "1.32.0",
                "api_version": 32,
                "platforms": {
                    "linux-x64": {
                        "asset": "fake-ort.tgz",
                        "url": "https://github.com/microsoft/onnxruntime/releases/download/v1.32.0/fake-ort.tgz",
                        "sha256": arc_sha,
                        "archive_type": "tgz",
                        "extracted_dir": "fake-ort",
                        "lib_relpath": "lib/libonnxruntime.so.1.32.0",
                        "header_relpath": "include/onnxruntime_c_api.h",
                        "verified_files": {
                            "lib/libonnxruntime.so.1.32.0": hashlib.sha256(b"GOOD_LIB_BYTES").hexdigest(),
                            "include/onnxruntime_c_api.h": hashlib.sha256(b"GOOD_HDR_BYTES").hexdigest(),
                        },
                    }
                },
            }
            lib_path = fetch_ort.ensure_platform(manifest, "linux-x64", td_path)
            self.assertEqual(lib_path.read_bytes(), b"GOOD_LIB_BYTES")
            # --verify-only passes when intact.
            fetch_ort.ensure_platform(manifest, "linux-x64", td_path, verify_only=True)
            # Tampering extracted library on disk fails --verify-only even if manifest exists!
            lib_path.write_bytes(b"TAMPERED_BYTES")
            with self.assertRaises(SystemExit):
                fetch_ort.ensure_platform(manifest, "linux-x64", td_path, verify_only=True)
            # Normal ensure_platform detects tamper and re-extracts authentic bytes from verified archive.
            lib_path2 = fetch_ort.ensure_platform(manifest, "linux-x64", td_path)
            self.assertEqual(lib_path2.read_bytes(), b"GOOD_LIB_BYTES")


class MakeTestModelsTests(unittest.TestCase):
    def test_deterministic_models_and_sha256_stability(self) -> None:
        m1 = make_test_models.build_all_models()
        m2 = make_test_models.build_all_models()
        self.assertEqual(m1, m2)
        self.assertEqual(
            hashlib.sha256(m1["affine_f64_1d.onnx"]).hexdigest(),
            "9f74ee33bc7ea2f680e670f4c4a74ba83fad2998421c5bca10c894e70d47e250",
        )
        self.assertEqual(
            hashlib.sha256(m1["affine_f32_static.onnx"]).hexdigest(),
            "ba5a4550334da3b15727b4546d0576e18c9c7ce79a54a61eb209f4f54be0eb7c",
        )
        self.assertEqual(
            hashlib.sha256(m1["affine_f64_dynamic.onnx"]).hexdigest(),
            "0051d0ca577f8f0ae543796d772f19e2bc7a45c5f8ca6ac8121db7f965f7721e",
        )

    def test_python_onnxruntime_cross_verification(self) -> None:
        try:
            import onnxruntime  # noqa: F401
        except ImportError:
            self.skipTest("python onnxruntime not installed in this environment")
        models = make_test_models.build_all_models()
        res = make_test_models.verify_with_python_ort(models)
        self.assertEqual(res["affine_f64_1d"]["y"], [9.0, -2.0])
        self.assertEqual(res["affine_f64_1d"]["dtype"], "float64")
        self.assertEqual(res["affine_f32_static"]["input_type"], "tensor(float)")


if __name__ == "__main__":
    unittest.main()
