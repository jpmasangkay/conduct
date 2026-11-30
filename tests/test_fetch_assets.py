"""Unit tests for Phase 0 safe asset downloader (`scripts/fetch_assets.py`)."""

from __future__ import annotations

import hashlib
import io
from pathlib import Path
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import fetch_assets  # noqa: E402


class FakeHTTPResponse:
    """Deterministic in-memory HTTP response stub."""

    def __init__(
        self,
        payload: bytes,
        *,
        status: int = 200,
        final_url: str = fetch_assets.SOUNDFONT_URL,
        content_length: str | None = None,
    ) -> None:
        self._stream = io.BytesIO(payload)
        self.status = status
        self._final_url = final_url
        self.headers: dict[str, str] = {}
        if content_length is not None:
            self.headers["Content-Length"] = content_length
        else:
            self.headers["Content-Length"] = str(len(payload))

    def read(self, size: int = -1) -> bytes:
        return self._stream.read(size)

    def getcode(self) -> int:
        return self.status

    def geturl(self) -> str:
        return self._final_url

    def __enter__(self) -> "FakeHTTPResponse":
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        return False


class FakeOpener:
    def __init__(self, response: FakeHTTPResponse) -> None:
        self.response = response
        self.calls: int = 0

    def open(self, request, timeout: float = 30.0) -> FakeHTTPResponse:
        self.calls += 1
        return self.response


class FetchAssetsSafetyTests(unittest.TestCase):
    def test_pinned_urls_and_scheme_enforcement(self) -> None:
        sf2_url = fetch_assets.parse_https_url(
            fetch_assets.SOUNDFONT_URL, require_exact_source=True
        )
        self.assertEqual(sf2_url.host, "github.com")

        with self.assertRaises(fetch_assets.AssetSafetyError):
            fetch_assets.parse_https_url(
                "http://github.com/mrbumpy409/GeneralUser-GS/raw/main/GeneralUser-GS.sf2",
                require_exact_source=False,
            )

        with self.assertRaises(fetch_assets.AssetSafetyError):
            fetch_assets.parse_https_url(
                "https://evil.example.com/GeneralUser-GS.sf2",
                require_exact_source=False,
            )

        with self.assertRaises(fetch_assets.AssetSafetyError):
            fetch_assets.parse_https_url(
                "https://github.com/someone/other/installer.exe",
                require_exact_source=False,
            )

    def test_sf2_magic_bytes_validation(self) -> None:
        valid_header = b"RIFF" + (1000).to_bytes(4, "little") + b"sfbk" + b"LIST"
        fetch_assets.parse_sf2_header(valid_header)

        wave_header = b"RIFF" + (1000).to_bytes(4, "little") + b"WAVE" + b"fmt "
        with self.assertRaises(fetch_assets.AssetSafetyError):
            fetch_assets.parse_sf2_header(wave_header)

        with self.assertRaises(fetch_assets.AssetSafetyError):
            fetch_assets.parse_sf2_header(b"RIFFshort")

    def test_task_header_rejects_html_xml_and_accepts_zip_bundle(self) -> None:
        valid_task_header = b"PK\x03\x04" + b"\x14\x00\x00\x00\x00\x00" + b"model.tflite"
        fetch_assets.parse_task_header(valid_task_header)

        aligned_task_header = (
            b"\x00\x00PK\x03\x04" + b"\x14\x00\x00\x00\x00\x00" + b"model.tflite"
        )
        fetch_assets.parse_task_header(aligned_task_header)

        for bad_payload in (
            b"<!DOCTYPE html><html><body>Not Found</body></html>",
            b"   <?xml version='1.0'?><Error><Code>AccessDenied</Code></Error>",
            b"<html>403 Forbidden</html>",
            b"plain ascii error message without binary archive header",
        ):
            with self.assertRaises(fetch_assets.AssetSafetyError):
                fetch_assets.parse_task_header(bad_payload)

    def test_download_verify_atomic_move_and_idempotent_skip(self) -> None:
        spec = fetch_assets.AssetSpec(
            filename="GeneralUser-GS.sf2",
            url=fetch_assets.parse_https_url(
                fetch_assets.SOUNDFONT_URL, require_exact_source=True
            ),
            kind="sf2",
            min_bytes=64,
            max_bytes=4096,
        )
        payload = b"RIFF" + (120).to_bytes(4, "little") + b"sfbk" + (b"\x00" * 116)
        expected_sha256 = hashlib.sha256(payload).hexdigest()

        with tempfile.TemporaryDirectory() as tmp:
            assets_dir = Path(tmp)
            fake_opener = FakeOpener(FakeHTTPResponse(payload))

            # 1. Dry-run writes nothing
            dry_res = fetch_assets.ensure_asset(
                spec,
                assets_dir,
                dry_run=True,
                opener_factory=lambda: fake_opener,  # type: ignore[return-value]
            )
            self.assertEqual(dry_res.status, "dry-run")
            self.assertEqual(fake_opener.calls, 0)
            self.assertFalse((assets_dir / spec.filename).exists())

            # 2. First download stages via .part and moves atomically
            dl_res = fetch_assets.ensure_asset(
                spec,
                assets_dir,
                opener_factory=lambda: fake_opener,  # type: ignore[return-value]
            )
            self.assertEqual(dl_res.status, "downloaded")
            self.assertEqual(dl_res.size_bytes, len(payload))
            self.assertEqual(dl_res.sha256_hex, expected_sha256)
            self.assertEqual(fake_opener.calls, 1)
            self.assertTrue((assets_dir / spec.filename).is_file())
            self.assertFalse((assets_dir / f"{spec.filename}.part").exists())

            # 3. Second run skips network and still validates + returns SHA-256
            cached_res = fetch_assets.ensure_asset(
                spec,
                assets_dir,
                opener_factory=lambda: fake_opener,  # type: ignore[return-value]
            )
            self.assertEqual(cached_res.status, "cached")
            self.assertEqual(cached_res.sha256_hex, expected_sha256)
            self.assertEqual(fake_opener.calls, 1)

    def test_rejected_payload_cleans_up_part_file(self) -> None:
        spec = fetch_assets.AssetSpec(
            filename="hand_landmarker.task",
            url=fetch_assets.parse_https_url(
                fetch_assets.HAND_LANDMARKER_URL, require_exact_source=True
            ),
            kind="task",
            min_bytes=32,
            max_bytes=4096,
        )
        html_payload = b"<!DOCTYPE html><html><body>502 Bad Gateway Error Page</body></html>"

        with tempfile.TemporaryDirectory() as tmp:
            assets_dir = Path(tmp)
            fake_opener = FakeOpener(
                FakeHTTPResponse(
                    html_payload,
                    final_url=fetch_assets.HAND_LANDMARKER_URL,
                )
            )
            with self.assertRaises(fetch_assets.AssetSafetyError):
                fetch_assets.ensure_asset(
                    spec,
                    assets_dir,
                    opener_factory=lambda: fake_opener,  # type: ignore[return-value]
                )
            self.assertFalse((assets_dir / spec.filename).exists())
            self.assertFalse((assets_dir / f"{spec.filename}.part").exists())


if __name__ == "__main__":
    unittest.main()
