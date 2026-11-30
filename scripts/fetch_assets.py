#!/usr/bin/env python3
"""Safe, idempotent asset downloader for Gesture Synth (Phase 0).

Uses only the Python standard library and enforces strict download safety:
  - Downloads ONLY from the two verified official HTTPS URLs.
  - Enforces TLS 1.2+ certificate & hostname verification; blocks non-HTTPS schemes
    and untrusted redirect hosts by construction.
  - Streams to a temporary `.part` file with bounded chunk loops, `fsync`, HTTP 200
    check, size bounds, and magic-byte header parsing before atomic move.
  - Sets non-executable `0644` permissions and prints SHA-256 digests.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import ssl
import stat
import sys
import time
from typing import Callable, Literal
import urllib.error
import urllib.parse
import urllib.request

# Explicit upper bounds (TigerStyle / NASA Power of 10)
CHUNK_SIZE_BYTES: int = 64 * 1024
HEADER_INSPECT_BYTES: int = 512
MAX_ASSET_BYTES: int = 128 * 1024 * 1024  # 128 MiB hard ceiling per file
MAX_STREAM_CHUNKS: int = (MAX_ASSET_BYTES // CHUNK_SIZE_BYTES) + 2
MAX_REDIRECTS: int = 5
MAX_DOWNLOAD_ATTEMPTS: int = 3
REQUEST_TIMEOUT_SECONDS: float = 30.0
RETRY_BASE_DELAY_SECONDS: float = 1.0

MIN_SF2_BYTES: int = 20 * 1024 * 1024   # >= 20 MiB
MIN_TASK_BYTES: int = 5 * 1024 * 1024   # >= 5 MiB

SOUNDFONT_URL: str = (
    "https://github.com/mrbumpy409/GeneralUser-GS/raw/main/GeneralUser-GS.sf2"
)
HAND_LANDMARKER_URL: str = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)

EXACT_ALLOWED_SOURCE_URLS: frozenset[str] = frozenset(
    {SOUNDFONT_URL, HAND_LANDMARKER_URL}
)

ALLOWED_HTTPS_HOSTS: frozenset[str] = frozenset(
    {
        "github.com",
        "raw.githubusercontent.com",
        "objects.githubusercontent.com",
        "media.githubusercontent.com",
        "release-assets.githubusercontent.com",
        "storage.googleapis.com",
    }
)

FORBIDDEN_URL_SUFFIXES: tuple[str, ...] = (
    ".exe",
    ".msi",
    ".bat",
    ".cmd",
    ".ps1",
    ".sh",
    ".zip",
)

AssetKind = Literal["sf2", "task"]
AssetStatus = Literal["cached", "downloaded", "dry-run"]


class AssetSafetyError(RuntimeError):
    """Raised when any URL, transport, size, or file-header safety gate fails."""


@dataclass(frozen=True)
class VerifiedHttpsUrl:
    raw: str
    host: str


@dataclass(frozen=True)
class AssetSpec:
    filename: str
    url: VerifiedHttpsUrl
    kind: AssetKind
    min_bytes: int
    max_bytes: int


@dataclass(frozen=True)
class VerifiedAsset:
    filename: str
    path: Path
    size_bytes: int
    sha256_hex: str
    status: AssetStatus


def parse_https_url(
    raw_url: str, *, require_exact_source: bool
) -> VerifiedHttpsUrl:
    """Parse and refine an external URL string into a `VerifiedHttpsUrl`."""
    if not isinstance(raw_url, str) or not raw_url:
        raise AssetSafetyError("URL must be a non-empty string.")

    if require_exact_source and raw_url not in EXACT_ALLOWED_SOURCE_URLS:
        raise AssetSafetyError(f"URL is not in the pinned source allowlist: {raw_url!r}")

    parsed = urllib.parse.urlsplit(raw_url)
    if parsed.scheme != "https":
        raise AssetSafetyError(
            f"Refusing non-HTTPS URL scheme {parsed.scheme!r} for {raw_url!r}"
        )

    host = (parsed.hostname or "").lower()
    if host not in ALLOWED_HTTPS_HOSTS:
        raise AssetSafetyError(
            f"Refusing untrusted HTTPS host {host!r} in URL {raw_url!r}"
        )

    lower_path = parsed.path.lower()
    if lower_path.endswith(FORBIDDEN_URL_SUFFIXES):
        raise AssetSafetyError(
            f"Refusing forbidden installer/archive URL path: {parsed.path!r}"
        )

    assert parsed.scheme == "https"
    assert host in ALLOWED_HTTPS_HOSTS
    return VerifiedHttpsUrl(raw=raw_url, host=host)


def parse_sf2_header(header: bytes) -> None:
    """Verify RIFF SoundFont 2 (`RIFF....sfbk`) magic bytes."""
    if len(header) < 12:
        raise AssetSafetyError(
            f"SoundFont header too short ({len(header)} bytes; expected >= 12)."
        )
    if header[0:4] != b"RIFF" or header[8:12] != b"sfbk":
        raise AssetSafetyError(
            "Invalid SoundFont magic bytes: expected 'RIFF' at offset 0 and "
            f"'sfbk' at offset 8, got {header[0:4]!r} / {header[8:12]!r}."
        )


def parse_task_header(header: bytes) -> None:
    """Verify MediaPipe `.task` binary archive header and reject HTML/XML payloads."""
    if len(header) < 16:
        raise AssetSafetyError(
            f"MediaPipe .task header too short ({len(header)} bytes; expected >= 16)."
        )

    stripped = header.lstrip(b"\xef\xbb\xbf\x00 \t\r\n")
    lower_window = header[:HEADER_INSPECT_BYTES].lower()
    html_xml_markers = (b"<!doctype", b"<html", b"<?xml", b"<error", b"<head", b"<body")
    if stripped.startswith(b"<") or any(m in lower_window for m in html_xml_markers):
        raise AssetSafetyError(
            "Invalid .task payload: detected HTML/XML text instead of binary model archive."
        )

    # MediaPipe .task bundles are uncompressed ZIP archives whose first PK\x03\x04
    # local header may be preceded by NUL alignment bytes (e.g. b'\x00\x00PK\x03\x04')
    # so embedded TFLite tensors are mmap-aligned.
    unpadded = header[:64].lstrip(b"\x00")
    if not unpadded.startswith(b"PK\x03\x04"):
        raise AssetSafetyError(
            "Invalid .task magic bytes: expected ZIP archive signature b'PK\\x03\\x04' "
            f"(with optional leading NUL alignment), got {header[0:8]!r}."
        )


def validate_asset_bytes(spec: AssetSpec, size_bytes: int, header: bytes) -> None:
    """Validate both size bounds and format-specific magic bytes."""
    assert spec.min_bytes > 0
    assert spec.min_bytes <= spec.max_bytes <= MAX_ASSET_BYTES

    if size_bytes < spec.min_bytes:
        raise AssetSafetyError(
            f"{spec.filename} is too small ({size_bytes:,} bytes; "
            f"minimum required is {spec.min_bytes:,} bytes)."
        )
    if size_bytes > spec.max_bytes:
        raise AssetSafetyError(
            f"{spec.filename} exceeds maximum safety bound ({size_bytes:,} bytes > "
            f"{spec.max_bytes:,} bytes)."
        )

    if spec.kind == "sf2":
        parse_sf2_header(header)
    elif spec.kind == "task":
        parse_task_header(header)
    else:
        raise AssertionError(f"Unreachable asset kind: {spec.kind!r}")


class SafeHTTPSRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Redirect handler enforcing HTTPS-only, trusted hosts, and a strict hop bound."""

    def __init__(self, max_redirects: int = MAX_REDIRECTS) -> None:
        super().__init__()
        assert 0 < max_redirects <= 10
        self._max_redirects = max_redirects
        self._redirect_count = 0

    def redirect_request(
        self, req, fp, code, msg, headers, newurl
    ):  # type: ignore[override]
        self._redirect_count += 1
        if self._redirect_count > self._max_redirects:
            raise AssetSafetyError(
                f"Exceeded maximum redirect limit ({self._max_redirects}) fetching {req.full_url!r}."
            )

        resolved_url = urllib.parse.urljoin(req.full_url, newurl)
        verified = parse_https_url(resolved_url, require_exact_source=False)
        return super().redirect_request(req, fp, code, msg, headers, verified.raw)


def build_https_only_opener() -> urllib.request.OpenerDirector:
    """Build an OpenerDirector capable ONLY of verified TLS 1.2+ HTTPS requests."""
    ssl_ctx = ssl.create_default_context()
    ssl_ctx.check_hostname = True
    ssl_ctx.verify_mode = ssl.CERT_REQUIRED
    ssl_ctx.minimum_version = ssl.TLSVersion.TLSv1_2

    opener = urllib.request.OpenerDirector()
    opener.add_handler(urllib.request.HTTPSHandler(context=ssl_ctx))
    opener.add_handler(SafeHTTPSRedirectHandler(max_redirects=MAX_REDIRECTS))
    opener.add_handler(urllib.request.HTTPDefaultErrorHandler())
    opener.add_handler(urllib.request.HTTPErrorProcessor())
    opener.add_handler(urllib.request.UnknownHandler())
    return opener


def inspect_existing_file(path: Path, spec: AssetSpec) -> tuple[int, str]:
    """Stream an existing file with bounded chunks, validating header/size and hashing."""
    if path.is_symlink():
        raise AssetSafetyError(f"Refusing to trust symlinked asset path: {path}")

    hasher = hashlib.sha256()
    header_buf = bytearray()
    total_bytes = 0
    reached_eof = False

    with path.open("rb") as f:
        for _ in range(MAX_STREAM_CHUNKS):
            chunk = f.read(CHUNK_SIZE_BYTES)
            if not chunk:
                reached_eof = True
                break
            total_bytes += len(chunk)
            if total_bytes > spec.max_bytes:
                raise AssetSafetyError(
                    f"Existing file {path} exceeds maximum allowed size ({spec.max_bytes:,} bytes)."
                )
            if len(header_buf) < HEADER_INSPECT_BYTES:
                needed = HEADER_INSPECT_BYTES - len(header_buf)
                header_buf.extend(chunk[:needed])
            hasher.update(chunk)

    if not reached_eof:
        raise AssetSafetyError(
            f"Existing file {path} exceeded bounded chunk count ({MAX_STREAM_CHUNKS})."
        )

    validate_asset_bytes(spec, total_bytes, bytes(header_buf))
    return total_bytes, hasher.hexdigest()


def set_non_executable_0644(path: Path) -> None:
    """Set 0644 permissions and verify no execute bits remain on POSIX."""
    os.chmod(path, 0o644)
    if os.name != "nt":
        mode = stat.S_IMODE(path.stat().st_mode)
        assert (mode & 0o111) == 0, f"Execute bit unexpectedly set on {path}: {oct(mode)}"


def safe_unlink(path: Path) -> None:
    """Remove a file if present, clearing Windows read-only attribute if needed."""
    try:
        if path.exists() or path.is_symlink():
            if os.name == "nt" and not path.is_symlink():
                os.chmod(path, stat.S_IWRITE | stat.S_IREAD)
            path.unlink()
    except OSError:
        pass


def download_once_to_part(
    spec: AssetSpec,
    part_path: Path,
    opener_factory: Callable[[], urllib.request.OpenerDirector],
) -> tuple[int, str]:
    """Download `spec` into `part_path`, fsync, validate size + magic bytes, return (size, sha256)."""
    if part_path.is_symlink():
        raise AssetSafetyError(f"Refusing symlinked temporary path: {part_path}")

    opener = opener_factory()
    request = urllib.request.Request(
        spec.url.raw,
        headers={"User-Agent": "gesture-synth-fetch-assets/0.1"},
        method="GET",
    )

    hasher = hashlib.sha256()
    header_buf = bytearray()
    bytes_written = 0
    reached_eof = False

    with opener.open(request, timeout=REQUEST_TIMEOUT_SECONDS) as resp:
        status = getattr(resp, "status", None) or resp.getcode()
        if status != 200:
            raise AssetSafetyError(
                f"Expected HTTP 200 for {spec.filename}, received HTTP {status}."
            )

        final_url = resp.geturl()
        parse_https_url(final_url, require_exact_source=False)

        content_length_raw = resp.headers.get("Content-Length") if resp.headers else None
        expected_length: int | None = None
        if content_length_raw is not None:
            try:
                expected_length = int(content_length_raw.strip())
            except ValueError as exc:
                raise AssetSafetyError(
                    f"Malformed Content-Length header {content_length_raw!r} for {spec.filename}."
                ) from exc
            if expected_length < spec.min_bytes or expected_length > spec.max_bytes:
                raise AssetSafetyError(
                    f"Content-Length {expected_length:,} out of bounds "
                    f"[{spec.min_bytes:,}, {spec.max_bytes:,}] for {spec.filename}."
                )

        with part_path.open("wb") as part_file:
            for _ in range(MAX_STREAM_CHUNKS):
                chunk = resp.read(CHUNK_SIZE_BYTES)
                if not chunk:
                    reached_eof = True
                    break
                bytes_written += len(chunk)
                if bytes_written > spec.max_bytes:
                    raise AssetSafetyError(
                        f"Download for {spec.filename} exceeded maximum cap "
                        f"({spec.max_bytes:,} bytes)."
                    )
                if len(header_buf) < HEADER_INSPECT_BYTES:
                    needed = HEADER_INSPECT_BYTES - len(header_buf)
                    header_buf.extend(chunk[:needed])
                part_file.write(chunk)
                hasher.update(chunk)

            if not reached_eof:
                raise AssetSafetyError(
                    f"Stream exceeded bounded chunk limit ({MAX_STREAM_CHUNKS}) for {spec.filename}."
                )

            part_file.flush()
            os.fsync(part_file.fileno())

        if expected_length is not None and bytes_written != expected_length:
            raise AssetSafetyError(
                f"Truncated transfer for {spec.filename}: received {bytes_written:,} "
                f"of {expected_length:,} bytes."
            )

    validate_asset_bytes(spec, bytes_written, bytes(header_buf))
    return bytes_written, hasher.hexdigest()


def ensure_asset(
    spec: AssetSpec,
    assets_dir: Path,
    *,
    force: bool = False,
    dry_run: bool = False,
    opener_factory: Callable[[], urllib.request.OpenerDirector] = build_https_only_opener,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> VerifiedAsset:
    """Ensure a single asset exists in `assets_dir` and passes all safety checks."""
    dest_path = assets_dir / spec.filename
    part_path = assets_dir / f"{spec.filename}.part"
    assert dest_path != part_path

    if dest_path.is_symlink():
        raise AssetSafetyError(f"Refusing symlinked destination path: {dest_path}")

    if not force and dest_path.is_file():
        try:
            size_bytes, sha256_hex = inspect_existing_file(dest_path, spec)
            if not dry_run:
                set_non_executable_0644(dest_path)
            return VerifiedAsset(
                filename=spec.filename,
                path=dest_path,
                size_bytes=size_bytes,
                sha256_hex=sha256_hex,
                status="cached",
            )
        except AssetSafetyError as exc:
            print(
                f"[WARN] Existing {dest_path} failed validation ({exc}); will re-fetch.",
                file=sys.stderr,
            )

    if dry_run:
        return VerifiedAsset(
            filename=spec.filename,
            path=dest_path,
            size_bytes=0,
            sha256_hex="(dry-run: download skipped)",
            status="dry-run",
        )

    assets_dir.mkdir(parents=True, exist_ok=True)
    safe_unlink(part_path)

    last_transient_error: Exception | None = None
    size_bytes = 0
    sha256_hex = ""

    for attempt in range(1, MAX_DOWNLOAD_ATTEMPTS + 1):
        try:
            print(
                f"[FETCH] {spec.filename} <- {spec.url.raw} (attempt {attempt}/{MAX_DOWNLOAD_ATTEMPTS})"
            )
            size_bytes, sha256_hex = download_once_to_part(
                spec=spec,
                part_path=part_path,
                opener_factory=opener_factory,
            )
            set_non_executable_0644(part_path)

            if os.name == "nt" and dest_path.exists():
                os.chmod(dest_path, stat.S_IWRITE | stat.S_IREAD)

            part_path.replace(dest_path)
            assert dest_path.is_file(), "Destination file must exist after atomic replace"
            assert not part_path.exists(), "Temporary .part file must not remain after replace"
            return VerifiedAsset(
                filename=spec.filename,
                path=dest_path,
                size_bytes=size_bytes,
                sha256_hex=sha256_hex,
                status="downloaded",
            )
        except urllib.error.HTTPError as exc:
            safe_unlink(part_path)
            if exc.code in (429, 500, 502, 503, 504) and attempt < MAX_DOWNLOAD_ATTEMPTS:
                last_transient_error = exc
                delay = RETRY_BASE_DELAY_SECONDS * (2 ** (attempt - 1))
                print(
                    f"[RETRY] Transient HTTP {exc.code} for {spec.filename}; retrying in {delay:.1f}s...",
                    file=sys.stderr,
                )
                sleep_fn(delay)
                continue
            raise AssetSafetyError(
                f"HTTP {exc.code} failure fetching {spec.filename}: {exc.reason}"
            ) from exc
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            safe_unlink(part_path)
            if isinstance(getattr(exc, "reason", None), ssl.SSLError):
                raise AssetSafetyError(
                    f"TLS certificate verification failed for {spec.filename}: {exc}"
                ) from exc
            if attempt < MAX_DOWNLOAD_ATTEMPTS:
                last_transient_error = exc
                delay = RETRY_BASE_DELAY_SECONDS * (2 ** (attempt - 1))
                print(
                    f"[RETRY] Network error fetching {spec.filename} ({exc}); retrying in {delay:.1f}s...",
                    file=sys.stderr,
                )
                sleep_fn(delay)
                continue
            raise AssetSafetyError(
                f"Network failure fetching {spec.filename} after {MAX_DOWNLOAD_ATTEMPTS} attempts: {exc}"
            ) from exc
        except Exception:
            safe_unlink(part_path)
            raise

    raise AssetSafetyError(
        f"Exhausted {MAX_DOWNLOAD_ATTEMPTS} attempts for {spec.filename}: {last_transient_error}"
    )


def default_asset_specs() -> tuple[AssetSpec, AssetSpec]:
    """Return the two pinned, verified asset specifications."""
    return (
        AssetSpec(
            filename="GeneralUser-GS.sf2",
            url=parse_https_url(SOUNDFONT_URL, require_exact_source=True),
            kind="sf2",
            min_bytes=MIN_SF2_BYTES,
            max_bytes=MAX_ASSET_BYTES,
        ),
        AssetSpec(
            filename="hand_landmarker.task",
            url=parse_https_url(HAND_LANDMARKER_URL, require_exact_source=True),
            kind="task",
            min_bytes=MIN_TASK_BYTES,
            max_bytes=MAX_ASSET_BYTES,
        ),
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Safely download and verify SoundFont (.sf2) and MediaPipe (.task) assets."
    )
    parser.add_argument(
        "--assets-dir",
        type=Path,
        default=repo_root / "assets",
        help="Destination assets directory (default: <repo>/assets).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download even if existing files already pass validation.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Check existing files and preview planned HTTPS fetches without writing to disk.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    specs = default_asset_specs()
    assets_dir: Path = args.assets_dir.resolve()

    print(f"Target assets directory: {assets_dir}")
    results: list[VerifiedAsset] = []

    try:
        for spec in specs:
            result = ensure_asset(
                spec=spec,
                assets_dir=assets_dir,
                force=args.force,
                dry_run=args.dry_run,
            )
            results.append(result)
            size_mb = result.size_bytes / (1024 * 1024)
            if result.status == "dry-run":
                print(
                    f"[DRY-RUN] {result.filename}: would download from {spec.url.raw} "
                    f"into {result.path}"
                )
            else:
                print(
                    f"[VERIFIED:{result.status.upper()}] {result.filename} "
                    f"({size_mb:.2f} MiB / {result.size_bytes:,} bytes)"
                )
                print(f"  SHA-256: {result.sha256_hex}")
    except AssetSafetyError as exc:
        print(f"[ERROR] Asset verification failed: {exc}", file=sys.stderr)
        return 1

    if not args.dry_run:
        assert len(results) == len(specs)
        print("\nAll assets verified successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
