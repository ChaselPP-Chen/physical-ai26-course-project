"""Verify the NVIDIA DomeLight image used by the course kitchen USD.

mapping() only reads files. The optional --fetch command restores a missing
image using its original HTTPS URL and verifies its bytes before saving.
OmniPBR.mdl and OmniGlass.mdl are supplied by Kit's core material library.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
from pathlib import Path
import stat


ROOT = Path(__file__).absolute().parent.parent
RELATIVE = "Environments/2023_1/DomeLights/Cloudy/between_bridges.hdr"
SOURCE = "https://omniverse-content-production.s3.us-west-2.amazonaws.com/" + RELATIVE
DEST = ROOT / "assets" / RELATIVE
SIZE = 101_712_581
SHA256 = "1a36f4fcf5c7ceb21b5f182eaf2288dcba4fbc59fa34a7e7835ddaf6ebc5da88"


def _check_path():
    for path in (*reversed(DEST.parents), DEST):
        try:
            info = path.lstat()
        except FileNotFoundError:
            break
        if (stat.S_ISLNK(info.st_mode)
                or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
            raise ValueError(f"Unexpected link or junction at {path}")


def mapping() -> dict[str, str]:
    """Return the exact authored URL mapped to a verified local USD asset path."""
    _check_path()
    if DEST.stat().st_size != SIZE:
        raise ValueError(f"Unexpected size for {DEST}")
    digest = sha256()
    with DEST.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    if digest.hexdigest() != SHA256:
        raise ValueError(f"Unexpected checksum for {DEST}")
    return {SOURCE: DEST.as_posix()}


def fetch_missing():
    from urllib.request import HTTPRedirectHandler, build_opener

    class NoRedirect(HTTPRedirectHandler):
        def redirect_request(self, *args):
            return None

    _check_path()
    if DEST.exists():
        return
    with build_opener(NoRedirect()).open(SOURCE, timeout=120) as response:
        if response.status != 200 or response.url != SOURCE:
            raise ValueError(f"Unexpected response from {SOURCE}")
        image = response.read(SIZE + 1)
    if len(image) != SIZE or sha256(image).hexdigest() != SHA256:
        raise ValueError("NVIDIA HDR size or checksum mismatch. No asset was saved.")
    _check_path()
    DEST.parent.mkdir(parents=True, exist_ok=True)
    with DEST.open("xb") as stream:
        stream.write(image)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true", help="Restore the missing HDR from NVIDIA.")
    if parser.parse_args().fetch:
        fetch_missing()
    print(mapping())
    print(f"Verified {SIZE:,} bytes. SHA-256 {SHA256}")
