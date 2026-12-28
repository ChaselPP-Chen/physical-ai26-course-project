"""Check the exact NVIDIA Isaac Sim 5.1 Franka layer tree. Use --fetch to restore missing layers.

The upstream Isaac Lab 4df6560 FRANKA_PANDA_CFG selects panda_instanceable.usd.
Its relative references select the collision and visual layers in Props,
which use Materials/Materials.usd and NVIDIA Kit's built-in OmniPBR.mdl.
No Kit startup, license acceptance or installation occurs here.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
from http.client import HTTPException
from pathlib import Path
import stat
import sys
import time
from urllib.request import build_opener, HTTPRedirectHandler


ROOT = Path(__file__).absolute().parent.parent
SUBTREE = "Isaac/IsaacLab/Robots/FrankaEmika"
DEST = ROOT / "assets" / SUBTREE
SOURCE = "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/5.1/" + SUBTREE
MAIN = "panda_instanceable.usd"

# Local reproducibility checksums for the original, unmodified files from NVIDIA.
LAYERS = {
    "panda_instanceable.usd": (8038, "7f5a0c0aa6760cfbd348e08bc464d4b94341f027f51c2d9e42406ceefcc7787f"),
    "Materials/Materials.usd": (4696, "163ad21137370dfa8f8fda6337fa5a84aab3b7dbcdd134c91792239272c33691"),
    "Props/instanceable_collision_meshes.usd": (117851, "e2d053fdd789ea000f04c243d2323167038a4aa0883a9e418c92d936c771417e"),
    "Props/panda_hand.usd": (686170, "9bead1ccc72d702d333074ae30e5352f4328290e7e64dbf072696f052ba12a90"),
    "Props/panda_leftfinger.usd": (67826, "53725ac396c13d8f90960780626c00ef05acdf1d1a6043f7bd7bd879750e6270"),
    "Props/panda_link0.usd": (2153139, "4b46e614cf37f745ef5f8212137ac6af06aaef34b3858ae02f2f67d2f2c988a7"),
    "Props/panda_link1.usd": (500792, "9f3f8b7d980865d2023ead815fd2faed9727af533959077b5700e28f6242187b"),
    "Props/panda_link2.usd": (500827, "f05fd2f8ce2533f06bb6b5bf916a0e8e8b151e5d1f58e270ce5617507590b27e"),
    "Props/panda_link3.usd": (866703, "bf5b30913f51811cd7f772651d25ead0f48ed37d994a25c9fbccb38c8479dbf8"),
    "Props/panda_link4.usd": (866704, "9dc792ca5a4fc5506cec8b7be83332d121727c0f32e3b133ad5a8478ab6a10e0"),
    "Props/panda_link5.usd": (778056, "4b67be8b886c6705455b389ce6be7d710c75187397a8607381f1515c7b1e626c"),
    "Props/panda_link6.usd": (2271655, "ca05c47f20b3711dea3a36aa27c70d9047ce8fbdf5945eb2fbdb4069cd76308c"),
    "Props/panda_link7.usd": (1253697, "2f18324e59305650cf650d24d37e5bbe04e8f7e781da6e309105f6ec99840e0f"),
    "Props/panda_rightfinger.usd": (67865, "c156a8aa36191c5debacb1048fd17a0d6d1939403d936db2235c8fd4ebcec926"),
}


def check_target(filename):
    """Avoid writing through an asset-folder symlink or a Windows junction."""
    path = DEST / filename
    if not path.is_relative_to(ROOT) or ".." in path.parts:
        raise ValueError(f"Invalid layer path: {filename}")
    for node in (*reversed(path.parents), path):
        try:
            attrs = node.lstat()
        except FileNotFoundError:
            break
        if stat.S_ISLNK(attrs.st_mode) or getattr(attrs, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
            raise ValueError(f"Refusing a linked directory or file: {node}")
    return path


def validate(filename, data):
    size, checksum = LAYERS[filename]
    if len(data) != size or not data.startswith(b"PXR-USDC") or sha256(data).hexdigest() != checksum:
        raise ValueError(f"{filename}: unexpected format, size or checksum. No existing file was replaced.")


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def fetch(filename):
    url = SOURCE + "/" + filename
    size, _ = LAYERS[filename]
    for attempt in range(3):
        try:
            with build_opener(NoRedirect()).open(url, timeout=90) as stream:
                if stream.status != 200 or stream.url != url:
                    raise ValueError(f"Unexpected response from {url}")
                data = stream.read(size + 1)
            validate(filename, data)
            target = check_target(filename)
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as fp:
                fp.write(data)
            print(f"Fetched {filename} ({size:,} bytes)", flush=True)
            return
        except (OSError, HTTPException) as e:
            if attempt == 2 or isinstance(e, (FileExistsError, PermissionError)):
                raise
            time.sleep(2 ** attempt)


def verified_path():
    """Return the absolute root USD path after all 14 layers pass offline validation."""
    for filename, (size, _) in LAYERS.items():
        path = check_target(filename)
        with path.open("rb") as fp:
            validate(filename, fp.read(size + 1))
    return (DEST / MAIN).as_posix()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true", help="Fetch absent files from the fixed official URL")
    args = parser.parse_args()
    missing = [name for name in LAYERS if not check_target(name).exists()]
    if missing and not args.fetch:
        raise FileNotFoundError("Missing layers: " + ", ".join(missing))
    for name in missing:
        fetch(name)
    path = verified_path()
    print(f"Verified {len(LAYERS)} binary USD layers, {sum(v[0] for v in LAYERS.values()):,} bytes")
    print(path)
    print("The OmniPBR.mdl shader is supplied by Kit at runtime.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, HTTPException) as exc:
        sys.exit(f"Franka asset check failed: {exc}")
