"""Optional local RGB cache for the LeRobot 0.4.4 PyAV training data loader.

Set CUP_FRAME_CACHE=1 and call install() before lerobot_train.main().
Cache construction is lazy, single-process, and limited to explicit PyAV calls.
The original dataset, video files, model and preprocessing remain unchanged.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import shutil
import tempfile
from time import perf_counter
import zlib

ROOT = Path(__file__).resolve().parent.parent / "build" / "frame_cache"


def _decode_once(source, folder, av, np):
    """Stream exactly torchvision VideoReader's PyAV RGB conversion to disk."""
    timestamps, checksums = [], []
    with av.open(str(source), metadata_errors="ignore") as container:
        stream = container.streams.video[0]
        estimate = int(stream.frames or 0) * stream.width * stream.height * 3
        if estimate + 2**31 > shutil.disk_usage(folder).free:
            raise OSError(f"Insufficient free space for {estimate:,} RGB bytes plus a 2 GiB reserve")
        shape = (3, stream.height, stream.width)
        with (folder / "pixels.uint8").open("xb") as out:
            for i, frame in enumerate(container.decode(video=0)):
                if i % 1024 == 0 and shutil.disk_usage(folder).free < 2**31:
                    raise OSError("Less than 2 GiB remains on the cache drive")
                timestamps.append(float(frame.pts * frame.time_base))
                pixels = np.ascontiguousarray(frame.to_rgb().to_ndarray().transpose(2, 0, 1))
                if pixels.shape != shape or pixels.dtype != np.uint8:
                    raise ValueError("Unexpected decoded frame size or pixel type")
                checksums.append(zlib.crc32(pixels))
                out.write(pixels)
    if not timestamps:
        raise ValueError("Video contains no frames")
    np.savez(folder / "index.npz", shape=np.asarray((len(timestamps), *shape)),
             pts=np.asarray(timestamps, dtype=np.float64), crc=np.asarray(checksums, dtype=np.uint32))


class _Video:
    def __init__(self, source, root, official):
        import av
        import numpy as np
        import torch

        start = perf_counter()
        with source.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256")
        digest.update(f"rgb-chw-v1/{av.__version__}/{sorted(av.library_versions.items())}".encode())
        dest = root / digest.hexdigest()
        reused = dest.is_dir()
        if not reused:
            # Publish both files together only after the whole video has decoded.
            with tempfile.TemporaryDirectory(prefix="partial-", dir=root) as temporary:
                staging = Path(temporary)
                if staging.resolve().parent != root.resolve() or dest.resolve().parent != root.resolve():
                    raise ValueError("Invalid cache directory")
                print(f"[frame cache] Decoding {source} once", flush=True)
                _decode_once(source, staging, av, np)
                staging.rename(dest)
        with np.load(dest / "index.npz", allow_pickle=False) as index:
            shape = tuple(int(x) for x in index["shape"])
            pts = index["pts"]
            self.crc = index["crc"]
        self.times = pts.astype(np.float32)
        n = len(self.times)
        if (not n or len(shape) != 4 or shape[:2] != (n, 3) or len(self.crc) != n
                or not np.isfinite(self.times).all() or not np.all(np.diff(self.times) > 0)):
            raise ValueError("Invalid frame index or non-increasing timestamps")
        self.half_period = np.diff(self.times).min() * .5 if n > 1 else float("inf")
        payload = dest / "pixels.uint8"
        if payload.stat().st_size != int(np.prod(shape)):
            raise ValueError("Incomplete RGB cache file")
        self.rgb = np.memmap(payload, mode="r", dtype=np.uint8, shape=shape)
        # Validate each distinct sample with a separate stock random seek. A single
        # call from the beginning to the end would buffer the entire movie in RAM.
        probes = sorted({0, n // 2, n - 1})
        for i in probes:
            reference = official(source, [float(pts[i])], 1e-4, "pyav")
            if not torch.equal(reference, self._read([i])):
                raise ValueError(f"PyAV pixel mismatch at frame {i}")
        print(f"[frame cache] {'Reused' if reused else 'Built'} {n} frames, "
              f"{self.rgb.nbytes / 2**30:.3f} GiB, {len(probes)} exact PyAV checks, "
              f"{perf_counter() - start:.2f} s", flush=True)

    def _read(self, indices):
        import torch

        # Advanced indexing makes a writable per-request copy from a read-only map.
        frames = self.rgb[indices]
        for pixels, expected in zip(frames, self.crc[indices], strict=True):
            if zlib.crc32(pixels) != expected:
                raise ValueError("Cached frame checksum mismatch")
        return torch.from_numpy(frames).type(torch.float32) / 255

    def query(self, stamps, tolerance):
        import numpy as np

        # Stock decode compares float32 timestamps with a strict '< tolerance'.
        # Defer ambiguous windows, ties or out-of-range requests to LeRobot.
        if not 0 < tolerance < self.half_period:
            return None
        q = np.asarray(stamps, dtype=np.float32)
        if q.ndim != 1 or not len(q) or not np.isfinite(q).all():
            return None
        right = np.searchsorted(self.times, q)
        left = np.maximum(right - 1, 0)
        right = np.minimum(right, len(self.times) - 1)
        iloc = np.where(abs(self.times[right] - q) < abs(self.times[left] - q), right, left)
        if not (abs(self.times[iloc] - q) < np.float32(tolerance)).all():
            return None
        return self._read(iloc)


class CachedDecoder:
    """Use the stock decoder on unsupported queries or failed validation."""

    def __init__(self, official, root):
        self.official = official
        self.root = root
        self.entries = {}

    def __call__(self, video_path, timestamps, tolerance_s, backend=None):
        import torch

        if (backend == "pyav" and torch.get_default_dtype() == torch.float32
                and torch.utils.data.get_worker_info() is None
                and isinstance(timestamps, (tuple, list)) and timestamps
                and all(type(t) is float for t in timestamps)):
            source = Path(video_path).absolute()
            try:
                stat = source.stat()
                stamp = (stat.st_size, stat.st_mtime_ns, stat.st_ino)
                previous, entry = self.entries.get(source, (None, None))
                if stamp != previous:
                    self.entries[source] = stamp, None
                    entry = _Video(source, self.root, self.official)
                    current = source.stat()
                    if stamp != (current.st_size, current.st_mtime_ns, current.st_ino):
                        raise ValueError("Video changed during cache creation")
                    self.entries[source] = stamp, entry
                if entry is not None:
                    value = entry.query(timestamps, tolerance_s)
                    if value is not None:
                        return value
            except Exception as exc:
                if source in self.entries:
                    self.entries[source] = self.entries[source][0], None
                print(f"[frame cache] Using stock decoder for {source}: {exc}", flush=True)
        return self.official(video_path, timestamps, tolerance_s, backend)


def install():
    """Patch only the dataset reader's local decoder binding, in this process."""
    if os.environ.get("CUP_FRAME_CACHE") != "1":
        return False
    from lerobot import __version__
    from lerobot.datasets import lerobot_dataset as dataset

    if __version__ != "0.4.4":
        print(f"[frame cache] LeRobot {__version__} not tested. Using the stock decoder.", flush=True)
        return False
    if not isinstance(dataset.decode_video_frames, CachedDecoder):
        ROOT.mkdir(parents=True, exist_ok=True)
        dataset.decode_video_frames = CachedDecoder(dataset.decode_video_frames, ROOT)
        print(f"[frame cache] Enabled at {ROOT}", flush=True)
    return True
