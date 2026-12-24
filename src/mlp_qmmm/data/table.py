"""Contiguous numeric payload, JSON index. Views share RAM or a read-only mapping."""

import json, hashlib
from pathlib import Path
import numpy as np
from collections import Counter


class Table:
    def __init__(self, root, storage="ram", verify=True, cache_mb=128):
        self.root = Path(root)
        self.cache_bytes = cache_mb * 2**20
        self.accessed = 0
        data = json.loads((self.root / "index.json").read_text())
        self.fingerprint = data.pop("fingerprint")
        if verify:
            h = hashlib.sha256()
            with (self.root / "frames.bin").open("rb") as fd:
                while b := fd.read(4 << 20):
                    h.update(b)
            h.update(json.dumps(data, sort_keys=True).encode())
            if h.hexdigest() != self.fingerprint:
                raise ValueError("Dataset fingerprint mismatch")
        self.meta = data["frames"]
        self.settings = data["settings"]
        self.schema = data["schema"]
        self.payload = (
            np.memmap(self.root / "frames.bin", dtype="u1", mode="r")
            if storage == "disk"
            else np.fromfile(self.root / "frames.bin", dtype="u1")
        )

    def __len__(self):
        return len(self.meta)

    def __getitem__(self, i):
        row = self.meta[i]
        if isinstance(self.payload, np.memmap):
            self.accessed += row["bytes"]
            if self.accessed >= self.cache_bytes and hasattr(
                self.payload._mmap, "madvise"
            ):
                import mmap

                self.payload._mmap.madvise(mmap.MADV_DONTNEED)
                self.accessed = 0
        return {
            k: np.ndarray(
                shape, dtype=d, buffer=self.payload, offset=row["start"] + off
            )
            for k, d, shape, off in self.schema[row["schema"]]
        }

    def indices(self, split):
        return [
            i
            for i, m in enumerate(self.meta)
            if m["split"] == split or (split == "all" and m["split"] != "rejected")
        ]

    def coverage(self, indices):
        counts = Counter(self.meta[i]["schema"] for i in indices)
        out = {}
        for idx, n in counts.items():
            for k, d, shape, _ in self.schema[idx]:
                item = out.setdefault(
                    k, dict(valid=0, dtype=d, min_shape=shape, max_shape=shape)
                )
                item["valid"] += n
                for op in (min, max):
                    item[op.__name__ + "_shape"] = list(
                        map(op, item[op.__name__ + "_shape"], shape)
                    )
        for k, v in out.items():
            v["missing"] = len(indices) - v["valid"]
            v["unit"] = (
                "eV/angstrom/e"
                if "espgrad" in k
                else "eV/angstrom"
                if "grad" in k
                else "angstrom"
                if k.endswith("coords")
                else "eV"
                if k in ("energy", "dE", "E_low", "E_high")
                else "e"
                if k.endswith("_Q")
                else "source"
            )
        return out
