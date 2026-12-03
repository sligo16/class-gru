"""Read user-supplied prepared shots or generate an in-memory smoke-test batch."""

from __future__ import annotations

import json
from collections import OrderedDict
from numbers import Integral
from pathlib import Path

import numpy as np
import torch


HISTORY_STEPS = 500
MAGNETIC_CHANNELS = 72
CONDITION_CHANNELS = 37
RECORD_CHANNELS = MAGNETIC_CHANNELS + CONDITION_CHANNELS
_TENSOR_KEYS = ("history", "history_mask", "condition", "condition_mask",
                "target", "target_mask", "time")


def _read_json(path):
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def _positive_int(value, name):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


class PreparedData:
    """Use effective-interval records in the original prepared-project format.

    ``root`` contains ``splits.json``, ``effective_intervals.json``,
    ``normalization_active.json`` and ``records/<shot>/{values,status,time}.npy``.
    Intervals are zero-based and half-open. Values are in the original scale;
    only status code 1 is valid. The reader never writes to the data root.
    """

    def __init__(self, root, partition="train", seed=17, history_steps=HISTORY_STEPS):
        if partition not in {"train", "validation"}:
            raise ValueError("PreparedData supports train and validation partitions")
        self.root = Path(root)
        self.partition = partition
        self.history_steps = _positive_int(history_steps, "history_steps")
        self.rng = np.random.default_rng(seed)

        splits = _read_json(self.root / "splits.json")
        self.shots = tuple(str(shot) for shot in splits[partition])
        if not self.shots or len(set(self.shots)) != len(self.shots) or any(
            not shot.isascii() or not shot.isdigit() for shot in self.shots
        ):
            raise ValueError(f"Expected unique numeric shot IDs in the {partition} split")
        for name in ("train", "validation", "confirmation", "historical_only"):
            if name != partition and set(self.shots).intersection(map(str, splits.get(name, []))):
                raise ValueError(f"The {partition} and {name} splits overlap")

        stats = _read_json(self.root / "normalization_active.json")
        self.mean = np.asarray(stats["mean"], dtype=np.float32)
        self.std = np.asarray(stats["std"], dtype=np.float32)
        if (self.mean.shape != (RECORD_CHANNELS,) or self.std.shape != self.mean.shape
                or not np.isfinite(self.mean).all() or not np.isfinite(self.std).all()
                or (self.std <= 0).any()):
            raise ValueError("Expected 109 finite normalization means and positive scales")

        all_intervals = _read_json(self.root / "effective_intervals.json")
        self._intervals = {}
        for shot in self.shots:
            runs = []
            for a, b in all_intervals[shot]:
                if (type(a) is not int or type(b) is not int or a < 0 or a >= b
                        or (runs and a < runs[-1][1])):
                    raise ValueError(f"Invalid effective intervals for shot {shot}")
                runs.append((a, b))
            self._intervals[shot] = tuple(runs)
        self._eligible = {}
        self._records = OrderedDict()

    def eligible(self, steps):
        """Map shots to intervals of legal centers, in original split order."""
        steps = _positive_int(steps, "steps")
        if steps not in self._eligible:
            pool = {}
            for shot, runs in self._intervals.items():
                centers = tuple((a + self.history_steps, b - steps + 1) for a, b in runs
                                if b - a >= self.history_steps + steps)
                if centers:
                    pool[shot] = centers
            self._eligible[steps] = pool
        return self._eligible[steps]

    def _record(self, shot):
        if shot in self._records:
            self._records.move_to_end(shot)
            return self._records[shot]
        path = self.root / "records" / shot
        values, status, time = (np.load(path / f"{name}.npy", mmap_mode="r", allow_pickle=False)
                                for name in ("values", "status", "time"))
        if (values.ndim != 2 or values.shape[1] != RECORD_CHANNELS or status.shape != values.shape
                or time.shape != (len(values),) or any(b > len(values) for _, b in self._intervals[shot])):
            raise ValueError(f"Record and interval shapes do not match for shot {shot}")
        self._records[shot] = (values, status, time)
        if len(self._records) > 8:
            self._records.popitem(last=False)
        return self._records[shot]

    def window(self, shot, center, steps):
        """Return a window at a chosen legal center, with metadata for evaluation."""
        shot = str(shot)
        if isinstance(center, bool) or not isinstance(center, Integral) or not any(
            a <= center < b for a, b in self.eligible(steps).get(shot, ())
        ):
            raise ValueError("Window crosses an effective interval or split boundary")
        values, status, time = self._record(shot)
        h = self.history_steps
        index = slice(center - h, center + steps)
        mask = np.asarray(status[index] == 1)
        z = np.where(mask, (np.asarray(values[index]) - self.mean) / self.std, 0).astype(np.float32)
        m = MAGNETIC_CHANNELS
        return {"history": z[:h], "history_mask": mask[:h],
                "condition": z[h:, m:], "condition_mask": mask[h:, m:],
                "target": z[h:, :m], "target_mask": mask[h:, :m],
                "time": np.asarray(time[index]).copy(), "shot": shot, "center": int(center)}

    def sample(self, steps, batch_size, device="cpu", *, mixed=False):
        """Draw a uniform eligible shot, then a uniform legal center, for each row.

        Set ``mixed=True`` after a mixed-duration draw from ``self.rng`` to use
        the same sorted shot pool and RNG ordering as the original sampler.
        """
        batch_size = _positive_int(batch_size, "batch_size")
        pool = self.eligible(steps)
        if not pool:
            raise ValueError(f"No {self.partition} shots support {steps} prediction steps")
        shots = tuple(sorted(pool, key=lambda s: (len(s), s))) if mixed else tuple(pool)
        windows = []
        for _ in range(batch_size):
            shot = shots[int(self.rng.integers(len(shots)))]
            spans = pool[shot]
            offset = int(self.rng.integers(sum(b - a for a, b in spans)))
            for a, b in spans:
                if offset < b - a:
                    windows.append(self.window(shot, a + offset, steps))
                    break
                offset -= b - a
        batch = {key: torch.as_tensor(np.stack([w[key] for w in windows]), device=device)
                 for key in _TENSOR_KEYS}
        batch.update(shots=[w["shot"] for w in windows], centers=[w["center"] for w in windows],
                     tape_steps=int(steps))
        return batch


def fake_batch(steps, batch_size, device="cpu", seed=17, history_steps=HISTORY_STEPS):
    """Create a reproducible, nonphysical batch without reading external data."""
    steps = _positive_int(steps, "steps")
    b = _positive_int(batch_size, "batch_size")
    h = _positive_int(history_steps, "history_steps")
    rng = torch.Generator(device="cpu").manual_seed(seed)
    z = torch.randn((b, h + steps, RECORD_CHANNELS), generator=rng, dtype=torch.float32)
    z = z.cumsum(dim=1).mul_(0.02)
    mask = torch.ones_like(z, dtype=torch.bool)
    # Exercise a missing heating input with deterministic locations. Magnetic
    # history and targets remain fully observed.
    mask[:, 2::7, -1] = False
    z.masked_fill_(~mask, 0.)
    m = MAGNETIC_CHANNELS
    time = torch.arange(h + steps, dtype=torch.float64).mul_(0.001)
    batch = {"history": z[:, :h], "history_mask": mask[:, :h],
             "condition": z[:, h:, m:], "condition_mask": mask[:, h:, m:],
             "target": z[:, h:, :m], "target_mask": mask[:, h:, :m],
             "time": time.expand(b, -1)}
    return {**{key: value.to(device) for key, value in batch.items()}, "tape_steps": steps}
