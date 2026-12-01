"""Window indices and on-the-fly batches over an N-CMAPSS :class:`UnitStore`.

Settings (SPEC §1.3 item 4):

- ``full_flight``: each flight (one (unit, cycle)) is one segment.
- ``cruise_only``: each flight's single longest cruise run is one segment; flights without a
  run contribute nothing. Non-contiguous cruise samples are never spliced.

Windows are built by :func:`aerosentinel.data.windows.build_flight_index` inside segments, so
they never cross a (unit, cycle) boundary or a cruise-run edge. The index is cached as a small
``.npz`` of integers keyed by a config hash; windows themselves are never stored.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from aerosentinel.data.masks import CruiseMaskParams
from aerosentinel.data.ncmapss import UnitStore
from aerosentinel.data.ncmapss_derive import load_cruise_runs
from aerosentinel.data.windows import FlightWindowIndex, build_flight_index, n_samples_downsampled

SETTINGS: tuple[str, ...] = ("full_flight", "cruise_only")
#: Channel groups a model may see: W, X_s and the healthy-baseline residuals of X_s.
CHANNEL_GROUPS: tuple[str, ...] = ("W", "X_s", "residuals")
#: Bumped whenever the index layout or the segment/window rules change; part of the cache key,
#: so an old cached index is never reused by newer code.
INDEX_VERSION = 2


def unit_segments(
    store: UnitStore,
    unit: int,
    setting: str,
    params: CruiseMaskParams,
    min_cycle: int = 1,
) -> list[tuple[int, int, int, int]]:
    """``(unit, cycle, start, end)`` segments of one unit for a setting.

    Parameters
    ----------
    store : UnitStore
        Converted subset/split.
    unit : int
        Unit id.
    setting : {"full_flight", "cruise_only"}
        Flight-stage setting.
    params : CruiseMaskParams
        Cruise mask parameters (``cruise_only``).
    min_cycle : int, default 1
        Drop flights with a smaller cycle number (6 for residual models).
    """
    if setting not in SETTINGS:
        raise ValueError(f"setting must be one of {SETTINGS}")
    flights = np.load(store.unit_dir(unit) / "flights.npy")
    full = setting == "full_flight"
    spans = flights[:, 1:3] if full else load_cruise_runs(store, unit, params)
    out = []
    for (cyc, _, _), (s, e) in zip(flights, spans, strict=True):
        if cyc >= min_cycle and s >= 0:
            out.append((unit, int(cyc), int(s), int(e)))
    return out


def store_segments(
    store: UnitStore,
    units: Sequence[int],
    setting: str,
    params: CruiseMaskParams,
    min_cycle: int = 1,
) -> list[tuple[int, int, int, int]]:
    """Segments of several units, in unit order."""
    return [s for u in units for s in unit_segments(store, u, setting, params, min_cycle)]


def cycle_coverage(
    store: UnitStore,
    units: Sequence[int],
    setting: str,
    params: CruiseMaskParams,
    window: int,
    downsample: int,
    min_cycle: int = 1,
) -> dict[str, Any]:
    """Count the cycles that yield at least one window (``m >= T`` model samples).

    Returns
    -------
    dict
        ``n_cycles`` (flights with cycle >= ``min_cycle``), ``n_with_window``, ``fraction``.
    """
    n_cycles = 0
    for u in units:
        fl = np.load(store.unit_dir(u) / "flights.npy")
        n_cycles += int((fl[:, 0] >= min_cycle).sum())
    segs = store_segments(store, units, setting, params, min_cycle)
    ok = sum(n_samples_downsampled(e - s, downsample) >= window for _, _, s, e in segs)
    return {
        "n_cycles": n_cycles,
        "n_with_window": int(ok),
        "fraction": ok / n_cycles if n_cycles else float("nan"),
    }


def index_key(
    store: UnitStore,
    units: Sequence[int],
    setting: str,
    params: CruiseMaskParams,
    window: int,
    stride: int,
    downsample: int,
    min_cycle: int,
) -> str:
    """Config hash of a window index (cache file name)."""
    d = {
        "index_version": INDEX_VERSION,
        "dataset": store.dataset,
        "split": store.split,
        "manifest": store.manifest_hash(),
        "units": sorted(int(u) for u in units),
        "setting": setting,
        "mask": params.to_dict(),
        "window": window,
        "stride": stride,
        "downsample": downsample,
        "min_cycle": min_cycle,
    }
    return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()[:16]


def window_index(
    store: UnitStore,
    units: Sequence[int],
    setting: str,
    params: CruiseMaskParams,
    *,
    window: int,
    stride: int,
    downsample: int,
    min_cycle: int = 1,
    cache_dir: Path | None = None,
) -> FlightWindowIndex:
    """Build (or load from ``cache_dir``) the window index of some units.

    One ``stride`` serves every split: callers pass the same config value for train,
    validation, calibration and test.
    """
    path = None
    if cache_dir is not None:
        key = index_key(store, units, setting, params, window, stride, downsample, min_cycle)
        path = cache_dir / f"{key}.npz"
        if path.is_file():
            with np.load(path) as z:
                return FlightWindowIndex.from_npz({k: z[k] for k in z.files})
    segs = store_segments(store, units, setting, params, min_cycle)
    idx = build_flight_index(segs, window, stride, downsample)
    if path is not None:
        save_index_atomic(idx, path)
    return idx


def save_index_atomic(idx: FlightWindowIndex, path: Path) -> None:
    """Write an index ``.npz`` atomically: temp file in the same directory, then rename.

    A crash or a concurrent writer never leaves a truncated cache file under ``path``.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.stem}.", suffix=".npz.tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            a = idx.to_npz()
            np.savez(f, unit=a["unit"], cycle=a["cycle"], start=a["start"], meta=a["meta"])
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def channel_names(store: UnitStore, groups: Sequence[str]) -> list[str]:
    """Model input channel names: W and X_s variable names, residuals as ``r_<sensor>``."""
    names: list[str] = []
    for g in groups:
        if g not in CHANNEL_GROUPS:
            raise ValueError(f"channel group {g!r} is not an allowed input ({CHANNEL_GROUPS})")
        if g == "residuals":
            names += [f"r_{s}" for s in store.var_names["X_s"]]
        else:
            names += list(store.var_names[g])
    return names


def unit_runs(units: NDArray[np.int64]) -> list[int]:
    """Units of a batch in order of appearance; each must form one contiguous run.

    Gathering per unit and concatenating keeps the index order only if every unit's windows
    are contiguous. ``np.unique`` would sort units, which breaks the order when the index is
    not sorted by unit.

    Raises
    ------
    ValueError
        If a unit appears in two separate runs.
    """
    u = np.asarray(units)
    if u.size == 0:
        return []
    starts = np.r_[0, np.flatnonzero(np.diff(u)) + 1]
    runs = [int(x) for x in u[starts]]
    if len(set(runs)) != len(runs):
        raise ValueError(f"units are not contiguous in the window index: runs {runs}")
    return runs


@dataclass
class Batch:
    """One gathered batch: windows, end labels and keys."""

    x: NDArray[np.float32]  # [B, T, C]
    y: NDArray[np.float32]  # raw RUL at window end [B]
    unit: NDArray[np.int64]
    cycle: NDArray[np.int64]


def iter_batches(
    store: UnitStore,
    index: FlightWindowIndex,
    groups: Sequence[str],
    batch_size: int = 4096,
) -> Iterator[Batch]:
    """Gather windows from the per-unit memory maps, one batch at a time.

    Only the current batch is materialized; the index holds integers only.
    """
    if not len(index):
        return
    use_res = "residuals" in groups
    order = np.arange(len(index))
    for b0 in range(0, len(index), batch_size):
        sel = order[b0 : b0 + batch_size]
        xs, ys = [], []
        units = index.unit[sel]
        for u in unit_runs(units):
            m = sel[units == u]
            ua = store.load(int(u), residuals=use_res)
            rows = index.rows(m)
            arrays = {"W": ua.W, "X_s": ua.X_s, "residuals": ua.residuals}
            parts = [np.asarray(arrays[g])[rows] for g in groups]
            xs.append(np.concatenate(parts, axis=2))
            ys.append(np.asarray(ua.Y)[index.end[m]])
        # unit_runs checked each unit is one contiguous run, in index order
        yield Batch(
            np.concatenate(xs).astype(np.float32, copy=False),
            np.concatenate(ys).astype(np.float32),
            index.unit[sel],
            index.cycle[sel],
        )


class WindowSource:
    """Windows of a :class:`FlightWindowIndex`, gathered on the fly for neural nets.

    The unit arrays stay memory-mapped; only the requested batch is materialized. Labels at
    each window's end row are read once at construction: raw RUL ``y`` always, and on request
    the health state ``hs`` and theta (auxiliary multi-task *targets*, never inputs).

    Parameters
    ----------
    store : UnitStore
        Converted subset/split.
    index : FlightWindowIndex
        Windows to serve (any unit order).
    groups : sequence of str
        Input channel groups, a subset of :data:`CHANNEL_GROUPS`.
    targets : sequence of str, default ()
        Extra targets to read: ``"hs"`` and/or ``"theta"`` (theta needs the dev split).
    """

    def __init__(
        self,
        store: UnitStore,
        index: FlightWindowIndex,
        groups: Sequence[str],
        targets: Sequence[str] = (),
    ) -> None:
        for g in groups:
            if g not in CHANNEL_GROUPS:
                raise ValueError(f"channel group {g!r} is not an allowed input ({CHANNEL_GROUPS})")
        self.store, self.index, self.groups = store, index, list(groups)
        self.channels = channel_names(store, groups)
        use_res = "residuals" in groups
        self._inputs: dict[int, list[NDArray[np.float32]]] = {}
        n = len(index)
        self.y = np.zeros(n, np.float32)
        self.hs = np.zeros(n, np.float32) if "hs" in targets else None
        theta_names = store.theta_names() if "theta" in targets else []
        self.theta_names = theta_names
        self.theta = np.zeros((n, len(theta_names)), np.float32) if "theta" in targets else None
        end = index.end
        for u in np.unique(index.unit):
            ua = store.load(int(u), residuals=use_res)
            arrays = {"W": ua.W, "X_s": ua.X_s, "residuals": ua.residuals}
            self._inputs[int(u)] = [arrays[g] for g in groups]  # type: ignore[misc]
            m = index.unit == u
            self.y[m] = np.asarray(ua.Y)[end[m]]
            if self.hs is not None:
                self.hs[m] = np.asarray(ua.A[:, store.a_col("hs")])[end[m]]
            if self.theta is not None:
                self.theta[m] = np.asarray(store.load_theta(int(u)))[end[m]]

    def __len__(self) -> int:
        return len(self.index)

    @property
    def unit(self) -> NDArray[np.int64]:
        """Unit of each window."""
        return self.index.unit

    @property
    def cycle(self) -> NDArray[np.int64]:
        """Cycle of each window."""
        return self.index.cycle

    def gather(self, sel: NDArray[np.int64]) -> NDArray[np.float32]:
        """Windows ``[B, T, C]`` at index positions ``sel`` (any order, any units)."""
        sel = np.asarray(sel, dtype=np.int64)
        out = np.empty((len(sel), self.index.window, len(self.channels)), np.float32)
        units = self.index.unit[sel]
        rows = self.index.rows(sel)
        for u in np.unique(units):
            m = units == u
            r = rows[m]
            out[m] = np.concatenate([np.asarray(a[r]) for a in self._inputs[int(u)]], axis=2)
        return out

    def channel_stats(
        self, max_windows: int = 20_000, seed: int = 0
    ) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
        """Per-channel mean and std over (a seeded sample of) this source's windows."""
        rng = np.random.default_rng(seed)
        n = len(self)
        sel = np.sort(rng.choice(n, size=min(n, max_windows), replace=False))
        x = self.gather(sel).astype(np.float64).reshape(-1, len(self.channels))
        return x.mean(0).astype(np.float32), x.std(0).astype(np.float32)

    def subset(self, mask: NDArray[np.bool_]) -> WindowSource:
        """A source over the windows where ``mask`` is True (shares the memory maps)."""
        new = object.__new__(WindowSource)
        idx = self.index
        new.store, new.groups, new.channels = self.store, self.groups, self.channels
        new.index = FlightWindowIndex(
            idx.unit[mask], idx.cycle[mask], idx.start[mask], idx.window, idx.stride, idx.downsample
        )
        new._inputs = {u: a for u, a in self._inputs.items() if u in set(new.index.unit.tolist())}
        new.y = self.y[mask]
        new.hs = None if self.hs is None else self.hs[mask]
        new.theta_names = self.theta_names
        new.theta = None if self.theta is None else self.theta[mask]
        return new
