"""Build the N-CMAPSS per-unit store, cruise runs and healthy-baseline residuals.

Usage::

    uv run python scripts/prepare_ncmapss.py [--datasets DS02 ...] [--splits dev test]
        [--theta-only] [--raw-dir DIR]

For each subset and split (dev, test): convert the ``.h5`` into per-unit float32 arrays under
``data/processed/ncmapss/<DS>/<split>/``, cache the cruise run of every flight for the
default mask, and fit each engine's healthy baseline on its own first 5 cycles. The dev split
also gets theta (health parameters) as an auxiliary multi-task *target*. Writes
``reports/results/ncmapss-<ds>_data_baseline-residuals.json``.

``--theta-only`` adds theta to an already converted dev split and touches nothing else.
``--raw-dir`` reads the ``.h5`` from another directory (e.g. a Kaggle input dataset); its
SHA256 must match ``configs/data_checksums.txt``. ``data/raw/`` itself is never written here.

Test units are read here only for format conversion and for input-only derivations (mask and
baseline use W, X_s and cycle; never Y or hs). Theta is never converted for test units.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

from aerosentinel.data.baseline_residuals import BaselineConfig
from aerosentinel.data.download import read_checksums, sha256_file
from aerosentinel.data.masks import DEFAULT_MASK
from aerosentinel.data.ncmapss import SPLITS, UnitStore, convert_split, convert_theta
from aerosentinel.data.ncmapss_derive import compute_cruise_runs, compute_residuals
from aerosentinel.runs import git_info
from aerosentinel.utils import get_paths


def locate_h5(ds: str, raw_dir: Path | None) -> tuple[Path, str | None]:
    """Find a subset's ``.h5`` and its recorded SHA256.

    With ``raw_dir`` (outside ``data/raw/``) the file's SHA256 is computed and must equal the
    checksum recorded for the same file name under ``data/raw/ncmapss/``.
    """
    paths = get_paths()
    sums = read_checksums(paths.checksums)
    src = raw_dir if raw_dir is not None else paths.data_raw / "ncmapss"
    (h5,) = sorted(src.glob(f"N-CMAPSS_{ds}*.h5"))
    recorded = sums.get(f"data/raw/ncmapss/{h5.name}", (None, 0))[0]
    if raw_dir is not None:
        if recorded is None:
            raise SystemExit(f"{h5.name}: no checksum recorded in {paths.checksums}")
        got = sha256_file(h5)
        if got != recorded:
            raise SystemExit(f"{h5}: SHA256 {got} != recorded {recorded}")
        print(f"[prepare] verified {h5} against configs/data_checksums.txt")
    return h5, recorded


def main(argv: list[str] | None = None) -> int:
    """Convert and derive the requested subsets."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--datasets", nargs="+", default=["DS02"])
    ap.add_argument("--splits", nargs="+", default=list(SPLITS), choices=list(SPLITS))
    ap.add_argument("--skip-convert", action="store_true", help="reuse converted arrays")
    ap.add_argument("--theta-only", action="store_true", help="only add theta to dev")
    ap.add_argument("--raw-dir", type=Path, default=None, help="read .h5 from here (Kaggle)")
    args = ap.parse_args(argv)
    paths = get_paths()
    root = paths.data_processed / "ncmapss"
    cfg = BaselineConfig()
    for ds in args.datasets:
        h5, sha = locate_h5(ds, args.raw_dir)
        if args.theta_only:
            names = convert_theta(h5, root / ds / "dev")
            print(f"[prepare] {ds} dev: theta {names}")
            continue
        report: dict[str, object] = {
            "experiment": f"ncmapss-{ds.lower()}_data_baseline-residuals",
            "dataset": f"ncmapss-{ds.lower()}",
            "model": "data",
            "setting": "baseline-residuals",
            "written_by": "scripts/prepare_ncmapss.py",
            "source": h5.name,
            "baseline_config": asdict(cfg),
            "mask_params": DEFAULT_MASK.to_dict(),
            "git": git_info(paths.root),
            "definition": {
                "residual": "(X_s - f_u(W)) / sigma_u, f_u = per-engine MLP fit on the "
                "engine's own first 5 cycles (no hs, no labels, no other engine)",
                "w_extrapolation_share": "share of rows after cycle 5 with any W descriptor "
                "outside the per-dimension [min, max] seen in cycles 1-5",
            },
            "splits": {},
        }
        dest = paths.results / f"{report['experiment']}.json"
        if dest.is_file():  # keep splits prepared earlier (e.g. --splits dev, then test)
            report["splits"] = json.loads(dest.read_text()).get("splits", {})
        for split in args.splits:
            t0 = time.perf_counter()
            out = root / ds / split
            if not args.skip_convert:
                man = convert_split(h5, split, out, source_sha256=sha)
                print(f"[prepare] {ds} {split}: {man['n_rows']} rows, {len(man['units'])} units")
                if split == "dev":
                    convert_theta(h5, out)
            store = UnitStore(root, ds, split, allow_test=True)  # input-only derivations
            cruise = compute_cruise_runs(store, DEFAULT_MASK)
            res = compute_residuals(store, cfg)
            report["splits"][split] = {  # type: ignore[index]
                "units": {
                    str(u): {
                        **res[u],
                        "n_flights": store.manifest["units"][str(u)]["n_flights"],
                        "n_flights_with_cruise_run": cruise[u],
                    }
                    for u in store.units
                }
            }
            print(f"[prepare] {ds} {split}: derived in {time.perf_counter() - t0:.0f}s")
        paths.results.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(report, indent=2) + "\n")
        print(f"[prepare] wrote {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
