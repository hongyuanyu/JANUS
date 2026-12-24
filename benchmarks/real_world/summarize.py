"""Audit every run and summarize best-observed losses at fixed budgets."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

from cases import nist, verify, vision
from run import jobs

NIST_STEPS = (5, 10, 25, 50, 100)
BAL_STEPS = (1, 2, 5, 10, 25, 50)
TOLS = (.01, .0001, .000001)


def read_raw(folder):
    if folder.is_file():
        with gzip.open(folder, "rt", encoding="utf8") as lines:
            yield from map(json.loads, lines)
    else:
        for f in sorted(folder.glob("*_*.json")):
            yield json.loads(f.read_text(encoding="utf8"))


def summarize(raw, data, out):
    out.mkdir(parents=True, exist_ok=True)
    verify(data)
    remaining = {j[1:] for suite in ("nist", "bal") for j in jobs(data, suite)}
    finals, targets, cameras, profiles = [], [], [], []
    for row in raw:
        name, start, method, seed = key = tuple(row[k] for k in ("problem", "start", "method", "seed"))
        remaining.remove(key)
        bal = name == "BAL"
        task = vision(data, start) if bal else nist(data, name, start)
        assert row["d"] == task.d and row["budget"] == (50 if bal else 100) * task.d
        assert 1 <= row["calls"] <= row["budget"] and row["invalid"] == 0
        assert row["reference"] == task.reference
        records = row["records"]
        steps, losses, points = (np.array(values) for values in zip(*records))
        assert steps[0] == 1 and steps[-1] <= row["calls"] and (np.diff(steps) > 0).all()
        assert (np.diff(losses) < 0).all() and np.all((0 <= points) & (points <= 1))
        assert losses[0] == row["initial"] and losses[-1] == row["best"]
        np.testing.assert_allclose(points[0], task.x0)
        # Replay each recorded incumbent (the optimizers never see these checks).
        for z, expected in zip(points, losses):
            res = task.residual(z)
            np.testing.assert_allclose(res @ res, expected, rtol=1e-9, atol=1e-12)
        final = {k: v for k, v in row.items() if k != "records"}
        info = {k: row[k] for k in ("problem", "start", "d", "method", "seed")}
        if not bal:
            final["gap"] = max(0., row["best"] / task.reference - 1)
            final["coefficients"] = json.dumps(task.decode(points[-1]).tolist())
            for tol in TOLS:
                idx = np.flatnonzero(losses <= task.reference * (1 + tol))
                first = int(steps[idx[0]]) if len(idx) else np.inf
                targets.append(dict(**info, tol=tol, first=first, per_dim=first/task.d))
                for scale in NIST_STEPS:
                    profiles.append(dict(**info, tol=tol, scale=scale, hit=int(first <= scale*task.d)))
        else:
            final["half_train_sse"] = next((i for i, f, _ in records if f <= .5 * losses[0]), np.inf)
            initial = task.test(task.x0)
            np.testing.assert_allclose(np.linalg.norm(initial) / np.sqrt(len(initial) / 2),
                                       row["test_initial"], rtol=1e-10)
            for scale in BAL_STEPS:
                idx = np.searchsorted(steps, scale * task.d, side="right") - 1
                test = task.test(points[idx])
                test_rmse = np.linalg.norm(test) / np.sqrt(len(test) / 2)
                assert len(test) == 2 * row["test_n"]
                if scale == BAL_STEPS[-1]:
                    np.testing.assert_allclose(test_rmse, row["test_best"], rtol=1e-10)
                cameras.append(dict(**info, scale=scale, test_n=row["test_n"],
                                    train_rmse=np.sqrt(2*losses[idx]/row["outputs"]),
                                    test_rmse=test_rmse, initial=row["test_initial"],
                                    reduction=1-test_rmse/row["test_initial"]))
        finals.append(final)
    if remaining:
        raise ValueError(f"Missing {len(remaining)} runs")
    df, hits, cams, curve = map(pd.DataFrame, (finals, targets, cameras, profiles))

    def write(table, file):
        table.to_csv(out / (file + ".csv"), index=False, float_format="%.13g")

    write(df, "runs")
    write(hits, "nist_first_hit")
    write(cams, "bal_checkpoints")
    fields = ["problem", "start", "d", "method", "tol", "scale"]
    per_start = curve.groupby(fields, as_index=False).hit.mean()
    write(per_start, "nist_by_start")
    write(per_start.groupby(["problem", "d", "method", "tol", "scale"],
                            as_index=False).hit.mean(), "nist_by_problem")
    write(per_start.groupby(["method", "tol", "scale"], as_index=False).hit.mean(),
          "nist_profile")
    summary = []
    for method, group in df[df.problem != "BAL"].groupby("method"):
        f = hits[(hits.method == method) & (hits.tol == .01)]
        ok = f["first"] < np.inf
        summary.append(dict(method=method, runs=len(group), passed=int(ok.sum()),
                            rate=ok.mean(), median_gap=group.gap.median(),
                            median_calls=np.median(f["first"]),
                            median_calls_per_dim=np.median(f.per_dim),
                            rate_1e4=(group.gap <= .0001).mean(),
                            rate_1e6=(group.gap <= .000001).mean()))
    write(pd.DataFrame(summary), "nist_summary")
    bal = cams.groupby(["start", "d", "scale", "method"], as_index=False).agg(
        initial=("initial", "first"), test_n=("test_n", "first"),
        train=("train_rmse", "median"), test=("test_rmse", "median"),
        q25=("test_rmse", lambda x: x.quantile(.25)), q75=("test_rmse", lambda x: x.quantile(.75)),
        reduction=("reduction", "median"))
    write(bal, "bal_summary")
    print(f"Verified {len(df)} runs and all incumbent traces.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    raw = list(read_raw(args.runs))
    summarize(raw, args.data, args.out)
    archive = args.out / "records.jsonl.gz"
    if args.runs.resolve() != archive.resolve():
        with gzip.open(archive, "wt", encoding="utf8") as out:
            for row in raw:
                out.write(json.dumps(row, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
