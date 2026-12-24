"""Secondary check of early progress on five further landmark splits, in serial."""
import argparse
import csv
import time
from pathlib import Path

from run import Limit, Meter, SEEDS, solve
from cases import verify, vision
import numpy as np


def check(data, dest):
    verify(data)
    rows = []
    for split in range(1, 6):
        task = vision(data, 0, split)
        test0 = task.test(task.x0)
        norm = np.sqrt(len(test0) / 2)
        for method in ("TRF", "TRF-sparse", "DFO-LS", "JANUS", "CMA-ES"):
            for seed in SEEDS if method in ("JANUS", "CMA-ES") else [0]:
                t0 = time.perf_counter()
                m = Meter(task, 2 * task.d)
                try:
                    solve(method, m, seed)
                except Limit:
                    pass
                elapsed = time.perf_counter() - t0
                assert m.invalid == 0
                initial = m.records[0][1]
                row = dict(split=split, method=method, seed=seed, calls=m.n,
                           seconds=elapsed, held_out=len(test0) // 2,
                           initial_rmse=np.linalg.norm(test0) / norm)
                for pct in (25, 50, 75, 80):
                    row[f"calls_to_{pct}pct_reduction"] = next(
                        (i for i, v, _ in m.records if v <= (1 - pct/100) * initial), np.inf)
                for cap in (72, 144, 288):
                    _, loss, z = next(r for r in reversed(m.records) if r[0] <= cap)
                    z = np.array(z)
                    r = task.residual(z)
                    np.testing.assert_allclose(r @ r, loss, rtol=1e-9)
                    row[f"training_ratio_{cap}"] = loss / initial
                    row[f"heldout_rmse_{cap}"] = np.linalg.norm(task.test(z)) / norm
                rows.append(row)
        print("Split", split, "checked", flush=True)
    dest.parent.mkdir(exist_ok=True, parents=True)
    with dest.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    check(args.data, args.out / "bal_sensitivity.csv")
