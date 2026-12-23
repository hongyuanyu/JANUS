"""Bounded versions of the seven scalable MINPACK systems (file15, 8-14)."""

import argparse
import os

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
import csv
import time
from concurrent.futures import ProcessPoolExecutor

import cmaes
import numpy as np
from bbob import Done, optimize
from scipy.optimize import least_squares

import janus_optuna


def problem(fid, d):
    indices = np.arange(1, d + 1)
    h = 1 / (d + 1)
    u = h * indices
    if fid == 8:

        def brown(x):
            r = x + (x.sum() - d - 1)
            r[-1] = x.prod() - 1
            return r

        return brown
    if fid == 9:

        def boundary(x):
            r = 2 * x + 0.5 * h * h * (x + u + 1) ** 3
            r[:-1] -= x[1:]
            r[1:] -= x[:-1]
            return r

        return boundary
    if fid == 10:
        k = 0.5 * h * (np.minimum.outer(u, u) - np.outer(u, u))
        return lambda x: x + k @ ((x + u + 1) ** 3)
    if fid == 11:
        return lambda x: (d - np.cos(x).sum()) + indices * (1 - np.cos(x)) - np.sin(x)
    if fid == 12:

        def variable(x):
            a = indices @ (x - 1.0)
            return x - 1.0 + indices * (a * (1 + 2 * a * a))

        return variable
    if fid == 13:

        def tridiag(x):
            r = (3 - 2 * x) * x + 1
            r[1:] -= x[:-1]
            r[:-1] -= 2 * x[1:]
            return r

        return tridiag
    if fid == 14:
        offset = indices[None, :] - indices[:, None]
        band = ((offset >= -5) & (offset <= 1) & (offset != 0)).astype(float)
        return lambda x: (2 + 5 * x * x) * x + 1 - band @ (x * (1 + x))
    raise ValueError(fid)


def case(args):
    d, fid, rep = args
    residual = problem(fid, d)
    seed = 10_000_000 * d + 100_000 * fid + rep
    limit = 200 * d
    # Use the first population member as TRF's initial point. Avoid the box
    # center, which is itself a root of the trigonometric system.
    ref = cmaes.CMA(
        mean=np.full(d, 0.5),
        sigma=1 / 6,
        seed=seed,
        bounds=np.tile([0.0, 1.0], (d, 1)),
        n_max_resampling=0,
    )
    x0 = -2.0 + 4.0 * ref.ask()
    rows = []
    assert janus_optuna.__version__ in ("0.3.0", "0.3.1", "0.3.2", "0.3.3", "0.3.4", "0.3.5", "0.3.6", "0.3.7")
    for name in ("cma", "scalar", "residual", "trf"):
        vals = []

        def objective(x):
            if len(vals) == limit:
                raise Done()
            if not vals:
                # TRF shifts starting coordinates on a bound to the strict interior.
                expected = np.clip(x0, -2 + 2.0e-10, 2 - 2.0e-10) if name == "trf" else x0
                assert np.allclose(x, expected, rtol=0, atol=1e-11)
            assert np.isfinite(x).all() and np.all(np.abs(x) <= 2.0 + 1e-12)
            r = residual(x)
            val = float(r @ r)
            assert np.isfinite(val)
            vals.append(val)
            if val <= 1e-8:
                raise Done()
            return r if name in ("residual", "trf") else val

        try:
            if name == "trf":
                least_squares(
                    objective, x0, bounds=(-2.0, 2.0), jac="2-point", method="trf", max_nfev=limit
                )
            elif name == "cma":
                optimize("cma", d, seed, limit, lambda x: objective(0.4 * x))
            else:
                janus_optuna.minimize(objective, [(-2.0, 2.0)] * d, max_evals=limit, seed=seed)
        except Done:
            pass
        v = np.array(vals)
        assert v.size <= limit
        if name != "trf":
            assert v.size == limit or v.min() <= 1.0e-8
        row = dict(method=name, dim=d, fid=fid, rep=rep, seed=seed, calls=len(vals), first=vals[0])
        for k in (2, 4, 6, 8):
            ii = np.flatnonzero(v <= 10.0**-k)
            row["hit" + str(k)] = int(ii[0] + 1) if ii.size else ""
        for b in (20, 50, 100, 200):
            row["best" + str(b)] = float(v[: b * d].min())
        rows.append(row)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=int, default=1)
    parser.add_argument("--output", default="minpack.csv")
    args = parser.parse_args()
    cases = [
        (d, fid, rep)
        for rep in range(args.start, args.start + 10)
        for d in (8, 16, 32)
        for fid in range(8, 15)
    ]
    t = time.perf_counter()
    with ProcessPoolExecutor(4) as pool, open(args.output, "w", newline="") as f:
        for k, data in enumerate(pool.map(case, cases)):
            if k == 0:
                w = csv.DictWriter(f, fieldnames=list(data[0]))
                w.writeheader()
            w.writerows(data)
            if (k + 1) % 21 == 0:
                f.flush()
                print(k + 1, len(cases), round(time.perf_counter() - t, 1), flush=True)
