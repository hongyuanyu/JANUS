"""Independent invariants and a small solver rerun, using the verified data package."""
import argparse
from dataclasses import replace
import gzip
import json
from pathlib import Path

from experiment import fit, filename, Meter, Limit
from flight import verify, read, observations, Flight, Ranges, K, LOW, WIDTH, interpolate
import numpy as np


def physical_model(anchors):
    t = np.linspace(0., 10., 201)
    v = np.array([.12, -.2, .03])
    start = np.array([-.8, .6, 1.])
    truth = start + t[:, None] * v
    a = np.arange(len(t)) % 8
    b = (a + 3) % 8
    knots = start + np.linspace(0., 10., K)[:, None] * v
    z = ((knots - LOW) / WIDTH).ravel()
    np.testing.assert_allclose(interpolate(knots, t, 10.), truth, atol=1.e-12)
    for mode in ("twr", "tdoa"):
        y = np.linalg.norm(truth-anchors[a], axis=1)
        if mode == "tdoa":
            y -= np.linalg.norm(truth-anchors[b], axis=1)
        task = Flight(Ranges(anchors, t, a, b, y, 10., mode))
        np.testing.assert_allclose(task.residual(z), 0., atol=1.e-11)
        rng = np.random.default_rng(377)
        pattern = task.pattern().toarray()
        p = rng.random(task.d)
        res = task.residual(p)
        for j in range(task.d):
            x = p.copy()
            x[j] += 1.e-6
            new = task.residual(x)
            assert np.all(new[~pattern[:, j]] == res[~pattern[:, j]])
        # Reuse initial call once, then charge identical points.
        m = Meter(task, 2)
        m.vector(task.x0)
        assert m.n == 1
        m.score(task.x0)
        assert m.n == 2
        try:
            m.score(task.x0)
        except Limit:
            pass
        else:
            raise AssertionError("Exceeded budget")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--raw", type=Path, default=Path("runs"))
    args = p.parse_args()
    names = verify(args.data)
    physical_model(read(args.data, names[0]).anchors)
    modes = set()
    checked = 0
    gaps = 0
    for name in names:
        log = read(args.data, name)
        blind = replace(log, truth=np.full_like(log.truth, np.nan))
        for k in range(len(log.edges)-1):
            obs = observations(log, k, False)
            mid = observations(blind, k, True)
            assert np.all(abs(mid.t-mid.duration/2) >= .75 - 1.e-12)
            if not log.bad:
                assert len(obs.y) and len(mid.y)
                gaps += 1
            if log.bad or log.mode in modes:
                continue
            task = Flight(observations(blind, k, False))
            with gzip.open(args.raw / filename((args.data, name, k, "regular")), "rt") as f:
                fits = json.load(f)["fits"]
            for m in ("JANUS", "CMA-ES", "TRF", "TRF-sparse", "DFO-LS", "L-BFGS-B", "Nelder-Mead"):
                expected = next(r for r in fits if r["method"] == m and r["seed"] == 0)
                actual = fit(task, m, 0, 630)
                assert expected["calls"] == actual["calls"]
                for (i, x, z), (j, y, w) in zip(expected["records"], actual["records"]):
                    assert i == j
                    np.testing.assert_allclose(x, y, rtol=1.e-8)
                    np.testing.assert_allclose(z, w, atol=1.e-8)
                assert len(expected["records"]) == len(actual["records"])
                checked += 1
            modes.add(log.mode)
    assert checked == 14 and gaps == 100
    print("Measurement signs, interpolation, sparsity, budgets and gap masks verified.")
    print("Reproduced 14 complete solver traces with motion capture removed.")


if __name__ == "__main__":
    main()
