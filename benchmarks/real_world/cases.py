"""NIST StRD observed problems and fixed-landmark camera calibration on BAL."""

import bz2
import hashlib
import re
import urllib.request
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.special import expit

NIST = ("Misra1a Chwirut2 Chwirut1 DanWood Misra1b Kirby2 Hahn1 Nelson Misra1c "
        "Misra1d Roszman1 ENSO Thurber BoxBOD Rat42 Eckerle4 Rat43 Bennett5").split()
BAL = "problem-16-22106-pre.txt.bz2"
MIRROR = "https://raw.githubusercontent.com/ceres-solver/ceres-solver/2.2.0/data/nist/"
UW = "https://grail.cs.washington.edu/projects/bal/data/dubrovnik/"


def verify(folder, fetch=False):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    manifest = Path(__file__).with_name("sources.sha256")
    files = {name: digest for digest, name in
             (line.split() for line in manifest.read_text().splitlines())}
    assert set(files) == {name + ".dat" for name in NIST} | {BAL}
    for name, digest in files.items():
        path = folder / name
        if fetch and not path.exists():
            url = (UW if name == BAL else MIRROR) + name
            raw = urllib.request.urlopen(url, timeout=60).read()
            if hashlib.sha256(raw).hexdigest() != digest:
                raise ValueError(f"Source changed: {url}")
            path.write_bytes(raw)
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected contents: {path}")


@dataclass
class Task:
    name: str
    start: int
    x0: np.ndarray
    residual: object
    reference: float = None
    test: object = None
    decode: object = None

    @property
    def d(self):
        return len(self.x0)


def predict(name, b, x, extra):
    a, s = b[:2]
    if name in ("Misra1a", "BoxBOD"):
        return -a * np.expm1(-s * x)
    if name == "Misra1b":
        return a * (1 - (1 + .5 * s * x)**-2)
    if name == "Misra1c":
        return a * (1 - (1 + 2 * s * x)**-.5)
    if name == "Misra1d":
        return a * s * x / (1 + s * x)
    if name.startswith("Chwirut"):
        return np.exp(-a * x) / (s + b[2] * x)
    if name == "DanWood":
        return a * x**s
    if name in ("Kirby2", "Hahn1", "Thurber"):
        k = (len(b) + 1) // 2
        return np.polyval(b[:k][::-1], x) / (1 + x * np.polyval(b[k:][::-1], x))
    if name == "Nelson":
        return a - s * x * np.exp(-b[2] * extra[0])
    if name == "Roszman1":
        return a - s * x - np.arctan(b[2] / (x - b[3])) / np.pi
    if name == "ENSO":
        phase = (2 * np.pi * x)[:, None] / [12., b[3], b[6]]
        return a + np.cos(phase) @ b[[1, 4, 7]] + np.sin(phase) @ b[[2, 5, 8]]
    if name in ("Rat42", "Rat43"):
        return a * expit(b[2] * x - s)**(1 if name == "Rat42" else 1 / b[3])
    if name == "Eckerle4":
        return a / s * np.exp(-.5 * ((x - b[2]) / s)**2)
    if name == "Bennett5":
        return a * (s + x)**(-1 / b[2])
    raise KeyError(name)


def coordinates(name, starts):
    # No certified coefficients or objective values enter the search box.
    small, large = starts.min(0), starts.max(0)
    pad = 2 * np.maximum(large - small, .25 * np.abs(starts).max(0))
    lo, hi = small - pad, large + pad
    positive = np.zeros(len(lo), dtype=bool)
    if name == "ENSO":
        positive[[3, 6]] = True
    elif name not in ("Hahn1", "Kirby2", "Thurber", "Roszman1"):
        positive = small > 0
    lo[positive] = np.maximum(lo[positive], .1 * small[positive])
    log = positive & (large >= 1000 * small)
    # Very different orders of magnitude in the two starts (Nelson).
    lo[log], hi[log] = np.log(.1 * small[log]), np.log(10 * large[log])
    scaled = starts.copy()
    scaled[:, log] = np.log(starts[:, log])

    def decode(z):
        b = lo + (hi - lo) * z
        b[log] = np.exp(b[log])
        return b

    return (scaled - lo) / (hi - lo), decode


@lru_cache(None)
def nist(folder, name, start):
    lines = (Path(folder) / (name + ".dat")).read_text(encoding="ascii").splitlines()
    params = [line.split("=")[1].split()[:3] for line in lines
              if re.match(r"^\s*b\d+\s*=", line)]
    table = np.array(params, dtype=float).T
    reference = float(next(t for t in lines if "Residual Sum of Squares" in t).split(":")[1])
    count = int(next(t for t in lines if "Number of Observations" in t).split(":")[1])
    marker = max(i for i, t in enumerate(lines) if t.strip().startswith("Data:"))
    y, x, *extra = np.loadtxt(lines[marker+1:]).T
    assert len(y) == count
    if name == "Nelson":
        y = np.log(y)
    if name == "Roszman1":
        # Original NIST formula uses atan, Ceres changed the intercept for atan2.
        table[2, 0] = .20196866396
    x0, decode = coordinates(name, table[:2])
    assert np.all((0 < x0) & (x0 < 1))
    assert np.all(decode(np.zeros(len(x0[0]))) <= table[2])
    assert np.all(decode(np.ones(len(x0[0]))) >= table[2])
    np.testing.assert_allclose(decode(x0[start - 1]), table[start - 1], rtol=1e-10)
    cert = predict(name, table[2], x, extra) - y
    np.testing.assert_allclose(cert @ cert, reference, rtol=1e-7, atol=0, err_msg=name)

    def residual(z):
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            return predict(name, decode(z), x, extra) - y

    return Task(name, start, x0[start - 1], residual, reference, decode=decode)


@lru_cache(None)
def read_bal(folder, split=0):
    with bz2.open(Path(folder) / BAL) as fd:
        nc, npts, nobs = map(int, fd.readline().split())
        obs = np.loadtxt(fd, max_rows=nobs)
        data = np.loadtxt(fd)
    assert (nc, npts, nobs) == (16, 22106, 83718)
    cams = data[:nc*9].reshape(nc, 9)
    points = data[nc*9:].reshape(npts, 3)
    ci, pi = obs[:, :2].T.astype(int)
    rot = Rotation.from_rotvec(cams[:, :3]).as_matrix()
    p = (rot[ci] @ points[pi, :, None])[:, :, 0] + cams[ci, 3:6]
    # Split whole landmark IDs so that a landmark never occurs on both sides.
    order = np.random.default_rng(2026 + split).permutation(npts)
    eligible = np.isin(pi, order[:npts // 2])
    rows = []
    for i in range(nc):
        r = np.flatnonzero((ci == i) & eligible)
        rows.extend(np.random.default_rng(701 + i + 16 * split).choice(r, 64, replace=False))
    train = np.asarray(rows)
    test = np.flatnonzero(~eligible)
    assert not np.intersect1d(pi[train], pi[test]).size
    return cams, p, ci, obs[:, 2:], train, test


@lru_cache(None)
def vision(folder, group, split=0):
    cams, p, ci, xy, train, test = read_bal(folder, split)
    ids = np.arange(16) if group == 0 else np.arange(4 * (group - 1), 4 * group)
    use = np.isin(ci, ids)
    train, test = (r[use[r]] for r in (train, test))
    focal = cams[ids, 6]
    distortion = cams[ids, 7:]
    scale = np.median(-p[train, 2].reshape(len(ids), 64), axis=1)
    assert np.all(scale > 0)

    def make_fn(rows):
        index = ci[rows] - ids[0]
        initial, obs = p[rows], xy[rows]

        def residual(z):
            u = 2 * z.reshape(-1, 9) - 1
            rot = Rotation.from_rotvec(.03 * u[:, :3]).as_matrix()
            shift = .03 * scale[:, None] * u[:, 3:6]
            f = focal * (1 + .1 * u[:, 6])
            k = distortion + u[:, 7:] * [.25, .4]
            # R_delta (R0 X + t0) + dt, camera looks along negative z.
            v = (rot[index] @ initial[:, :, None])[:, :, 0] + shift[index]
            flat = -v[:, :2] / v[:, 2:]
            r2 = (flat * flat).sum(axis=1)
            factor = f[index] * (1 + r2 * (k[index, 0] + r2 * k[index, 1]))
            return (flat * factor[:, None] - obs).ravel()

        return residual

    return Task("BAL", group, np.full(9 * len(ids), .5), make_fn(train), test=make_fn(test))
