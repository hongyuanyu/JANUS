"""Offline UWB localization from TU Delft / 4TU Crazyflie logs, DOI 10.4121/14827680."""
from dataclasses import dataclass
from functools import lru_cache
import hashlib
from pathlib import Path
import re
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy import sparse

URL = ("https://data.4tu.nl/file/f572e49f-ed95-4778-808e-e72c645b9777/"
       "4300a573-e342-4daf-b62b-610f126a8013")
SHA = "9fd86187688f6fdc8d828893c47a513131391cb97fae062b7e07dd3198f6c690"
K = 21
LOW = np.array([-4.5, -4.5, 0.])
WIDTH = np.array([9., 9., 3.])
SIGMA = .30
ACC = 1.5


def verify(folder, fetch=False):
    path = Path(folder) / "delft.zip"
    if fetch and not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        blob = urlopen(URL, timeout=90).read()
        if hashlib.sha256(blob).hexdigest() != SHA:
            raise ValueError("Source archive changed")
        path.write_bytes(blob)
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA:
        raise ValueError("Unexpected Delft archive")
    with ZipFile(path) as z:
        names = sorted(s for s in z.namelist() if s.endswith(".csv"))
        assert len(names) == 24 and sum("_BAD" in s for s in names) == 3
        return names


@dataclass
class Log:
    tag: str
    mode: str
    path: str
    bad: bool
    anchors: np.ndarray
    events: pd.DataFrame
    times: np.ndarray
    truth: np.ndarray
    edges: np.ndarray
    raw_count: int
    rejected: int


@lru_cache(maxsize=24)
def read(folder, name):
    with ZipFile(Path(folder) / "delft.zip") as z:
        text = z.read("UWB dataset/anchor_positions.yaml").decode()
        anchors = np.array(re.findall(r"[xyz]: (.*)", text), float).reshape(8, 3)
        df = pd.read_csv(z.open(name), skipinitialspace=True)
    mode, path = name.split("/")[-1][:-4].split("_")[2:4]
    tag = name.split("/")[-1][11:19].replace(":", "")
    t = df.timeTick.to_numpy(float)
    t = (t - t[0]) / 1000
    assert np.all(np.diff(t) > 0)
    truth = df[["otX", "otY", "otZ"]].to_numpy()
    values = df.iloc[:, 7:-3]
    assert all(k.startswith(mode) for k in values)
    # Channels are sample-and-hold. Do not count repeated rows as new ranges.
    v = values.to_numpy()
    previous = pd.DataFrame(v).ffill().shift().to_numpy()
    fresh = np.isfinite(v) & (v != 0) & (v != previous)
    ii, jj = np.where(fresh)
    a = np.array([int(c[-1]) for c in values])[jj]
    y = v[ii, jj]
    if mode == "tdoa":
        b = np.array([int(c[-2]) for c in values])[jj]
        accept = np.abs(y) <= np.linalg.norm(anchors[a] - anchors[b], axis=1) + 1.
    else:
        b = np.full_like(a, -1)
        accept = (y > 0) & (y < 20)
    ev = pd.DataFrame(dict(t=t[ii], a=a, b=b, y=y))[accept]
    # Omit the first 5 and last 2 seconds uniformly, based solely on the clock.
    span = t[-1] - 7
    edges = np.linspace(5., t[-1]-2., round(span / 10.) + 1)
    return Log(tag, mode, path, "_BAD" in name, anchors, ev, t, truth, edges,
               len(y), int((~accept).sum()))


@dataclass
class Ranges:
    anchors: np.ndarray
    t: np.ndarray
    a: np.ndarray
    b: np.ndarray
    y: np.ndarray
    duration: float
    mode: str


def observations(log, section, outage):
    lo, hi = log.edges[section:section+2]
    e = log.events
    v = e[(e.t >= lo) & (e.t < hi)].copy()
    v["t"] -= lo
    if outage:
        v = v[np.abs(v.t - .5*(hi-lo)) >= .75]
    # Median per anchor/pair and 200 ms bin. Never pool across an outage.
    v = v.groupby(["a", "b", np.floor(v.t * 5).rename("bin")])[["t", "y"]].median()
    v = v.reset_index().sort_values("t", kind="stable")
    return Ranges(log.anchors, v.t.values, v.a.values, v.b.values, v.y.values, hi-lo, log.mode)


def mix(t, duration):
    q = np.clip(t * (K-1) / duration, 0., K-1.)
    left = np.minimum(q.astype(int), K-2)
    return left, (q-left)[:, None]


def interpolate(knots, query, duration):
    j, w = mix(query, duration)
    return knots[j]*(1-w) + knots[j+1]*w


class Flight:
    """A solver receives only ranges, anchor locations and clock values."""
    d = 3 * K

    def __init__(self, obs):
        self.obs = obs
        self.x0 = np.full(self.d, .5)
        self.left, self.w = mix(obs.t, obs.duration)
        self.anchor = obs.anchors[obs.a]
        self.other = None if obs.mode == "twr" else obs.anchors[obs.b]
        self.scale = ACC * (obs.duration / (K-1))**2

    @staticmethod
    def decode(z):
        return LOW + z.reshape(-1, 3) * WIDTH

    def residual(self, z):
        p = self.decode(z)
        x = p[self.left] * (1-self.w) + p[self.left+1] * self.w
        diff = x - self.anchor
        dist = np.sqrt(np.einsum("ij,ij->i", diff, diff))
        if self.other is not None:
            diff = x - self.other
            dist -= np.sqrt(np.einsum("ij,ij->i", diff, diff))
        e = (dist - self.obs.y) / SIGMA
        # Signed square-root representation of soft-L1 loss.
        robust = e * np.sqrt(2 / (np.sqrt(1 + e**2) + 1))
        motion = (p[:-2] - 2*p[1:-1] + p[2:]) / self.scale
        return np.concatenate((robust, motion.ravel()))

    def pattern(self):
        design = np.zeros((len(self.left), self.d), bool)
        design[np.arange(len(self.left))[:, None],
               self.left[:, None]*3 + np.arange(6)] = True
        smooth = np.diff(np.eye(self.d).reshape(K, 3, self.d), n=2, axis=0)
        return sparse.csr_matrix(np.vstack([design, smooth.reshape(-1, self.d) != 0]))


def truth_grid(log, section):
    """Scoring only. No clock offset search, no fitted pose alignment."""
    lo, hi = log.edges[section:section+2]
    query = lo + np.arange(0., hi-lo, .05)
    query = query[query < hi-1.e-9]
    pos = log.truth
    valid = np.isfinite(pos).all(axis=1) & (pos != 0).any(axis=1)
    times, pos = log.times[valid], pos[valid]
    j = np.searchsorted(times, query)
    ix = np.clip(j, 1, len(times)-1)
    keep = (j > 0) & (j < len(times)) & (times[ix] - times[ix-1] <= .15)
    query = query[keep]
    truth = np.column_stack([np.interp(query, times, col) for col in pos.T])
    return query-lo, truth


def kinematic(obs):
    """Constant-velocity EKF and fixed-interval RTS smoother on the same UWB bins."""
    x = np.r_[LOW + .5 * WIDTH, np.zeros(3)]
    p = np.diag([4., 4., 1., 1., 1., 1.])
    # Keep separate events at identical timestamps. Record output after the last update.
    t = np.r_[0., obs.t, obs.duration]
    n = len(t)
    xp, xf = np.empty((n, 6)), np.empty((n, 6))
    pp, pf, transitions = (np.empty((n, 6, 6)) for _ in range(3))
    eye = np.eye(3)
    for j, dt in enumerate(np.diff(t, prepend=0)):
        f = np.eye(6)
        f[:3, 3:] = dt * eye
        q = ACC**2 * np.kron([[dt**3/3, dt**2/2], [dt**2/2, dt]], eye)
        x = f @ x
        p = f @ p @ f.T + q
        xp[j], pp[j], transitions[j] = x, p, f
        if 0 < j < n-1:
            i = j-1
            u = x[:3] - obs.anchors[obs.a[i]]
            pred = np.linalg.norm(u)
            h = u / max(pred, 1.e-10)
            if obs.mode == "tdoa":
                v = x[:3] - obs.anchors[obs.b[i]]
                norm = np.linalg.norm(v)
                pred -= norm
                h -= v / max(norm, 1.e-10)
            err = obs.y[i] - pred
            ph = p[:, :3] @ h
            var = h @ ph[:3] + SIGMA**2 * np.sqrt(1 + (err/SIGMA)**2)
            x = x + ph * (err/var)
            p = p - np.outer(ph, ph) / var
            p = (p+p.T) * .5
        xf[j], pf[j] = x, p
    xs = xf.copy()
    for j in range(n-2, -1, -1):
        gain = np.linalg.solve(pp[j+1], transitions[j+1] @ pf[j]).T
        xs[j] += gain @ (xs[j+1] - xp[j+1])

    def evaluate(grid, smooth=False):
        if smooth:
            last = np.r_[np.diff(t) > 0, True]
            return np.column_stack([np.interp(grid, t[last], c) for c in xs[last, :3].T])
        k = np.searchsorted(t, grid, side="right")-1
        return xf[k, :3] + (grid-t[k])[:, None] * xf[k, 3:]

    return evaluate
