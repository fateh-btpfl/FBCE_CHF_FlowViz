"""Synthetic image sequences with a known wave speed.

The sequences were used to check the wave speed measurement, and they let you try the tool
without experimental images. A vapor layer with moving features is computed along the heated
wall(s), given defects, and drawn as frames of the stored format (8 bit, 164 by 2040).

    from fbce_flowviz import synthetic_sequence, measure_wave_speed
    s = synthetic_sequence("patches", speed=1.5, spacing=8.0, frames=200, seed=1)
    r = measure_wave_speed(s.frames, s.heated, s.reference, shuffle_test=False)
    print(s.true_speed, r.speed, r.accepted)

Three kinds of vapor layer:
  fronts    a chain of wetting fronts with one vapor patch between two fronts
  patches   separate vapor patches that enter upstream, grow and merge
  packets   a continuous interface made of wave packets that change shape as they travel

and five patterns: 'traveling', and four that do not travel along the flow and that the
measurement has to reject: 'static', 'churning' (changes in place), 'standing' (oscillates
in place) and 'two_way' (equal motion up and down the channel).

The frames are drawings, not a model of the optics or of the flow: a vapor region is
bright with a dark rim, plus fixed-pattern noise, 2% flicker and pixel noise. The accuracy
check also used measured frames displaced by a known amount. That fourth kind needs
experimental images and is not included.
"""
from dataclasses import dataclass

import numpy as np
from scipy import ndimage, signal

from .images import COLUMNS as W, MM_PER_PX, ROWS as H

X0, X1 = 10, 1950
THIRDS = ((10, 657), (657, 1303), (1303, 1950))
UPPER_WALL, CHANNEL = 29.0, 95.6          # px: upper wall row and channel height of the drawings
NOMINAL_MM_PER_PX = 0.0523                # only for the small details of the shapes, fixed in pixels
NOISE_SEED = 20261118
PATTERNS = ("traveling", "static", "churning", "standing", "two_way")
IN_PLACE = ("static", "churning", "standing")

#: Options of each kind and their default values.
OPTIONS = {
    "fronts": dict(acceleration=0.0,       # relative increase of speed over the view
                   speed_spread=0.1,       # standard deviation of the speed among fronts
                   front_share=0.2,        # length of a wetting front over the spacing; 0 = continuous layer
                   trough=0.3),            # trough over crest height of a continuous layer
    "patches": dict(acceleration=0.2, speed_spread=0.08,
                    spacing_spread=0.3,    # coefficient of variation of the spacing at the inlet
                    fill=0.75,             # patch length over spacing at the inlet
                    growth=0.5),           # relative growth of a patch over the view
    "packets": dict(families=3,            # wave trains of neighboring wavelength
                    wavelength_spread=0.1, speed_spread=0.04,
                    packet_speed=-0.1,     # packet speed over crest speed, minus 1
                    acceleration=0.2, long_wave_growth=0.7,
                    merging=0.0,           # strength of pairwise merging
                    merging_position=0.8, growth=0.5, mean_level=0.6, packet_length=3.0,
                    background=0.3, packet_interval=2.5, amplitude=0.6),
}


# ------------------------------------------------------------------ kind 1: fronts
class _Fronts:
    keys = ("x", "e", "A", "p", "q", "miss")

    def __init__(self, rng, P, cap):
        self.r, self.P, self.cap = rng, P, cap
        self.M = 3 * P["lam"] + 2 * P["v"] * (1 + P["acceleration"]) + 60
        xs, x = [], -self.M
        while x < W + self.M:
            xs.append(x)
            x += self._spacing(x)
        n = len(xs)
        self.x, self.e, self.A = np.array(xs, float), self._e(n), self._A(n)
        self.p, self.q = rng.uniform(0.6, 1.4, n), rng.uniform(0.7, 1.4, n)
        self.miss = rng.random(n) < P["p_miss"]
        self.next_gap = self._spacing(-self.M)

    def _along(self, x):
        return 1 + self.P["acceleration"] * np.clip(x, 0, X1) / X1

    def _spacing(self, x):
        return self.P["lam"] * self._along(x) * np.exp(0.15 * self.r.standard_normal())

    def _e(self, n):
        if self.P["pattern"] == "two_way":
            return self.r.choice([-1.0, 1.0], n)
        return 1 + self.P["speed_spread"] * np.clip(self.r.standard_normal(n), -2, 2)

    def _A(self, n):
        return self.cap * self.r.uniform(0.35, 0.8, n)

    def speeds(self):
        return self.P["v"] * self._along(self.x) * self.e

    def _select(self, index):
        for k in self.keys:
            setattr(self, k, getattr(self, k)[index])

    def widths(self):
        b = self.P["front_share"]
        if b <= 0 or len(self.x) < 2:
            return np.zeros(len(self.x))
        sp = np.diff(self.x)
        return b * np.r_[sp[0], 0.5 * (sp[:-1] + sp[1:]), sp[-1]]

    def step(self):
        P = self.P
        if P["pattern"] in IN_PLACE:
            return
        self.x = self.x + self.speeds()
        if P["pattern"] == "two_way":                      # periodic, so that the motion stays balanced
            self.x = (self.x + self.M) % (W + 2 * self.M) - self.M
            self._select(np.argsort(self.x))
            return
        self._select(np.argsort(self.x))
        while True:                                        # a patch squeezed between two fronts disappears
            w = self.widths()
            bad = np.where(np.diff(self.x) < 0.5 * (w[:-1] + w[1:]) + 0.15 * P["lam"])[0]
            if not len(bad):
                break
            j = bad[0]
            self.A[j] = min(self.cap, max(self.A[j], self.A[j + 1]) * 1.1)
            self._select(np.arange(len(self.x)) != j + 1)
        self._select((self.x < W + self.M) & (self.x > -self.M - 3 * P["lam"]))
        if len(self.x) == 0 or self.x.min() > -self.M + self.next_gap:
            x0 = (self.x.min() if len(self.x) else 0.0) - self.next_gap
            self.x, self.e, self.A = np.r_[x0, self.x], np.r_[self._e(1), self.e], np.r_[self._A(1), self.A]
            self.p = np.r_[self.r.uniform(0.6, 1.4), self.p]
            self.q = np.r_[self.r.uniform(0.7, 1.4), self.q]
            self.miss = np.r_[self.r.random() < P["p_miss"], self.miss]
            self.next_gap = self._spacing(-self.M)

    def layer(self, t, change=None):
        """Layer height in every column, and the columns whose vapor interior is missing."""
        P, xs = self.P, np.arange(W, dtype=float)
        h, owner = np.zeros(W, np.float32), np.full(W, -1, int)
        w, b = self.widths(), P["front_share"]
        for j in range(len(self.x) - 1):
            sa, sb = self.x[j] + w[j] / 2, self.x[j + 1] - w[j + 1] / 2
            if sb <= sa or sb < 0 or sa >= W:
                continue
            i0, i1 = max(int(np.ceil(sa)), 0), min(int(np.ceil(sb)), W)
            if i1 <= i0:
                continue
            u = (xs[i0:i1] - sa) / (sb - sa)
            A = min(self.cap, self.A[j] * np.sqrt(max(self.x[j + 1] - self.x[j], 1) / P["lam"]))
            if change is not None:
                A = A * change(j, t)
            low = 0.0 if b > 0 else P["trough"] * A
            h[i0:i1] = low + (A - low) * np.sin(np.pi * np.clip(u, 0, 1) ** self.q[j]) ** self.p[j]
            owner[i0:i1] = j
        if b <= 0:
            gap = owner < 0
            if gap.any():
                h[gap] = np.interp(xs[gap], xs[~gap], h[~gap]) if (~gap).any() else 0
        r = P["ripple"] if P["pattern"] != "two_way" else 0.0
        if r > 0:
            h = np.where(h > r + 1, h + r * np.sin(2 * np.pi * (xs - P["v"] * t) / P["lam_r"]), h)
        return h, (owner >= 0) & self.miss[np.clip(owner, 0, len(self.miss) - 1)]


def _fronts(seed, P, n, walls, cap, rng):
    v = P["v"] if P["pattern"] not in IN_PLACE else 0.0
    spread = P["speed_spread"] if P["pattern"] == "traveling" else 0.0
    P = dict(P, v=v, speed_spread=spread)
    change = {w: None for w in walls}
    if P["pattern"] in ("churning", "standing"):
        for w in walls:
            ph = rng.uniform(0, 6.3, 4000)
            if P["pattern"] == "churning":
                fr = rng.uniform(0.002, 0.05, 4000)
                change[w] = lambda j, t, ph=ph, fr=fr: (0.6 + 0.4 * np.sin(2 * np.pi * fr[j % 4000] * t + ph[j % 4000])
                                                        * (1 + 0.3 * np.sin(0.37 * t + j)))
            else:
                fr = rng.uniform(0.005, 0.3, 4000)
                change[w] = lambda j, t, ph=ph, fr=fr: 0.55 + 0.45 * np.cos(2 * np.pi * fr[j % 4000] * t + ph[j % 4000])
    chains = {w: _Fronts(np.random.default_rng([seed, k]), P, cap) for k, w in enumerate(walls)}
    return _run(chains, change, n)


# ------------------------------------------------------------------ kind 2: patches
_GAP = 0.25 / NOMINAL_MM_PER_PX           # px, smaller liquid gaps close


class _Patches:
    keys = ("x", "e", "L0", "A0", "m", "ef", "er", "ph", "miss")

    def __init__(self, rng, P, cap):
        self.r, self.P, self.cap, self.merged = rng, P, cap, False
        lam = P["lam"]
        self.M = 3 * lam * (1 + P["growth"]) + 2 * P["v"] * (1 + P["acceleration"]) + 200
        xs, x = [], -self.M
        while x < W + self.M:
            xs.append(x)
            x += self._gap()
        self._new(np.array(xs, float))
        self.next_gap = self._gap()
        self.since = xs[0] + self.M
        if P["pattern"] == "two_way":
            self.e = rng.choice([-1.0, 1.0], len(self.x))
        self._merge()

    def _gap(self):
        k = 1.0 / self.P["spacing_spread"] ** 2
        return max(self.r.gamma(k, self.P["lam"] / k), 2.0 * _GAP + 4)

    def _new(self, xs):
        n, r, P = len(xs), self.r, self.P
        self.x = xs
        self.e = 1 + P["speed_spread"] * np.clip(r.standard_normal(n), -2, 2)
        self.L0 = np.maximum(P["fill"] * P["lam"] * r.uniform(0.8, 1.2, n), 4.0)
        self.A0 = self.cap * r.uniform(0.3, 0.75, n)
        self.m, self.ef, self.er = r.uniform(1.5, 4.0, n), r.uniform(0.25, 0.8, n), r.uniform(0.25, 0.8, n)
        self.ph = r.uniform(0, 2 * np.pi, n)
        self.miss = r.random(n) < P["p_miss"]

    def _select(self, index):
        for k in self.keys:
            setattr(self, k, getattr(self, k)[index])

    def _enter(self, x0):
        old = {k: getattr(self, k) for k in self.keys}
        self._new(np.array([x0]))
        for k in self.keys:
            setattr(self, k, np.r_[getattr(self, k), old[k]])

    def _growth(self, x):
        return 1 + self.P["growth"] * np.clip(x, 0, X1) / X1

    def lengths(self):
        return self.L0 * self._growth(self.x)

    def speeds(self):
        P = self.P
        if P["pattern"] in IN_PLACE:
            return np.zeros(len(self.x))
        if P["pattern"] == "two_way":
            return P["v"] * self.e
        return P["v"] * (1 + P["acceleration"] * np.clip(self.x, 0, X1) / X1) * self.e

    def _merge(self):
        if self.P["pattern"] != "traveling" and self.merged:
            return
        self._select(np.argsort(self.x, kind="stable"))
        while len(self.x) > 1:
            L = self.lengths()
            front, rear = self.x + L / 2, self.x - L / 2
            bad = np.where(rear[1:] - front[:-1] < _GAP)[0]
            if not len(bad):
                break
            j = bad[0]
            lo, hi = min(rear[j], rear[j + 1]), max(front[j], front[j + 1])
            keep, drop = (j, j + 1) if L[j] >= L[j + 1] else (j + 1, j)
            height = max(self.A0[j], self.A0[j + 1]) * 1.05
            middle = 0.5 * (lo + hi)
            if self.P["pattern"] != "two_way":
                self.e[keep] = (L[j] * self.e[j] + L[j + 1] * self.e[j + 1]) / (L[j] + L[j + 1])
            self.x[keep] = middle
            self.L0[keep] = (hi - lo) / self._growth(np.array([middle]))[0]
            self.A0[keep] = min(self.cap, height)
            self._select(np.arange(len(self.x)) != drop)
        self.merged = True

    def step(self):
        P = self.P
        if P["pattern"] in IN_PLACE:
            if P["pattern"] == "churning":
                self.x = self.x + self.r.normal(0, 1.0, len(self.x))
            return
        self.x = self.x + self.speeds()
        if P["pattern"] == "two_way":
            self.x = (self.x + self.M) % (W + 2 * self.M) - self.M
            self._select(np.argsort(self.x, kind="stable"))
            return
        self._merge()
        self._select(self.x - self.lengths() / 2 < W + self.M)
        self.since += P["v"]
        while self.since >= self.next_gap:
            self.since -= self.next_gap
            self._enter(-self.M + self.since)
            self.next_gap = self._gap()
        self._merge()

    def layer(self, t, change=None):
        P, xs = self.P, np.arange(W, dtype=float)
        h, owner = np.zeros(W, np.float32), np.full(W, -1, int)
        L, A = self.lengths(), np.minimum(self.cap, self.A0 * np.sqrt(self._growth(self.x)))
        if change is not None:
            cl, ca = change(t)
            L, A = L * cl[:len(L)], A * ca[:len(A)]
        for j in range(len(self.x)):
            if A[j] <= 0 or L[j] <= 1:
                continue
            a, b = self.x[j] - L[j] / 2, self.x[j] + L[j] / 2
            if b < 0 or a >= W:
                continue
            i0, i1 = max(int(np.ceil(a)), 0), min(int(np.floor(b)) + 1, W)
            if i1 <= i0:
                continue
            s = np.clip(2 * (xs[i0:i1] - self.x[j]) / L[j], -1, 1)
            hj = A[j] * np.clip(1 - np.abs(s) ** self.m[j], 0, 1) ** np.where(s > 0, self.ef[j], self.er[j])
            if P["ripple"] > 0:
                wave = P["ripple"] * np.sin(2 * np.pi * (xs[i0:i1] - self.x[j]) / P["lam_r"] + self.ph[j])
                hj = np.where(hj > P["ripple"] + 1, hj + wave, hj)
            top = hj > h[i0:i1]
            h[i0:i1] = np.where(top, hj, h[i0:i1]).astype(np.float32)
            owner[i0:i1] = np.where(top & (hj > 0), j, owner[i0:i1])
        missing = (owner >= 0) & self.miss[np.clip(owner, 0, max(len(self.miss) - 1, 0))] if len(self.miss) else np.zeros(W, bool)
        return h, missing


def _patches(seed, P, n, walls, cap, rng):
    pattern = P["pattern"]
    if pattern != "traveling":
        P = dict(P, acceleration=0.0, speed_spread=0.0, growth=0.0)
    chains = {w: _Patches(np.random.default_rng([seed, 11, k]), dict(P), cap) for k, w in enumerate(walls)}
    if pattern == "traveling":                             # let merging settle before the first frame
        for _ in range(int(min(1500, (W + 400) / max(P["v"], 1.0)))):
            for c in chains.values():
                c.step()
    change = {w: None for w in walls}
    if pattern in ("churning", "standing"):
        m = 6000
        for k, w in enumerate(walls):
            r = np.random.default_rng([seed, 13, k])
            if pattern == "churning":
                rho, state = r.uniform(0.9, 0.99, m), [np.ones(m), np.ones(m)]

                def f(t, state=state, rho=rho, r=r):
                    for i in range(2):
                        state[i] = 1 + rho * (state[i] - 1) + np.sqrt(1 - rho ** 2) * 0.35 * r.standard_normal(m)
                    a = np.clip(state[1], 0, 1.3)
                    return np.clip(state[0], 0.3, 1.4), np.where(a < 0.15, 0.0, a)
                change[w] = f
            else:
                fr, ph = r.uniform(0.005, 0.3, m), r.uniform(0, 2 * np.pi, m)
                change[w] = lambda t, fr=fr, ph=ph: (0.8 + 0.2 * np.cos(2 * np.pi * fr * t + ph),
                                                     0.55 + 0.45 * np.cos(2 * np.pi * fr * t + ph))
    return _run(chains, change, n)


def _run(chains, change, n):
    """Advance fronts or patches frame by frame; returns heights, missing columns, true speeds."""
    h = {w: np.zeros((n, W), np.float32) for w in chains}
    missing = {w: np.zeros((n, W), bool) for w in chains}
    x, v = [], []
    for t in range(n):
        for w, c in chains.items():
            if t > 0:
                c.step()
            h[w][t], missing[w][t] = c.layer(t, change[w])
            x.append(c.x.copy())
            v.append(c.speeds())
    return h, missing, np.concatenate(x), np.concatenate(v)


# ------------------------------------------------------------------ kind 3: packets
_FINE = 4                                  # points per px for the crest search
_XF = np.arange(W * _FINE) / _FINE


class _Packets:
    def __init__(self, r, P, n):
        self.P, m = P, P["pattern"]
        K = int(P["families"])
        K += K % 2 if m == "two_way" else 0
        lam, v = P["lam"], P["v"]
        d = r.uniform(-P["wavelength_spread"], P["wavelength_spread"], K)
        d[0] = 0.0
        self.K, self.k = K, 2 * np.pi / lam * (1 + d)
        c = v * (1 + P["speed_spread"] * np.clip(r.standard_normal(K), -2, 2))
        c[0] = v
        self.way = np.where(np.arange(K) % 2 == 0, 1.0, -1.0) if m == "two_way" else np.ones(K)
        self.om = self.k * c
        self.cg = c * np.clip(1 + P["packet_speed"] + r.uniform(-0.1, 0.1, K), 0.5, 1.4)
        a = r.uniform(0.5, 1.0, K)
        a[0] = max(a[0], a.max())
        self.a = a / a.sum()
        self.phi, self.phis = r.uniform(0, 2 * np.pi, K), r.uniform(0, 2 * np.pi)
        forward = m == "traveling"
        self.beta = -P["long_wave_growth"] * d / max(P["wavelength_spread"], 1e-6) if forward else np.zeros(K)
        self.sig = P["packet_length"] * lam / self.cg
        self.s, self.merging = (P["acceleration"], P["merging"]) if forward else (0.0, 0.0)
        self.xm, self.wm = P["merging_position"] * X1, r.uniform(0.05, 0.15) * X1
        far = self._stretched(np.array([W + 50.0]))[0]
        self.start = []
        for j in range(K):                                 # times at which packets enter
            st = self.sig[j]
            lo = -far / self.cg[j] - 5 * st if self.way[j] > 0 else -5 * st
            hi = n + 5 * st if self.way[j] > 0 else n + far / self.cg[j] + 5 * st
            ts = [lo + r.uniform(0, P["packet_interval"] * st)]
            while ts[-1] < hi:
                ts.append(ts[-1] + st * P["packet_interval"] * r.uniform(0.6, 1.4))
            self.start.append(np.array(ts))
        if m == "churning":
            rho, step = r.uniform(0.85, 0.98), r.uniform(0.05, 0.4)
            self.size, self.walk = [np.ones((n, len(ts))) for ts in self.start], np.zeros((n, K))
            for t in range(1, n):
                for j in range(K):
                    s = self.size[j]
                    s[t] = np.clip(1 + rho * (s[t - 1] - 1) + np.sqrt(1 - rho ** 2) * 0.5 * r.standard_normal(s.shape[1]), 0, 2)
                self.walk[t] = self.walk[t - 1] + step * r.standard_normal(K)
        if m == "standing":
            self.osc, self.psi = 2 * np.pi * r.uniform(0.005, 0.3, K), r.uniform(0, 2 * np.pi, K)
        self.frozen = float(r.uniform(0, n)) if m in IN_PLACE else None

    def _stretched(self, x):
        return np.asarray(x, float) if self.s < 1e-6 else (X1 / self.s) * np.log1p(self.s * np.asarray(x, float) / X1)

    def height(self, x, t):
        """Interface height (negative: wall wetted) and phase of the first wave train."""
        x, m, P = np.asarray(x, float), self.P["pattern"], self.P
        xi, te = self._stretched(x), t if self.frozen is None else self.frozen
        inside = np.clip(x, 0, X1)
        total = np.zeros_like(x)
        for j in range(self.K):
            z = ((te - self.way[j] * xi / self.cg[j])[:, None] - self.start[j][None, :]) / self.sig[j]
            g = np.exp(-0.5 * z * z)
            i = int(min(max(round(t), 0), len(self.walk) - 1)) if m == "churning" else 0
            if m == "churning":
                g = g * self.size[j][i][None, :]
            envelope = P["background"] + g.sum(1)
            if m == "static":
                phase = self.om[j] * te - self.k[j] * xi + self.phi[j]
            elif m == "churning":
                phase = -self.k[j] * xi + self.phi[j] + self.walk[i, j]
            elif m == "standing":
                phase = -self.k[j] * xi + self.phi[j]
            else:
                phase = self.way[j] * self.om[j] * t - self.k[j] * xi + self.phi[j]
            carrier = np.cos(phase) * np.cos(self.osc[j] * t + self.psi[j]) if m == "standing" else np.cos(phase)
            total += self.a[j] * np.exp(self.beta[j] * inside / X1) * envelope * carrier
            if j == 0:
                envelope1, phase1 = envelope, phase
        if self.merging > 0:
            ramp = self.merging / (1 + np.exp(-(x - self.xm) / self.wm))
            total += ramp * envelope1 * np.cos(phase1 / 2 + self.phis)
        return (1 + P["growth"] * inside / X1) * (P["mean_level"] + total), phase1

    def crest_speed(self, x, t):
        dx, dt = 0.25, 0.05
        f = lambda x, t: self.height(x, t)[0]
        exx = (f(x + dx, t) - 2 * f(x, t) + f(x - dx, t)) / dx ** 2
        later = (f(x + dx, t + dt) - f(x - dx, t + dt)) / (2 * dx)
        before = (f(x + dx, t - dt) - f(x - dx, t - dt)) / (2 * dx)
        return -((later - before) / (2 * dt)) / np.where(np.abs(exx) > 1e-12, exx, np.nan)


def _crests(eta):
    e = np.maximum(eta, 0.0)
    pk, _ = signal.find_peaks(e, prominence=1.0)
    pk = pk[(pk > 0) & (pk < len(e) - 1)]
    if not len(pk):
        return np.zeros(0), pk, e
    y0, y1, y2 = e[pk - 1], e[pk], e[pk + 1]
    den = y0 - 2 * y1 + y2
    off = np.where(np.abs(den) > 1e-12, 0.5 * (y0 - y2) / np.where(den == 0, 1, den), 0.0)
    return (pk + np.clip(off, -0.5, 0.5)) / _FINE, pk, e


def _packets(seed, P, n, walls, cap, rng):
    layer = {w: _Packets(np.random.default_rng([seed, 403, k]), P, n) for k, w in enumerate(walls)}
    eta, phase = {}, {}
    for w in walls:
        both = [layer[w].height(_XF, float(t)) for t in range(n)]
        eta[w], phase[w] = np.array([b[0] for b in both]), np.array([b[1] for b in both], np.float32)
    fine = {w: eta[w].astype(np.float32) for w in walls}
    largest = max(float(fine[w][:, X0 * _FINE:X1 * _FINE].max()) for w in walls)
    scale = P["amplitude"] * cap / largest if largest > 0 else 1.0
    h, missing, flag, x, v = {}, {}, {}, [], []
    for k, w in enumerate(walls):
        fine[w] *= scale
        h[w] = np.clip(fine[w][:, ::_FINE], 0, cap).astype(np.float32)
        missing[w] = np.zeros((n, W), bool)
        for t in range(n):
            if P["p_miss"] > 0:                            # a wave keeps its missing interior while it travels
                _, pk, e = _crests(fine[w][t].astype(np.float64))
                for i in range(len(pk)):
                    lo, hi = pk[i - 1] if i > 0 else 0, pk[i + 1] if i + 1 < len(pk) else len(e) - 1
                    a = lo + int(np.argmin(e[lo:pk[i] + 1])) if i > 0 else 0
                    b = pk[i] + int(np.argmin(e[pk[i]:hi + 1])) if i + 1 < len(pk) else len(e) - 1
                    key = (k, int(np.round(phase[w][t][pk[i]] / (2 * np.pi))))
                    if key not in flag:
                        flag[key] = bool(np.random.default_rng([seed, 411, k, key[1] + 10 ** 7]).random() < P["p_miss"])
                    if flag[key]:
                        missing[w][t, int(np.ceil(a / _FINE)):int(b // _FINE) + 1] = True
            if P["pattern"] == "traveling":
                xc = _crests(eta[w][t] * scale)[0]
                xc = xc[(xc >= X0) & (xc < X1)]
                if len(xc):
                    x.append(xc)
                    v.append(layer[w].crest_speed(xc, t))
    return h, missing, np.concatenate(x) if x else np.zeros(0), np.concatenate(v) if v else np.zeros(0)


# ------------------------------------------------------------------ drawing
_ROWS = np.arange(H)[:, None]


def _ellipse(m, xc, yc, rx, ry, value):
    x0, x1 = int(max(xc - rx, 0)), int(min(xc + rx + 1, W))
    y0, y1 = int(max(yc - ry, 0)), int(min(yc + ry + 1, H))
    if x1 <= x0 or y1 <= y0:
        return
    yy, xx = np.mgrid[y0:y1, x0:x1]
    m[y0:y1, x0:x1][((xx - xc) / rx) ** 2 + ((yy - yc) / ry) ** 2 <= 1] = value


def _vapor(kind, seed, t, heights, missing, wall_rows, level, cap):
    """Vapor mask of frame t with its defects. The number of defects grows with `level`, 0 to 3."""
    walls, L = list(heights), float(level)
    if kind == "packets":
        stream = lambda i: np.random.default_rng([seed, 431, t, i])
    else:
        one = np.random.default_rng([seed, 99 if kind == "fronts" else 23, t])
        stream = lambda i: one
    m = np.zeros((H, W), bool)
    for k, w in enumerate(walls):
        h, y0 = heights[w][t].astype(float), wall_rows[w]
        if L > 0:                                          # ragged edge
            r = stream(10 + k)
            noise = ndimage.gaussian_filter1d(r.standard_normal(W), 3.0 if kind == "fronts" else r.uniform(2, 6))
            h = np.where(h > 0, np.clip(h + 0.7 * L * noise / max(noise.std(), 1e-6), 0, None), 0.0)
        rim = stream(30 + k).uniform(4, 7)
        if w == "upper":
            full = (_ROWS >= np.round(y0)[None, :]) & (_ROWS < np.round(y0 + h)[None, :])
            edge = full & (_ROWS >= np.round(y0 + h - rim)[None, :])
        else:
            full = (_ROWS <= np.round(y0)[None, :]) & (_ROWS > np.round(y0 - h)[None, :])
            edge = full & (_ROWS <= np.round(y0 - h + rim)[None, :])
        m |= np.where(missing[w][t][None, :], edge, full)
        if kind == "patches":                              # vapor where there is none
            r = stream(0)
            for _ in range(r.poisson(0.5 * L / 2)):
                x0, length, height = int(r.integers(X0, X1)), int(r.integers(10, 81)), r.uniform(5, 0.8 * cap)
                part = slice(x0, min(x0 + length, W))
                y = y0[part]
                m[:, part] |= ((_ROWS >= np.round(y)[None, :]) & (_ROWS < np.round(y + height)[None, :]) if w == "upper"
                               else (_ROWS <= np.round(y)[None, :]) & (_ROWS > np.round(y - height)[None, :]))
    upper, lower = wall_rows["upper"], wall_rows["lower"]
    r = stream(40)
    for _ in range(r.poisson(4 * L)):                      # holes in the vapor
        x0, w = r.integers(X0, X1), walls[r.integers(len(walls))]
        height = heights[w][t][x0]
        if height < 4:
            continue
        yc = upper[x0] + r.uniform(0.2, 0.9) * height if w == "upper" else lower[x0] - r.uniform(0.2, 0.9) * height
        _ellipse(m, x0, yc, r.uniform(2, 8), r.uniform(2, 6), False)
    r = stream(41)
    for _ in range(r.poisson(3 * L)):                      # detached bubbles
        x0 = r.integers(X0, X1)
        if r.random() < 0.3:
            w = walls[r.integers(len(walls))]
            yc = upper[x0] + r.uniform(1, 6) if w == "upper" else lower[x0] - r.uniform(1, 6)
        else:
            yc = r.uniform(upper[x0] + 5, lower[x0] - 5)
        _ellipse(m, x0, yc, r.uniform(3, 12), r.uniform(3, 8), True)
    if kind == "patches":                                  # stretches without any vapor
        r = stream(0)
        for _ in range(r.poisson(0.5 * L / 2)):
            x0, length = int(r.integers(X0, X1)), int(r.integers(10, 61))
            m[:, x0:min(x0 + length, W)] = False
    if L > 0:                                              # single wrong pixels
        flip = stream(42).random((H, W)) < 5e-4 * L
        m ^= flip & (_ROWS > np.round(upper)[None, :]) & (_ROWS < np.round(lower)[None, :])
    return m


def _draw(vapor, outside):
    image = np.where(vapor, 1.25, 1.0).astype(np.float32)
    image[vapor & ~ndimage.binary_erosion(vapor, iterations=2)] = 1.25 * 0.7
    image[outside] = 0.5
    return ndimage.gaussian_filter(image, 1.0)


def _camera(image, rng):
    image = image * (1 + 0.02 * rng.uniform(-1, 1))
    return np.clip(np.round(np.float32(160.0) * image + rng.normal(0, 2.0, image.shape)), 0, 255).astype(np.uint8)


# ------------------------------------------------------------------ public functions
@dataclass
class SyntheticSequence:
    frames: np.ndarray             #: (n, 164, 2040), 8 bit
    reference: np.ndarray          #: liquid-only frame, or None
    heated: str                    #: 'upper' or 'both'
    true_speed: float              #: m/s; 0 for a pattern that does not travel
    true_px_per_frame: float
    frame_numbers: np.ndarray


def sequence_in_pixels(kind, px_per_frame, spacing_px, frame_numbers, heated="upper", pattern="traveling", defects=1,
                       seed=0, reference=True, **options):
    """`synthetic_sequence` with speed in px/frame and spacing in px. true_speed is not filled in."""
    if kind not in OPTIONS or pattern not in PATTERNS or heated not in ("upper", "both"):
        raise ValueError(f"kind: {sorted(OPTIONS)}; pattern: {PATTERNS}; heated: 'upper' or 'both'")
    unknown = set(options) - set(OPTIONS[kind])
    if unknown:
        raise ValueError(f"unknown options {sorted(unknown)}; '{kind}' has {sorted(OPTIONS[kind])}")
    numbers = np.asarray(frame_numbers, int)
    n = int(numbers[-1] - numbers[0] + 1)
    walls = ("upper", "lower") if heated == "both" else ("upper",)
    cap = CHANNEL / 2 - 4 if heated == "both" else CHANNEL - 8
    P = dict(OPTIONS[kind], **options, v=px_per_frame, lam=spacing_px, pattern=pattern, p_miss=0.05 * float(defects))
    if kind == "packets":
        shape_rng, wall_rng = np.random.default_rng([seed, 401]), np.random.default_rng([seed, 421])
    else:
        shape_rng = wall_rng = np.random.default_rng(seed if kind == "fronts" else [seed, 7])
        P.update(ripple=float(shape_rng.uniform(0, 2)), lam_r=float(shape_rng.uniform(0.5, 1.5) / NOMINAL_MM_PER_PX))
    slope = shape_rng.uniform(-0.002, 0.002) * np.arange(W)
    true_rows = {"upper": UPPER_WALL + slope, "lower": UPPER_WALL + CHANNEL + slope}
    make = {"fronts": _fronts, "patches": _patches, "packets": _packets}[kind]
    heights, missing, x, v = make(seed, P, n, walls, cap, shape_rng)
    d = float(defects)
    drawn = {w: true_rows[w] + wall_rng.uniform(-d, d) + wall_rng.uniform(-0.5, 0.5) * d * (np.arange(W) - W / 2) / W
             for w in ("upper", "lower")}
    outside = (_ROWS < np.round(drawn["upper"])[None, :]) | (_ROWS > np.round(drawn["lower"])[None, :])

    rng = np.random.default_rng([NOISE_SEED, 13, seed])
    pattern_noise = 1 + 0.03 * ndimage.gaussian_filter(rng.standard_normal((H, W)), 2.0) / 0.141
    frames = np.empty((len(numbers), H, W), np.uint8)
    for i, t in enumerate(numbers - numbers[0]):
        m = _vapor(kind, seed, int(t), heights, missing, true_rows, defects, cap)
        frames[i] = _camera(_draw(m, outside) * pattern_noise, rng)
    ref = None
    if reference:
        empty = _draw(np.zeros((H, W), bool), outside) * pattern_noise
        ref = np.max([_camera(empty, rng) for _ in range(4)], axis=0)
    true = 0.0
    if pattern == "traveling":                             # mean over the three thirds of the view
        thirds = [v[(x >= a) & (x < b) & np.isfinite(v)] for a, b in THIRDS]
        true = float(np.nanmean([float(q.mean()) if len(q) else np.nan for q in thirds]))
    return SyntheticSequence(frames, ref, heated, float("nan"), true, numbers)


def synthetic_sequence(kind="patches", speed=1.5, spacing=8.0, frames=200, heated="upper", pattern="traveling",
                       defects=1, seed=0, reference=True, frame_rate=2000.0, **options):
    """Draw a sequence with a known speed.

    speed in m/s and spacing in mm are the nominal values that go into the drawing. The features
    accelerate, merge and differ in speed, so compare a measurement with `true_speed`, the mean
    speed of the features in the view. defects: 0 (none) to 3 (many). reference=False leaves out
    the liquid-only frame, as for a run without frames at low heat flux. For the options of each
    kind see OPTIONS.
    """
    s = sequence_in_pixels(kind, speed / (MM_PER_PX * 1e-3 * frame_rate), spacing / MM_PER_PX, np.arange(frames),
                           heated, pattern, defects, seed, reference, **options)
    s.true_speed = s.true_px_per_frame * MM_PER_PX * 1e-3 * frame_rate
    return s


def random_settings(kind, rng):
    """Settings for `synthetic_sequence` drawn from the ranges of the published accuracy check."""
    u = rng.uniform
    s = dict(kind=kind, speed=float(np.exp(u(np.log(0.1), np.log(6.5)))), spacing=float(np.exp(u(np.log(1.6), np.log(36.0)))),
             defects=int(rng.integers(0, 4)))
    if kind == "fronts":
        s.update(acceleration=u(0, 0.5), speed_spread=u(0, 0.12), front_share=float(rng.choice([0.0, 0.1, 0.2, 0.3])))
    elif kind == "patches":
        fill = u(0.45, 0.85)
        s.update(acceleration=u(0, 0.5), speed_spread=u(0, 0.12), spacing_spread=u(0.1, 0.5), fill=fill,
                 growth=u(0, max(0.0, 0.95 / fill - 1)))
    else:
        s.update(families=int(rng.integers(2, 5)), wavelength_spread=u(0.03, 0.2), speed_spread=u(0, 0.08),
                 packet_speed=u(-0.3, 0.2), acceleration=u(0, 0.4), long_wave_growth=u(0, 1.5),
                 merging=u(0, 0.9) if rng.random() < 0.5 else 0.0, merging_position=u(0.2, 1.2), growth=u(0, 1.0),
                 mean_level=u(-0.1, 1.4), packet_length=u(1.5, 5.0), background=u(0.15, 0.6),
                 packet_interval=u(1.5, 4.0), amplitude=u(0.35, 0.85))
    return s
