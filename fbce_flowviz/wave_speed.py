"""Interfacial wave speed from a high-speed sequence.

1. Every frame is divided by a reference image, and the grey level is read along four lines
   at a fixed distance from each heated wall. Stacked in time, each line gives a space-time
   image in which a traveling wave is an inclined stripe (`space_time`).
2. The shift of windows of 256 columns between frames 1, 2, 4 and 8 apart is found by
   cross-correlation. The speed of the sequence is the median over all windows, lines and
   time blocks (`measure_space_time`).
3. The speed is accepted only if every acceptance test is passed. A sequence that fails has
   no measured speed; do not use the number that comes with it.

    from fbce_flowviz import load_sequence, measure_wave_speed
    frames, numbers = load_sequence("folder_with_frames")
    result = measure_wave_speed(frames, heated="both", frame_numbers=numbers, frame_rate=2000)
    print(result.accepted, result.speed, result.tests)

All filter sizes and limits are fixed in pixels and frames. They were set once, at a nominal
scale of 0.054 mm/px; the image scale of the package enters only in the conversion to m/s.
"""
import os
import re
from dataclasses import dataclass

import numpy as np
from scipy import ndimage, signal

from .images import COLUMNS, MM_PER_PX, ROWS, VIEW, heated_walls, load_frame, robust_line

FIRST, LAST = 10, VIEW                    # analyzed columns, 10 to 1949
NOMINAL_MM_PER_PX = 0.054
# space-time images
LINE_OFFSETS = (6, 11, 19, 28)            # px from the heated wall, about 0.3, 0.6, 1.0 and 1.5 mm
LINE_HALF_HEIGHT = 2                      # mean of 5 rows
SMOOTHING, INTERFACE_MARGIN, RIM_CONTRAST = 1.5, 3, 0.20
MAX_WALL_SHIFT = 4.0                      # px, reference against sequence
# time blocks
BLOCK, SHORTEST_BLOCK = 200, 30
# cross-correlation
WINDOW, WINDOW_STEP, MAX_SHIFT, LAGS = 256, 128, 400, (1, 2, 4, 8)
# two-dimensional Fourier estimate
FOURIER_WINDOW, FOURIER_STEP = 512, 256
FOURIER_SPEEDS = np.arange(-200.0, 200.0 + 1e-9, 0.05)          # px/frame
# feature spacing
SPACING_RANGE = (1.0 / NOMINAL_MM_PER_PX, 55.0 / NOMINAL_MM_PER_PX)
SPACING_CLEAR = (1.1 / NOMINAL_MM_PER_PX, 50.0 / NOMINAL_MM_PER_PX)
# acceptance tests
TRAVEL_SCORE, SHUFFLES, SHUFFLE_PERCENTILE, METHOD_DIFFERENCE = 54.0, 100, 99, 0.20
TRAVEL_SEED, SHUFFLE_SEED = 20261114, 20261112


# ------------------------------------------------------------------ input
def load_sequence(folder, first=None, last=None):
    """Read the frames of a folder in the order of the last number in the file name.

    Returns the frames (n, 164, 2040) and their numbers. A gap in the numbers splits the
    sequence into blocks, so a missing frame is not a problem if the numbers are kept.
    """
    found = {}
    for name in os.listdir(folder):
        m = re.search(r"(\d+)\.(?:tiff?|png|bmp)$", name, re.I)
        if m and (first is None or int(m[1]) >= first) and (last is None or int(m[1]) <= last):
            if int(m[1]) in found:
                raise ValueError(f"two files end in the number {m[1]}: {found[int(m[1])]} and {name}")
            found[int(m[1])] = name
    if not found:
        raise FileNotFoundError(f"no numbered image files in {folder}")
    numbers = np.array(sorted(found))
    return np.stack([load_frame(os.path.join(folder, found[k])) for k in numbers]), numbers


# ------------------------------------------------------------------ space-time images
def _wall_lines(image):
    image = image[:, :LAST]
    g = ndimage.sobel(ndimage.gaussian_filter(image, 1.2), axis=0)
    n = image.shape[0]
    x = np.arange(FIRST, LAST, dtype=float)
    upper = 2 + np.argmax(g[2:48, FIRST:LAST], axis=0)
    lower = n - 48 + np.argmin(g[n - 48:n - 2, FIRST:LAST], axis=0)
    return robust_line(x, upper.astype(float)), robust_line(x, lower.astype(float))


@dataclass
class SpaceTime:
    """Input of the speed measurement."""
    lines: np.ndarray        #: grey level ratio (walls, 4 lines, frames, 1950 columns)
    interface: np.ndarray    #: distance of the dark interface from the wall, px (walls, frames, 1950); 0 = none
    walls: tuple             #: 'upper' and/or 'lower'
    normalization: str       #: 'reference' or 'temporal median'
    upper_row: np.ndarray    #: row of the upper wall in each of the 2040 columns
    lower_row: np.ndarray


def space_time(frames, heated="both", reference=None):
    """Space-time images of a sequence, `frames` (n, 164, 2040) as 8-bit grey levels.

    reference: frames of the lowest heat flux steps of the same run (one frame, or up to
    four of them, combined by the largest value of each pixel). Without it, or if the walls
    are not in the same place as in the sequence, the temporal median of the sequence is used.
    """
    frames = np.asarray(frames)
    if frames.ndim != 3 or frames.shape[1:] != (ROWS, COLUMNS):
        raise ValueError(f"frames have shape {frames.shape}, expected (n, {ROWS}, {COLUMNS})")
    walls = heated_walls(heated)
    brightest = frames.max(0).astype(np.float32)
    lines = _wall_lines(brightest)
    ref, normalization = None, "temporal median"
    if reference is not None:
        r = np.asarray(reference)
        r = (r.max(0) if r.ndim == 3 else r).astype(np.float32)
        if r.shape != (ROWS, COLUMNS):
            raise ValueError(f"reference has shape {r.shape}, expected ({ROWS}, {COLUMNS})")
        ref_lines = _wall_lines(r)
        x = np.arange(FIRST, LAST)
        shift = max(np.max(np.abs((p[0] - q[0]) * x + p[1] - q[1])) for p, q in zip(ref_lines, lines))
        if shift <= MAX_WALL_SHIFT:
            ref, lines, normalization = r, ref_lines, "reference"
    if ref is None:
        ref = np.median(frames, axis=0).astype(np.float32)
    ref = np.clip(ref, 1, None)[:, :VIEW]
    x = np.arange(COLUMNS, dtype=float)
    upper, lower = (a * x + b for a, b in lines)
    middle = 0.5 * (upper + lower)

    row = np.arange(ROWS)[:, None]
    columns = np.arange(VIEW)
    near = lambda y: np.round(y[:VIEW]).astype(int)
    geometry = []
    for wall in walls:
        m = INTERFACE_MARGIN
        if wall == "upper":
            y0, sign, lo = near(upper), 1, near(upper) + m
            hi = near(middle) - 2 if len(walls) == 2 else near(lower) - m
        else:
            y0, sign, hi = near(lower), -1, near(lower) - m
            lo = near(middle) + 2 if len(walls) == 2 else near(upper) + m
        geometry.append((y0, sign, (row >= lo) & (row <= hi)))

    n = frames.shape[0]
    grey = np.zeros((len(walls), len(LINE_OFFSETS), n, VIEW), np.float16)
    interface = np.zeros((len(walls), n, VIEW), np.float16)
    for t in range(n):
        ratio = frames[t, :, :VIEW].astype(np.float32) / ref
        smooth = ndimage.gaussian_filter(ratio, SMOOTHING)
        for w, (y0, sign, inside) in enumerate(geometry):
            for i, offset in enumerate(LINE_OFFSETS):
                total = np.zeros(VIEW, np.float32)
                for k in range(-LINE_HALF_HEIGHT, LINE_HALF_HEIGHT + 1):
                    total += ratio[np.clip(y0 + sign * offset + k, 0, ROWS - 1), columns]
                grey[w, i, t] = total / (2 * LINE_HALF_HEIGHT + 1)
            darkest = np.argmin(np.where(inside, smooth, np.inf), axis=0)
            bright = np.nanpercentile(np.where(inside, smooth, np.nan), 90, axis=0)
            contrast = 1.0 - smooth[darkest, columns] / np.clip(bright, 1e-3, None)
            distance = np.abs(darkest - y0).astype(np.float32)
            distance[contrast < RIM_CONTRAST] = 0.0
            interface[w, t] = distance
    return SpaceTime(grey, interface, walls, normalization, upper, lower)


def time_blocks(frame_numbers):
    """Blocks of up to 200 frames without a gap; a remainder is kept if it has 30 frames or more."""
    numbers = np.asarray(frame_numbers)
    gap = np.where(np.diff(numbers) != 1)[0]
    out = []
    for s, e in zip(np.r_[0, gap + 1], np.r_[gap + 1, len(numbers)]):
        out += [(b, min(b + BLOCK, e)) for b in range(s, e, BLOCK) if min(b + BLOCK, e) - b >= SHORTEST_BLOCK]
    return out


def _prepare(s):
    """Remove the stationary pattern (temporal mean of each column) and scale to unit deviation."""
    s = s.astype(np.float32)
    s = s - s.mean(0, keepdims=True)
    sd = s.std()
    return s / (sd if sd > 0 else 1.0)


# ------------------------------------------------------------------ cross-correlation
_HANN = np.hanning(WINDOW).astype(np.float32)


def _shift(s, lag, a0, search=None):
    """Shift in px of window a0 to a0 + 256 after `lag` frames, and its correlation."""
    a1 = a0 + WINDOW
    lowest, highest = max(-MAX_SHIFT, FIRST - a0), min(MAX_SHIFT, LAST - a1)
    a, b = s[:-lag, a0:a1] * _HANN, s[lag:, a0 + lowest:a1 + highest]
    n = b.shape[1] - WINDOW + 1
    size = 1 << int(np.ceil(np.log2(b.shape[1] + WINDOW)))
    raw = np.fft.irfft((np.conj(np.fft.rfft(a, size, axis=1)) * np.fft.rfft(b, size, axis=1)).sum(0), size)[:n]
    energy_a = float(((s[:-lag, a0:a1] * np.sqrt(_HANN)) ** 2).sum())
    energy_b = np.fft.irfft(np.conj(np.fft.rfft(_HANN, size)) * np.fft.rfft((b ** 2).sum(0), size), size)[:n]
    rho = raw / np.sqrt(np.clip(energy_a * energy_b, 1e-12, None))
    if search is None:
        j = int(np.argmax(rho))
    else:
        inside = np.abs(lowest + np.arange(n) - search[0]) <= search[1]
        if not inside.any():
            return np.nan, np.nan
        j = int(np.argmax(np.where(inside, rho, -np.inf)))
    if j == 0 or j == n - 1 or not (rho[j] >= rho[j - 1] and rho[j] >= rho[j + 1]):
        return np.nan, float(rho[j])
    curvature = rho[j - 1] - 2 * rho[j] + rho[j + 1]
    shift = lowest + j + (0.5 * (rho[j - 1] - rho[j + 1]) / curvature if curvature != 0 else 0.0)
    return (np.nan if abs(shift) >= MAX_SHIFT - 16 else shift), float(rho[j])


def _window_starts():
    return range(FIRST, LAST - WINDOW + 1, WINDOW_STEP)


def correlation_speeds(s):
    """Speed of each window in px/frame, for one prepared block (frames, 1950).

    The shift found at one lag limits the search at the next, so a long lag cannot lock onto
    the neighboring wave. A window needs at least two lags.
    """
    lags = [t for t in LAGS if t <= max(1, s.shape[0] // 4)]
    out = []
    for a0 in _window_starts():
        found, v = [], None
        for lag in lags:
            if lag > 1 and v is None:
                break
            d, rho = _shift(s, lag, a0, None if v is None else (v * lag, 4.0 + 0.25 * lag * abs(v)))
            if np.isfinite(d):
                found.append((lag, d, max(rho, 1e-3)))
                t, x = (np.array([f[i] for f in found], float) for i in (0, 1))
                v = float(np.sum(t * x) / np.sum(t * t))
        if len(found) >= 2:
            t, x, w = (np.array([f[i] for f in found], float) for i in range(3))
            out.append(float(np.sum(w * t * x) / np.sum(w * t * t)))
        else:
            out.append(np.nan)
    return out


def _first_lag_correlation(blocks):
    r = [_shift(s, 1, a0)[1] for s in blocks for a0 in _window_starts()]
    r = [v for v in r if np.isfinite(v)]
    return float(np.mean(r)) if r else np.nan


# ------------------------------------------------------------------ second estimate: Fourier transform
def fourier_speeds(s):
    """Speed of each 512-column window from the two-dimensional Fourier transform, px/frame."""
    n = s.shape[0]
    if n < 16:
        return []
    f = np.fft.rfft(s[:, FIRST:LAST], axis=1)
    amplitude = np.sqrt((np.abs(f) ** 2).mean(0, keepdims=True))
    s = s.copy()
    s[:, FIRST:LAST] = np.fft.irfft(f / np.clip(amplitude, 1e-9, None), LAST - FIRST, axis=1)
    taper = np.hanning(n)[:, None] * 1.0
    k = np.fft.rfftfreq(FOURIER_WINDOW)
    ks = np.where((k >= 2.0 / FOURIER_WINDOW) & (k <= NOMINAL_MM_PER_PX))[0]
    freq = np.fft.fftshift(np.fft.fftfreq(n))
    want = (-FOURIER_SPEEDS[:, None] * k[ks][None, :] + 0.5) % 1.0 - 0.5     # f = -v k, with aliasing
    position = (want - freq[0]) / (freq[1] - freq[0])
    i0 = np.floor(position).astype(int)
    part = position - i0
    column = np.arange(len(ks))[None, :]
    out = []
    for a0 in range(FIRST, LAST - FOURIER_WINDOW + 1, FOURIER_STEP):
        a = s[:, a0:a0 + FOURIER_WINDOW] * taper * np.hanning(FOURIER_WINDOW)[None, :]
        p = np.abs(np.fft.fft(np.fft.rfft(a, axis=1), axis=0)) ** 2
        p[0, :] = 0.0
        p = p[:, ks]
        p = np.fft.fftshift(p / np.clip(p.sum(0, keepdims=True), 1e-20, None), axes=0)
        score = (p[i0 % n, column] * (1 - part) + p[(i0 + 1) % n, column] * part).mean(1)
        out.append(float(FOURIER_SPEEDS[int(np.argmax(score))]))
    return out


# ------------------------------------------------------------------ test 1: does anything travel?
_N = LAST - FIRST
_K = np.fft.rfftfreq(_N)[2:102]                                  # wavelengths of about 1 to 50 mm
_TRAVEL_SPEEDS = np.exp(np.arange(0.0, np.log(90.0) + 1e-9, np.log(1.04)))      # 1 to 90 px/frame
_WEDGE = 1.25
_wedges = {}


def _wedge_matrices(n):
    """For every speed: which (frequency, wavenumber) bins lie within a factor 1.25 of it, each way."""
    if n not in _wedges:
        f = np.fft.fftfreq(n)

        def member(v, downstream):
            lo, hi = v / _WEDGE, v * _WEDGE
            start, length = (-hi * _K if downstream else lo * _K), (hi - lo) * _K
            m = (f[:, None] - start[None, :] + 0.5 / n) % 1.0 <= length[None, :] + 1.0 / n
            m[:, length + 1.0 / n >= 1.0] = True
            return m.astype(np.float32).ravel()
        if len(_wedges) > 4:
            _wedges.pop(next(iter(_wedges)))
        _wedges[n] = tuple(np.array([member(v, d) for v in _TRAVEL_SPEEDS], np.float32) for d in (True, False))
    return _wedges[n]


def travel_score(lines, frame_numbers, surrogates=20, seed=TRAVEL_SEED):
    """How far the energy that travels one way exceeds that of the same record without travel.

    lines: (walls, 4, frames, 1950). The directional excess of spectral energy is compared
    with that of surrogates in which every column is shifted in time by its own random lag,
    which keeps the flicker of each column and destroys the travel. Returns the difference in
    standard deviations of the surrogates.
    """
    arrays = [lines[w, i].astype(np.float32) for w in range(lines.shape[0]) for i in range(lines.shape[1])]
    blocks = [np.stack([_prepare(a[b0:b1, FIRST:LAST]) for a in arrays]) for b0, b1 in time_blocks(frame_numbers)]
    if not blocks:
        return np.nan
    taper_x = np.hanning(_N).astype(np.float32)[None, :]

    def excess(shifts=None):
        down, up, weight = np.zeros(len(_TRAVEL_SPEEDS)), np.zeros(len(_TRAVEL_SPEEDS)), 0.0
        for i, block in enumerate(blocks):
            n = block.shape[1]
            if shifts is not None:
                block = block[:, (np.arange(n)[:, None] + shifts[i][None, :]) % n, np.arange(_N)[None, :]]
            m_down, m_up = _wedge_matrices(n)
            slow = np.abs(np.fft.fftfreq(n) * n) <= 1 + 1e-9
            for s in block:
                f = np.fft.fft(np.fft.rfft(s * np.hanning(n).astype(np.float32)[:, None] * taper_x, axis=1)[:, 2:102], axis=0)
                p = (f.real ** 2 + f.imag ** 2).astype(np.float32)
                p[slow, :] = 0.0
                p = (p / max(float(p.sum()), 1e-30)).ravel()
                down += n * (m_down @ p)
                up += n * (m_up @ p)
                weight += n
        return float(np.abs(down / weight - up / weight).max())

    real = excess()
    rng = np.random.default_rng(seed)
    null = np.array([excess([rng.integers(0, b.shape[1], _N) for b in blocks]) for _ in range(surrogates)])
    sd = float(null.std(ddof=1))
    return float((real - null.mean()) / sd) if sd > 0 else np.nan


# ------------------------------------------------------------------ test 2: order of the frames
def passes_shuffle_test(lines, frame_numbers, seed=SHUFFLE_SEED):
    """True if the correlation between successive frames exceeds the 99th percentile of 100 random orders."""
    rng = np.random.default_rng(seed)
    real, limit = [], []
    for b0, b1 in time_blocks(frame_numbers):
        s = [_prepare(lines[w, i, b0:b1]) for w in range(lines.shape[0]) for i in range(lines.shape[1])]
        real.append(_first_lag_correlation(s))
        null = []
        for _ in range(SHUFFLES):
            order = rng.permutation(b1 - b0)
            null.append(_first_lag_correlation([a[order] for a in s]))
        limit.append(np.percentile(null, SHUFFLE_PERCENTILE))
        rng.permutation(b1 - b0)               # one draw left unused, so that the published test is repeated exactly
    return bool(real and np.nanmean(real) > np.nanmean(limit))


# ------------------------------------------------------------------ test 3: spacing of the features
def feature_spacing(interface):
    """Typical distance between features along the wall in px, or nan if none is found.

    interface: (walls, frames, 1950). The peak of the mean spatial spectrum is used, or the
    median distance between crests if the peak lies at the end of the range.
    """
    h = np.concatenate([w.astype(np.float32) for w in interface], 0)
    seg = h[:, FIRST:LAST].astype(np.float64)
    a = np.vstack([np.arange(_N), np.ones(_N)]).T
    seg = seg - (a @ np.linalg.lstsq(a, seg.T, rcond=None)[0]).T
    size = 16384
    p = (np.abs(np.fft.rfft(seg * np.hanning(_N)[None, :], size, axis=1)) ** 2).mean(0)
    k = np.fft.rfftfreq(size)
    spacing = np.where(k > 0, 1.0 / np.where(k > 0, k, 1.0), np.inf)
    inside = (spacing >= SPACING_RANGE[0]) & (spacing <= SPACING_RANGE[1])
    if np.isfinite(p[inside]).all() and p[inside].max() > 0:
        s = float(spacing[np.where(inside)[0][int(np.argmax(p[inside]))]])
        if SPACING_CLEAR[0] <= s <= min(SPACING_CLEAR[1], 0.5 * _N):
            return s
    distance = []
    for row in h:
        crest, _ = signal.find_peaks(ndimage.gaussian_filter1d(row[FIRST:LAST].astype(np.float64), 9), prominence=5, distance=18)
        distance.extend(np.diff(crest))
    return float(np.median(distance)) if distance else np.nan


# ------------------------------------------------------------------ the measurement
@dataclass
class WaveSpeed:
    """Result for one sequence. Use `speed` only if `accepted` is True."""
    speed: float              #: m/s, positive along the flow
    accepted: bool
    tests: dict               #: name of each acceptance test -> passed
    px_per_frame: float       #: the same speed in px/frame
    fourier_speed: float      #: m/s, second estimate from the Fourier transform
    travel_score: float       #: standard deviations; the limit is 54
    spacing_px: float         #: feature spacing used in the half-spacing test
    windows: int              #: windows with a speed
    normalization: str        #: 'reference' or 'temporal median'


def to_m_per_s(px_per_frame, frame_rate=2000.0):
    return px_per_frame * MM_PER_PX * 1e-3 * frame_rate


def _median(values):
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    return float(np.median(v)) if len(v) else np.nan


def measure_space_time(st, frame_numbers=None, frame_rate=2000.0, shuffle_test=True):
    """Speed and acceptance tests from the output of `space_time`."""
    numbers = np.arange(st.lines.shape[2]) if frame_numbers is None else np.asarray(frame_numbers)
    if len(numbers) != st.lines.shape[2]:
        raise ValueError("frame_numbers must have one entry per frame")
    blocks = time_blocks(numbers)
    if not blocks:
        raise ValueError(f"the sequence has no {SHORTEST_BLOCK} successive frames")
    first, second = [], []
    for b0, b1 in blocks:
        for wall in st.lines:
            for line in wall:
                s = _prepare(line[b0:b1])
                first += correlation_speeds(s)
                second += fourier_speeds(s)
    v, v2 = _median(first), _median(second)
    score = travel_score(st.lines, numbers)
    spacing = feature_spacing(st.interface)
    size = 0.5 * (abs(v) + abs(v2))
    tests = {
        "travel": bool(np.isfinite(score) and score >= TRAVEL_SCORE),
        "half_spacing": bool(abs(v) < spacing / 2) if np.isfinite(spacing) and np.isfinite(v) else True,
        "two_estimates": bool(np.isfinite(size) and size > 0 and abs(v - v2) / size <= METHOD_DIFFERENCE),
        "along_the_flow": bool(np.isfinite(v) and v > 0),
    }
    if shuffle_test:
        tests["frame_order"] = passes_shuffle_test(st.lines, numbers)
    return WaveSpeed(to_m_per_s(v, frame_rate), all(tests.values()), tests, v, to_m_per_s(v2, frame_rate), score,
                     spacing, int(np.isfinite(first).sum()), st.normalization)


def measure_wave_speed(frames, heated="both", reference=None, frame_numbers=None, frame_rate=2000.0, shuffle_test=True):
    """Wave speed of a sequence of stored frames (n, 164, 2040); see the module text.

    heated: 'both', 'upper' or 'lower' wall. shuffle_test=False leaves out the slowest of the
    acceptance tests, as was done for the synthetic sequences of the accuracy check.
    """
    return measure_space_time(space_time(frames, heated, reference), frame_numbers, frame_rate, shuffle_test)
