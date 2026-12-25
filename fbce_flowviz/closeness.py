"""Closeness to CHF of a steady step, m = q'' / q''_last, from a step frame.

q''_last is the heat flux of the last steady step before CHF. Nineteen statistics of the
frame are referred to the frame of the lowest heat flux of the same run (the reference
frame), and a ridge regression gives ln m.

    from fbce_flowviz import closeness_from_frame, load_frame
    closeness_from_frame(load_frame("step.tiff"), load_frame("reference.tiff"), inlet="subcooled")

The second function uses no image. It divides the measured heat flux by a value of q''_last
estimated from the operating conditions:

    from fbce_flowviz import closeness_from_conditions
    closeness_from_conditions(q=15.0, G=800.0, P_in=130.0, double_sided=True, subcooling=10.0)
"""
import json
import os

import numpy as np
from scipy import ndimage

from .images import VIEW, check_frame

COEFFICIENTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "model",
                            "closeness_coefficients.json")
FIRST_ROW, LAST_ROW = 12, 150        # rows 12 to 149 are used
DARK, BRIGHT, STRONG_GRADIENT = 60, 180, 40
LENGTHS = 4                          # equal lengths of the view

#: The statistics and how each is referred to the reference frame.
LOG_RATIO = ("mean", "std", "p50", "p90", "grad_mean", "lap_var", "hf_energy",
             "grad_b0", "grad_b1", "grad_b2", "grad_b3")
DIFFERENCE = ("dark_frac", "bright_frac", "edge_frac", "entropy", "dark_b0", "dark_b1", "dark_b2", "dark_b3")

MEANING = {
    "mean": "mean grey level", "std": "standard deviation of the grey level",
    "p50": "median grey level", "p90": "90th percentile of the grey level",
    "dark_frac": "share of pixels below grey level 60", "bright_frac": "share of pixels above grey level 180",
    "entropy": "entropy of the grey level histogram, bits",
    "grad_mean": "mean gradient magnitude (Sobel)", "edge_frac": "share of pixels with gradient above 40",
    "lap_var": "variance of the Laplacian", "hf_energy": "variance of the frame minus its 5 x 5 mean",
    **{f"dark_b{i}": f"dark_frac in length {i + 1} of 4 of the view" for i in range(LENGTHS)},
    **{f"grad_b{i}": f"grad_mean in length {i + 1} of 4 of the view" for i in range(LENGTHS)},
}


def frame_statistics(frame):
    """The nineteen statistics of one stored frame, as a dictionary."""
    roi = check_frame(frame)[FIRST_ROW:LAST_ROW, :VIEW].astype(np.uint8)
    f = roi.astype(np.float32)
    g = np.sqrt(ndimage.sobel(f, axis=0) ** 2 + ndimage.sobel(f, axis=1) ** 2)
    counts, _ = np.histogram(roi, bins=256, range=(0, 256))
    p = counts[counts > 0] / roi.size
    s = {
        "mean": f.mean(), "std": f.std(), "p50": np.percentile(f, 50), "p90": np.percentile(f, 90),
        "dark_frac": (roi < DARK).mean(), "bright_frac": (roi > BRIGHT).mean(),
        "grad_mean": g.mean(), "edge_frac": (g > STRONG_GRADIENT).mean(),
        "lap_var": ndimage.laplace(f).var(), "hf_energy": (f - ndimage.uniform_filter(f, size=5)).var(),
        "entropy": -(p * np.log2(p)).sum(),
    }
    for i, c in enumerate(np.array_split(np.arange(VIEW), LENGTHS)):
        part = slice(c[0], c[-1] + 1)
        s[f"dark_b{i}"] = (roi[:, part] < DARK).mean()
        s[f"grad_b{i}"] = g[:, part].mean()
    return {k: float(v) for k, v in s.items()}


def median_statistics(frames):
    """Statistics of a step with several frames: the median of each statistic over the frames."""
    s = [frame_statistics(f) for f in frames]
    return {k: float(np.median([d[k] for d in s])) for k in s[0]}


def refer_to_reference(statistics, reference):
    """Each statistic relative to the reference step: log ratio or difference."""
    out = {k: float(np.log(max(statistics[k], 1e-6) / max(reference[k], 1e-6))) for k in LOG_RATIO}
    out.update({k: float(statistics[k] - reference[k]) for k in DIFFERENCE})
    return out


_CACHE = {}


def coefficients(inlet, path=COEFFICIENTS):
    """The stored fits for 'subcooled' or 'saturated' inlet."""
    if path not in _CACHE:
        with open(path, encoding="utf-8") as fh:
            _CACHE[path] = json.load(fh)
    if inlet not in ("subcooled", "saturated"):
        raise ValueError("inlet must be 'subcooled' or 'saturated'; the two are fitted separately")
    return _CACHE[path]["inlet_conditions"][inlet]


def closeness_from_statistics(statistics, reference_statistics, inlet):
    """Estimate of m from the statistics of a step and of the reference step of the same run."""
    c = coefficients(inlet)["image_estimate"]
    x = refer_to_reference(statistics, reference_statistics)
    z = [(x[k] - m) / s * b for k, m, s, b in zip(c["statistics"], c["mean"], c["scale"], c["coefficients"])]
    return float(np.exp(c["intercept"] + np.sum(z)))


def closeness_from_frame(frame, reference, inlet):
    """Estimate of m from one step frame, or from a list of frames of the same step.

    `reference` is the frame (or list of frames) of the step of lowest heat flux of the SAME
    run. Without it the estimate is not defined. The result is not limited to 1.
    """
    def read(x):
        return median_statistics(x) if isinstance(x, (list, tuple)) else frame_statistics(x)
    return closeness_from_statistics(read(frame), read(reference), inlet)


def last_steady_heat_flux(G, P_in, double_sided, subcooling=None, quality=None):
    """q''_last in W/cm2 from the operating conditions, by the least-squares fit used for comparison.

    G in kg/m2s, P_in in kPa. Give the inlet subcooling in K for subcooled inlet, or the inlet
    quality for saturated inlet.
    """
    if (subcooling is None) == (quality is None):
        raise ValueError("give either subcooling (subcooled inlet) or quality (saturated inlet)")
    inlet, x = ("subcooled", subcooling) if quality is None else ("saturated", quality)
    c = coefficients(inlet)["conditions_estimate"]
    b = c["coefficients"]
    ln_q = (c["intercept"] + b[0] * np.log(np.asarray(G, float)) + b[1] * np.asarray(x, float)
            + b[2] * np.log(np.asarray(P_in, float)) + b[3] * np.asarray(double_sided, float))
    return np.exp(ln_q)


def closeness_from_conditions(q, G, P_in, double_sided, subcooling=None, quality=None):
    """Estimate of m without an image: measured heat flux q (W/cm2) over the estimated q''_last."""
    return np.asarray(q, float) / last_steady_heat_flux(G, P_in, double_sided, subcooling, quality)
