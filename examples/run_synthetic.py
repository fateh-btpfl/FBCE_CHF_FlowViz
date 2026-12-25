"""Run the tools on synthetic input. No experimental images are needed.

    python examples/run_synthetic.py             about a minute, without a GPU
    python examples/run_synthetic.py --save out  also write the drawn frames, to try the command line:
        python measure.py wave-speed out/patches_traveling --reference out/patches_traveling_reference.png --heated upper
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from fbce_flowviz import (MM_PER_PX, fit_wall_lines, jakob_number, last_steady_heat_flux, measure_wave_speed,
                          power_law_wave_speed, synthetic_sequence, thickness_from_class_map)


def waves(folder):
    print("1. Wave speed of synthetic sequences of known speed")
    for kind, pattern, speed, seed in (("fronts", "traveling", 0.8, 1), ("patches", "traveling", 1.5, 2),
                                       ("packets", "traveling", 3.0, 3), ("patches", "standing", 1.0, 4)):
        s = synthetic_sequence(kind, speed=speed, spacing=8.0, frames=200, pattern=pattern, seed=seed)
        r = measure_wave_speed(s.frames, s.heated, s.reference, shuffle_test=False)
        result = f"measured {r.speed:.3f} m/s" if r.accepted else "rejected: " + ", ".join(k for k, ok in r.tests.items() if not ok)
        print(f"   {kind:8s} {pattern:10s} true {s.true_speed:.3f} m/s   {result}")
        if folder:
            from PIL import Image
            d = os.path.join(folder, f"{kind}_{pattern}")
            os.makedirs(d, exist_ok=True)
            Image.fromarray(s.reference).save(os.path.join(folder, f"{kind}_{pattern}_reference.png"))
            for i, f in enumerate(s.frames):
                Image.fromarray(f).save(os.path.join(d, f"frame_{i:05d}.png"))


def thickness():
    print("2. Thickness from a drawn class map (the step after the network)")
    empty = np.full((164, 2040), 60, np.uint8)
    empty[30:126] = 200                                   # bright band between the walls
    lines = fit_wall_lines(empty)
    x, row = np.arange(1950), np.arange(164)[:, None]
    layer = 20 + 10 * np.sin(2 * np.pi * x / 300)         # px
    classes = (row >= lines.rows("upper")) & (row < lines.rows("upper") + layer)
    r = thickness_from_class_map(classes.astype(np.uint8), lines, heated="upper")
    print(f"   drawn mean {layer.mean() * MM_PER_PX:.3f} mm   read {r.mean_mm['upper']:.3f} mm")


def conditions():
    print("3. Correlations, for G = 800 kg/m2s, 10 K inlet subcooling, 130 kPa, double-sided heating")
    ja = jakob_number(cp_f=1106.0, subcooling=10.0, h_fg=83000.0)       # approximate properties
    print(f"   Ja = {ja:.3f}, wave speed {float(power_law_wave_speed(800.0, ja, True)):.2f} m/s")
    q = float(last_steady_heat_flux(800.0, 130.0, True, subcooling=10.0))
    print(f"   heat flux of the last steady step before CHF {q:.1f} W/cm2")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--save", metavar="FOLDER", help="write the drawn frames to this folder")
    waves(p.parse_args().save)
    thickness()
    conditions()
