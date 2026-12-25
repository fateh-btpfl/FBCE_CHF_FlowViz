#!/usr/bin/env python3
"""Command line for the four tools.

    python measure.py thickness   FRAME... --reference FRAME --heated both
    python measure.py wave-speed  FOLDER --heated both [--reference FRAME...] [--fps 2000]
    python measure.py closeness   FRAME... --reference FRAME... --inlet subcooled
    python measure.py power-law   --G 800 --Ja 0.13 --heating double

Frames are stored 8-bit images of 2040 by 164 pixels. Add -h after a tool for its options.
"""
import argparse
import csv
import sys


def thickness(a):
    from fbce_flowviz import ThicknessModel, fit_wall_lines, load_frame
    model = ThicknessModel(a.weights[0] if a.weights and len(a.weights) == 1 else a.weights, device=a.device)
    reference = load_frame(a.reference)
    lines = fit_wall_lines(reference)
    if not lines.lower_accepted:
        print("warning: the lower wall edge is not clear in the reference frame", file=sys.stderr)
    if not lines.upper_fitted:
        print("note: the upper wall line was placed from the lower one and the channel height", file=sys.stderr)
    table = []
    for path in a.frames:
        r = model.measure(load_frame(path), reference, a.heated, lines)
        means = "  ".join(f"{w} wall {v:.3f} mm" for w, v in r.mean_mm.items())
        print(f"{path}: mean thickness {means}; joined share {100 * r.joined_share:.1f}%")
        for wall, t in r.thickness_mm.items():
            table += [[path, wall, x, f"{v:.4f}", int(r.joined[x])] for x, v in enumerate(t)]
    if a.columns:
        with open(a.columns, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["frame", "wall", "column", "thickness_mm", "joined"])
            w.writerows(table)
        print("wrote", a.columns)


def wave_speed(a):
    import numpy as np
    from fbce_flowviz import load_frame, load_sequence, measure_wave_speed
    frames, numbers = load_sequence(a.folder, a.first, a.last)
    reference = np.stack([load_frame(p) for p in a.reference]) if a.reference else None
    r = measure_wave_speed(frames, a.heated, reference, numbers, a.fps, shuffle_test=not a.skip_frame_order_test)
    print(f"{len(frames)} frames, normalized by the {r.normalization}")
    if r.accepted:
        print(f"wave speed {r.speed:.3f} m/s (Fourier estimate {r.fourier_speed:.3f} m/s)")
    else:
        print("no wave speed: the sequence fails", ", ".join(k for k, ok in r.tests.items() if not ok))


def closeness(a):
    from fbce_flowviz import closeness_from_frame, load_frame
    m = closeness_from_frame([load_frame(p) for p in a.frames], [load_frame(p) for p in a.reference], a.inlet)
    print(f"closeness to CHF, q''/q''_last: {m:.2f}")


def power_law(a):
    from fbce_flowviz import correlation
    c = float(correlation.wave_speed(a.G, a.Ja, a.heating == "double"))
    print(f"wave speed {c:.3f} m/s" + ("" if correlation.in_range(a.G, a.Ja) else "  (outside the range of the fitted runs)"))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = p.add_subparsers(dest="tool", required=True)
    walls = dict(choices=["both", "upper", "lower"], required=True, help="heated wall(s), by position in the image")
    q = s.add_parser("thickness", help="vapor layer thickness, subcooled inlet")
    q.add_argument("frames", nargs="+")
    q.add_argument("--reference", required=True, help="frame of the lowest heat flux of the same run")
    q.add_argument("--heated", **walls)
    q.add_argument("--weights", nargs="+", help="weight file(s) or a folder; more than one file is averaged")
    q.add_argument("--device", choices=["cpu", "cuda"])
    q.add_argument("--columns", help="write the local thickness of every column to this csv file")
    q.set_defaults(run=thickness)
    q = s.add_parser("wave-speed", help="interfacial wave speed from a folder of successive frames")
    q.add_argument("folder", help="file names must end in the frame number")
    q.add_argument("--heated", **walls)
    q.add_argument("--reference", nargs="+", help="up to four frames of the lowest heat flux steps of the same run")
    q.add_argument("--fps", type=float, default=2000.0, help="frames per second (default 2000)")
    q.add_argument("--first", type=int, help="first frame number")
    q.add_argument("--last", type=int, help="last frame number")
    q.add_argument("--skip-frame-order-test", action="store_true",
                   help="leave out the slowest acceptance test, which takes minutes for a long sequence")
    q.set_defaults(run=wave_speed)
    q = s.add_parser("closeness", help="closeness to CHF of one steady step")
    q.add_argument("frames", nargs="+", help="frame(s) of the step")
    q.add_argument("--reference", nargs="+", required=True, help="frame(s) of the step of lowest heat flux of the same run")
    q.add_argument("--inlet", choices=["subcooled", "saturated"], required=True)
    q.set_defaults(run=closeness)
    q = s.add_parser("power-law", help="wave speed from the operating conditions, subcooled inlet")
    q.add_argument("--G", type=float, required=True, help="mass velocity, kg/m2s")
    q.add_argument("--Ja", type=float, required=True, help="Jakob number of the inlet subcooling, cp_f (T_sat - T_in) / h_fg")
    q.add_argument("--heating", choices=["single", "double"], required=True)
    q.set_defaults(run=power_law)
    a = p.parse_args()
    a.run(a)


if __name__ == "__main__":
    main()
