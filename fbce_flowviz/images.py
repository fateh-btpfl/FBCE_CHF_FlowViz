"""Frame format, image scale and wall lines shared by the tools.

All tools expect the stored frame format of the FBCE high-speed camera: 8-bit grayscale,
164 rows by 2040 columns, flow from left to right, the two heated walls along the upper and
lower edge of the bright band. Rows are counted from the top of the image.
"""
from dataclasses import dataclass

import numpy as np
from scipy import ndimage

ROWS, COLUMNS = 164, 2040          #: size of a stored frame
VIEW = 1950                        #: the first 1950 columns are analyzed
CHANNEL_HEIGHT_MM = 5.0            #: distance between the two heated walls
CHANNEL_HEIGHT_PX = 95.868         #: median distance of the two wall lines, eight runs with a clear upper wall
MM_PER_PX = CHANNEL_HEIGHT_MM / CHANNEL_HEIGHT_PX   #: 0.052155, used normal to the walls and along the channel
TILT_DIFFERENCE_PX = -0.71         #: upper line minus lower line, change of row over 1950 columns
FIRST_FIT_COLUMN = 10

HEATED = {"both": ("upper", "lower"), "upper": ("upper",), "lower": ("lower",)}


def heated_walls(heated):
    """'both', 'upper' or 'lower' -> tuple of wall names."""
    if heated not in HEATED:
        raise ValueError(f"heated must be one of {sorted(HEATED)}, got {heated!r}")
    return HEATED[heated]


def load_frame(path):
    """Read an image file as an 8-bit grayscale array."""
    from PIL import Image
    with Image.open(path) as im:
        return np.array(im.convert("L"))


def check_frame(frame, name="frame"):
    """Return the frame as an array, or explain what is wrong with its size."""
    a = np.asarray(frame)
    if a.shape != (ROWS, COLUMNS):
        raise ValueError(f"{name} has shape {a.shape}, expected ({ROWS}, {COLUMNS}): the tools were "
                         "built for the stored frame format of one camera and do not rescale")
    if a.min() < 0 or a.max() > 255:
        raise ValueError(f"{name} must hold 8-bit grey levels, 0 to 255")
    return a


def illuminated_columns(frame):
    """First and last column whose mean grey level exceeds half the 90th percentile of the column means."""
    m = np.asarray(frame).astype(float).mean(0)
    lit = np.where(m > 0.5 * np.percentile(m, 90))[0]
    return int(lit.min()), int(lit.max())


def illuminated_mask(frame):
    """True for the analyzed columns inside the illuminated part of the frame."""
    x0, x1 = illuminated_columns(frame)
    x = np.arange(VIEW)
    return (x >= x0) & (x <= x1)


def robust_line(columns, rows, iterations=3):
    """Least-squares line, refitted after leaving out points far from the previous line."""
    a, b = np.polyfit(columns, rows, 1)
    for _ in range(iterations):
        r = rows - (a * columns + b)
        s = 1.4826 * np.median(np.abs(r - np.median(r))) + 1e-6
        keep = np.abs(r - np.median(r)) < 2.5 * s
        if keep.sum() < 10:
            break
        a, b = np.polyfit(columns[keep], rows[keep], 1)
    return a, b


def gradient_rows(image, x0, x1):
    """Row of the strongest vertical intensity gradient near each wall, columns x0 to x1 - 1.

    The upper wall is searched in rows 2 to 47 (dark to bright), the lower wall in the
    mirrored rows (bright to dark).
    """
    g = ndimage.sobel(ndimage.gaussian_filter(image, 1.2), axis=0)
    n = image.shape[0]
    cols = np.arange(x0, x1)
    upper = 2 + np.argmax(g[2:48, cols], axis=0)
    lower = n - 48 + np.argmin(g[n - 48:n - 2, cols], axis=0)
    return cols.astype(float), upper.astype(float), lower.astype(float)


@dataclass
class WallLines:
    """Straight wall lines, row = slope * column + intercept."""
    upper: tuple
    lower: tuple
    upper_fitted: bool     #: False: upper edge not clear, line placed 95.868 px from the lower line
    lower_accepted: bool   #: False: do not trust the lines, the lower wall edge is not clear either
    distance_px: float     #: distance between the two fitted lines, before any replacement of the upper one

    def rows(self, wall, n=VIEW):
        a, b = getattr(self, wall)
        return a * np.arange(n, dtype=float) + b


def fit_wall_lines(reference):
    """Wall lines of a run from its reference frame (the step of lowest heat flux, little or no vapor).

    A line is fitted to the points of strongest vertical gradient along each wall. The lower
    line is accepted if at most 10% of the points lie more than 3 px off it and at most 2% sit
    at the edge of the search range. The upper line is used as fitted only if it is as clear
    and lies 95.9 +/- 1.0 px from the lower one; otherwise it is placed from the lower line.
    """
    ref = check_frame(reference, "reference")
    end = min(VIEW, illuminated_columns(ref)[1])
    cols, up, lo = gradient_rows(ref.astype(float), FIRST_FIT_COLUMN, end)
    (ua, ub), (la, lb) = robust_line(cols, up), robust_line(cols, lo)
    u, l = ua * cols + ub, la * cols + lb
    mid = len(cols) // 2
    distance = float(l[mid] - u[mid])
    off_u, off_l = (np.abs(up - u) > 3).mean(), (np.abs(lo - l) > 3).mean()
    edge_u = ((up >= 46) | (up <= 3)).mean()
    edge_l = ((lo <= ROWS - 47) | (lo >= ROWS - 4)).mean()
    clear = bool(off_u <= 0.10 and edge_u == 0 and abs(distance - 95.9) <= 1.0)
    if not clear:
        xm = float(cols[mid])
        ua = la + TILT_DIFFERENCE_PX / 1950.0
        ub = (la * xm + lb - CHANNEL_HEIGHT_PX) - ua * xm
    return WallLines(upper=(float(ua), float(ub)), lower=(float(la), float(lb)), upper_fitted=clear,
                     lower_accepted=bool(off_l <= 0.10 and edge_l <= 0.02), distance_px=distance)
