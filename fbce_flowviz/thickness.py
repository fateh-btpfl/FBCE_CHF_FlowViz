"""Vapor layer thickness on each heated wall from one side-view frame.

A segmentation network assigns every pixel between the two wall lines to liquid (0), vapor
layer (1) or joined region (2). The class map is then turned into one edge position per
column and heated wall.

    from fbce_flowviz import ThicknessModel, load_frame
    model = ThicknessModel()                       # the network shipped in model/
    r = model.measure(load_frame("frame.tiff"), load_frame("reference.tiff"), heated="both")
    r.mean_mm["upper"]                             # mean thickness over the columns not joined, mm
    r.thickness_mm["upper"]                        # local thickness per column, NaN where joined
    r.joined_share                                 # fraction of the illuminated columns that are joined

With one heated wall there is one vapor layer and nothing to join. Every illuminated column then
has a thickness, the mean is taken over all of them, and joined_share is 0.
"""
import os
from dataclasses import dataclass

import numpy as np

from .images import (MM_PER_PX, ROWS, VIEW, check_frame, fit_wall_lines, heated_walls,
                     illuminated_mask)

MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "model")
DEFAULT_WEIGHTS = os.path.join(MODEL_DIR, "vapor_layer_unet_01.pt")

GAP_PX = 3             # gaps of up to 3 px inside the vapor at a wall are bridged
START_PX = 8           # the vapor must begin within 8 px of the wall line
TILE_H, TILE_W, STRIDE = 160, 320, 160
MIN_COMMON_COLUMNS = 200


# ---------------------------------------------------------------- network
def network_input(frame, reference):
    """Two channels: the frame, and its ratio to the reference frame of the same run."""
    f = np.asarray(frame, np.float32)
    ref = np.maximum(np.asarray(reference, np.float32), 1.0)
    ratio = np.clip(f / ref, 0, 2)
    return np.stack([(f / 255.0 - 0.45) / 0.25, (ratio - 1.0) / 0.25]).astype(np.float32)


def weight_files(weights):
    """None, a file, a folder or a list of files -> list of files."""
    if weights is None:
        weights = DEFAULT_WEIGHTS
    if isinstance(weights, (str, os.PathLike)):
        p = os.fspath(weights)
        if os.path.isdir(p):
            files = sorted(os.path.join(p, n) for n in os.listdir(p) if n.endswith(".pt"))
        else:
            files = [p]
    else:
        files = [os.fspath(p) for p in weights]
    missing = [p for p in files if not os.path.isfile(p)]
    if missing or not files:
        raise FileNotFoundError(f"no weight file at {missing or weights}; see model/weights_manifest.json")
    return files


def _load_network(path, device):
    import torch
    import segmentation_models_pytorch as smp
    net = smp.Unet("resnet34", encoder_weights=None, in_channels=2, classes=3)
    state = torch.load(path, map_location="cpu", weights_only=True)
    net.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in state.items()})
    return net.to(device).eval()


def _taper(n):
    w = np.minimum(np.arange(n) + 1, n - np.arange(n)).astype(np.float32)
    return np.clip(w / w.max(), 0.05, 1)


def class_probabilities(networks, x, device="cpu", half_precision=False):
    """Class probabilities (3, rows, columns) from overlapping tiles blended with a taper.

    With several networks the probabilities of each tile are averaged over the networks.
    """
    import torch
    _, h, w = x.shape
    cols = list(range(0, w - TILE_W + 1, STRIDE))
    if cols[-1] != w - TILE_W:
        cols.append(w - TILE_W)
    tiles = [(r, c) for r in (0, h - TILE_H) for c in cols]
    batch = np.stack([x[:, r:r + TILE_H, c:c + TILE_W] for r, c in tiles])
    total = None
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16, enabled=half_precision):
        xb = torch.from_numpy(batch).to(device)
        for net in networks:
            p = torch.cat([torch.softmax(net(xb[i:i + 16]).float(), 1) for i in range(0, len(xb), 16)])
            total = p if total is None else total + p
        prob = (total / len(networks)).cpu().numpy() if len(networks) > 1 else total.cpu().numpy()
    w2 = _taper(TILE_H)[:, None] * _taper(TILE_W)[None, :]
    acc = np.zeros((3, h, w), np.float32)
    weight = np.zeros((h, w), np.float32)
    for k, (r, c) in enumerate(tiles):
        acc[:, r:r + TILE_H, c:c + TILE_W] += w2[None] * prob[k]
        weight[r:r + TILE_H, c:c + TILE_W] += w2
    return acc / np.maximum(weight, 1e-6)[None]


# ---------------------------------------------------------------- class map to edges
def _vapor_run(column, start, stop, down):
    """First and last row of the vapor that begins between rows start and stop, or None."""
    if stop < start:
        return None
    n = len(column)
    s = np.nonzero(column[max(start, 0):min(stop, n - 1) + 1])[0]
    if not len(s):
        return None
    first = last = max(start, 0) + int(s[0] if down else s[-1])
    step = 1 if down else -1
    while True:
        for k in range(1, GAP_PX + 2):
            q = last + step * k
            if 0 <= q < n and column[q]:
                last = q
                break
        else:
            return first, last


def edges_from_class_map(class_map, lines):
    """One edge row per column and wall, and the joined columns.

    The edge is the far side of the vapor attached to the wall and NaN where no vapor starts
    within 8 px of the wall line. A column is joined when the vapor of the two walls meets in
    it or when it holds a pixel of the joined class. The joined columns have a meaning only with
    both walls heated; thickness_from_class_map does not use them with one heated wall.
    """
    u, l = lines.rows("upper"), lines.rows("lower")
    top, bottom = np.ceil(u).astype(int), np.floor(l).astype(int)
    r = np.arange(ROWS)[:, None]
    c = np.where((r >= top) & (r <= bottom), np.asarray(class_map)[:, :VIEW], 0)
    vapor = c > 0
    joined = (c == 2).any(0)
    edge = {"upper": np.full(VIEW, np.nan), "lower": np.full(VIEW, np.nan)}
    u_stop, l_start = np.floor(u + START_PX).astype(int), np.ceil(l - START_PX).astype(int)
    for x in range(VIEW):
        a = _vapor_run(vapor[:, x], top[x], u_stop[x], True)
        b = _vapor_run(vapor[:, x], l_start[x], bottom[x], False)
        if a:
            edge["upper"][x] = a[1] + 0.5
        if b:
            edge["lower"][x] = b[1] - 0.5
        if a and b and a[1] >= b[1]:
            joined[x] = True
    return edge, joined


def local_thickness_px(edge, joined, illuminated, lines):
    """Distance from the wall line to the edge; 0 without vapor, NaN where joined or not illuminated."""
    out = {}
    for wall in ("upper", "lower"):
        e, w = edge[wall], lines.rows(wall)
        d = np.clip(e - w if wall == "upper" else w - e, 0, None)
        out[wall] = np.where(joined | ~illuminated, np.nan, np.where(np.isfinite(e), d, 0.0))
    return out


# ---------------------------------------------------------------- result and model
@dataclass
class Thickness:
    """Reading of one frame. Dictionaries are keyed by the heated walls, 'upper' and 'lower'."""
    edge_px: dict           #: edge row per column, NaN where no vapor is found at the wall
    thickness_mm: dict      #: local thickness per column, NaN where joined or not illuminated
    mean_mm: dict           #: mean of the local thickness over the illuminated columns that are not joined
    joined: np.ndarray      #: joined columns, none with one heated wall
    illuminated: np.ndarray #: columns inside the illuminated part of the frame
    joined_share: float     #: joined columns / illuminated columns, 0 with one heated wall
    lines: object           #: WallLines used


def thickness_from_class_map(class_map, lines, heated="both", illuminated=None):
    """Class map (rows, at least 1950 columns; 0 liquid, 1 vapor layer, 2 joined) -> Thickness.

    The local thickness is the distance from the wall line to the edge of the vapor attached to
    the wall, and 0 where no vapor is attached to it.
    Both walls heated: joined columns have no thickness and are left out of the mean.
    One heated wall: there is one vapor layer and nothing to join. Every illuminated column has a
    thickness, at most the distance between the two wall lines, also where the layer reaches the
    unheated wall or the column holds a pixel of the joined class. The mean is taken over all
    illuminated columns. No column is reported as joined, so joined_share is 0.
    """
    walls = heated_walls(heated)
    lit = np.ones(VIEW, bool) if illuminated is None else np.asarray(illuminated, bool)
    edge, joined = edges_from_class_map(class_map, lines)
    limit = np.inf
    if len(walls) == 1:                    # one vapor layer, nothing to join
        joined = np.zeros(VIEW, bool)
        limit = lines.rows("lower") - lines.rows("upper")
    t = local_thickness_px(edge, joined, lit, lines)
    mm = {w: np.minimum(t[w], limit) * MM_PER_PX for w in walls}
    return Thickness(edge_px={w: edge[w] for w in walls}, thickness_mm=mm,
                     mean_mm={w: float(np.nanmean(v)) if np.isfinite(v).any() else float("nan")
                              for w, v in mm.items()},
                     joined=joined, illuminated=lit,
                     joined_share=float(joined[lit].mean()) if lit.any() else float("nan"), lines=lines)


class ThicknessModel:
    """The segmentation network(s) and the conversion to a thickness.

    weights : None for the network shipped with the package, or one file, a folder, or a list
        of files. With more than one file the class probabilities are averaged.
    device : 'cuda' or 'cpu'; by default a GPU is used when there is one.
    half_precision : 16-bit arithmetic on a GPU, as in the paper. Always off on a CPU.
    """

    def __init__(self, weights=None, device=None, half_precision=True):
        import torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.half_precision = bool(half_precision and str(self.device).startswith("cuda"))
        self.files = weight_files(weights)
        self.networks = [_load_network(p, self.device) for p in self.files]

    def class_map(self, frame, reference):
        """0 liquid, 1 vapor layer, 2 joined region; first 1950 columns, all rows."""
        x = network_input(check_frame(frame)[:, :VIEW], check_frame(reference, "reference")[:, :VIEW])
        p = class_probabilities(self.networks, x, self.device, self.half_precision)
        return p.astype(np.float16).astype(np.float32).argmax(0).astype(np.uint8)

    def measure(self, frame, reference, heated="both", lines=None):
        """Read one frame. Give `lines` to reuse the wall lines of the run."""
        heated_walls(heated)
        lines = lines or fit_wall_lines(reference)
        return thickness_from_class_map(self.class_map(frame, reference), lines, heated,
                                        illuminated_mask(frame))


def mean_on_common_columns(readings, wall):
    """Mean thickness of several frames of one run on the columns that have a thickness in all of them.

    With both walls heated the joined columns change from step to step, so the plain means of two
    steps average over different places. With one heated wall no column is joined, and the common
    columns are those illuminated in every frame. Returns (means in mm, columns used). In the
    paper a run was used only if at least 200 columns remained; with fewer a ValueError is raised.
    """
    t = np.stack([r.thickness_mm[wall] for r in readings])
    use = np.isfinite(t).all(0)
    if use.sum() < MIN_COMMON_COLUMNS:
        raise ValueError(f"only {int(use.sum())} columns have a thickness in every frame, "
                         f"{MIN_COMMON_COLUMNS} are needed")
    return t[:, use].mean(1), np.nonzero(use)[0]
