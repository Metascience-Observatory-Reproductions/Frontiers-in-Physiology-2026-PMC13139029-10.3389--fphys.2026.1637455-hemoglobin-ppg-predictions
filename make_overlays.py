"""Draw the values of MLP_net6.mat on the published Figures 4 and 5a, and count how many plotted
markers sit where the file's values put them.

Reads the article PDF (sources/10.3389--fphys.2026.1637455.pdf; not committed, link in README.md),
MLP_net6.csv and compare.csv. Writes overlays/figure_4_overlay.png, overlays/figure_5a_overlay.png
and figure_comparison.csv.

Both figures are raster images in the PDF. Each panel's axis calibration comes only from its own
grid lines (MATLAB draws them at the labelled ticks); the pixel rows and columns of two labelled
ticks per axis are the named constants below. The file's values are never fitted to the image.

Markers drawn on the published figure:
  red    the stored predictions trainoutputs / testoutputs (reproduced by replay.py) and the errors
         target - stored prediction, which are minus the noise TR / TE / TV;
  blue   the file's other values for the same subjects: the network's own 'outputs' and its error
         vectors 'trainerror', 'valerror', 'testerror'.

A file value "agrees" with the figure when a disc of radius 4 px around its position holds no
background pixel and at least 3 pixels of that panel's marker colour (filled markers; the grey
y = x line and dots of the other colour may be drawn on top), or when the marker ring
of radius RING px around its position is at least 40% present (open circles, Fig. 4 top panels).
4 px is 0.04 g/dL or less on every value axis (stated per panel in figure_comparison.csv).
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np                # noqa: E402
import pymupdf                    # noqa: E402

import fetch_sources

fetch_sources.fetch()   # downloads what this script reads into sources/, if it is not there

HERE = Path(__file__).resolve().parent
PDF = HERE / "sources" / "10.3389--fphys.2026.1637455.pdf"
OUT = HERE / "overlays"
OUT.mkdir(exist_ok=True)

# --- figure images, extracted unchanged from the PDF ---------------------------------------------
doc = pymupdf.open(PDF)


def page_image(page_no, which):
    """The which-th largest image on a 1-based PDF page, as an RGB array."""
    imgs = sorted(doc[page_no - 1].get_images(full=True), key=lambda x: -x[2] * x[3])
    pix = pymupdf.Pixmap(doc, imgs[which][0])
    if pix.n - pix.alpha > 3 or pix.alpha:
        pix = pymupdf.Pixmap(pymupdf.csRGB, pix)
    return np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, pix.n)[:, :, :3].copy()


FIG4 = page_image(7, 1)     # page 7: Figure 4 (2505 x 1086 px)
FIG5 = page_image(8, 0)     # page 8: Figure 5 (2322 x 1986 px)
assert FIG4.shape[:2] == (1086, 2505) and FIG5.shape[:2] == (1986, 2322)

# --- the file's values ---------------------------------------------------------------------------
mat = {}
for r in csv.DictReader(open(HERE / "MLP_net6.csv", encoding="utf-8")):
    mat.setdefault(r["variable"], []).append(float(r["value"]))
mat = {k: np.array(v) for k, v in mat.items()}
reproduced = {(r["variable"], int(r["element"])) for r in csv.DictReader(open(HERE / "compare.csv", encoding="utf-8"))
              if r["diff"] == "0"}
assert all(("trainoutputs", i) in reproduced for i in range(1, 49))
assert all(("testoutputs", i) in reproduced for i in range(1, 21))

idx = {k: mat[k].astype(int) - 1 for k in ("trainidx", "valIdx", "testIdx")}
net = mat["outputs"]                                   # the network's own predictions, 68 subjects
SETS = {
    "train": dict(t=mat["trainTargets"], stored=mat["trainoutputs"], net=net[idx["trainidx"]],
                  net_err=mat["trainerror"]),
    "test": dict(t=mat["testTargets"], stored=mat["testoutputs"],
                 net=np.concatenate([net[idx["testIdx"]], net[idx["valIdx"]]]),
                 net_err=np.concatenate([mat["testerror"], mat["valerror"]])),
}

# --- axis calibration: pixel positions of labelled grid lines (value, pixel) ---------------------
# Figure 4 image. Left half (a) Train Data, right half (b) Test Data.
CAL = {
    # (a) top: x grid lines at 10 and 17 g/dL, y grid lines at 15 and 10 g/dL
    "4a_scatter": dict(x=((10, 248.5), (17, 1081.5)), y=((15, 117.5), (10, 226.5))),
    # (a) middle: x grid lines at sample 0 (axis edge) and 50 (axis edge), y at 0.5 and -0.5
    "4a_error": dict(x=((0, 129.0), (50, 1201.0)), y=((0.5, 388.5), (-0.5, 539.5))),
    # (a) bottom: same x as the middle panel, y grid lines at 15 and 10 g/dL
    "4a_fit": dict(x=((0, 129.0), (50, 1201.0)), y=((15, 743.5), (10, 852.5))),
    # (b) top: x grid lines at 10 and 16 g/dL, y grid lines at 15 and 10 g/dL
    "4b_scatter": dict(x=((10, 1547.5), (16, 2348.5)), y=((15, 104.5), (10, 228.5))),
    # (b) middle: x at sample 0 (axis edge) and 20 (axis edge), y grid lines at 0.4 and -0.4
    "4b_error": dict(x=((0, 1414.0), (20, 2481.5)), y=((0.4, 394.5), (-0.4, 523.5))),
    # (b) bottom: same x as the middle panel, y grid lines at 15 and 10 g/dL
    "4b_fit": dict(x=((0, 1414.0), (20, 2481.5)), y=((15, 723.5), (10, 847.0))),
}
# Figure 5 image, panel (a): x grid lines at 10 and 17 g/dL, y grid lines at 17 and 10 g/dL
# vertical extent (pixel rows) of each Fig. 4 axes box: markers of values outside it are drawn as
# arrowheads on its edge
BOX4 = {"4a_scatter": (60, 240), "4a_error": (373, 553), "4a_fit": (686, 866),
        "4b_scatter": (69, 247), "4b_error": (378, 557), "4b_fit": (688, 866)}
CAL5 = dict(x=((10, 203.0), (17, 954.0)), y=((17, 122.0), (10, 713.0)))


def to_px(cal, x, y):
    (v0, p0), (v1, p1) = cal["x"]
    (w0, q0), (w1, q1) = cal["y"]
    return p0 + (np.asarray(x) - v0) * (p1 - p0) / (v1 - v0), q0 + (np.asarray(y) - w0) * (q1 - q0) / (w1 - w0)


def per_px(cal, axis):
    (v0, p0), (v1, p1) = cal[axis]
    return abs((v1 - v0) / (p1 - p0))


# --- marker colours ------------------------------------------------------------------------------
def mask(img, kind):
    r, g, b = (img[:, :, i].astype(int) for i in range(3))
    if kind == "ring":       # Fig. 4 'Output vs Target', light blue [153 217 234]
        return (abs(r - 153) < 45) & (abs(g - 217) < 30) & (abs(b - 234) < 30) & (b > r + 30)
    if kind == "stem":       # Fig. 4 'Error', [203 234 78]
        return (abs(r - 203) < 40) & (g > 190) & (b < 150) & (g > b + 60)
    if kind == "red":
        return (r > 170) & (g < 110) & (b < 110)
    if kind == "blue":
        return (b > 170) & (r < 110) & (g < 110)
    raise ValueError(kind)


def on_marker(img, m, px, py, rad=4):
    """A filled marker of colour mask m covers (px, py): the disc of radius rad has no background
    (near-white) pixel and at least 3 pixels of the marker colour. Pixels of a line or another
    marker drawn on top (the grey y = x line, a dot of the other colour) are allowed."""
    white = img.min(2) > 225
    return (disc_cover(white, px, py, rad) == 0) & (disc_cover(m, px, py, rad) * (np.pi * rad * rad) >= 3)


def disc_cover(m, px, py, rad=4):
    yy, xx = np.mgrid[-rad:rad + 1, -rad:rad + 1]
    sel = xx ** 2 + yy ** 2 <= rad ** 2
    out = []
    for x, y in zip(px, py):
        xi, yi = int(round(x)), int(round(y))
        if not (rad <= yi < m.shape[0] - rad and rad <= xi < m.shape[1] - rad):
            out.append(0.0)
            continue
        out.append(m[yi - rad:yi + rad + 1, xi - rad:xi + rad + 1][sel].mean())
    return np.array(out)


def eroded(m, r):
    """Pixels whose (2r+1) x (2r+1) neighbourhood is all marker colour: keeps dots, drops thin stems."""
    c = np.pad(m.astype(int), ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    k = 2 * r + 1
    full = (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]) == k * k
    out = np.zeros_like(m)
    out[r:r + full.shape[0], r:r + full.shape[1]] = full
    return out


RING = 11   # radius of the open circles of Fig. 4 (px)


def ring_cover(m, px, py, rad=RING):
    ang = np.linspace(0, 2 * np.pi, 72, endpoint=False)
    out = []
    for x, y in zip(px, py):
        hit = 0
        for a in ang:
            xi, yi = int(round(x + rad * np.cos(a))), int(round(y + rad * np.sin(a)))
            hit += m[max(yi - 1, 0):yi + 2, max(xi - 1, 0):xi + 2].any()
        out.append(hit / len(ang))
    return np.array(out)


def leftover_marks(m, px, py, rad, region, min_px=40):
    """Connected blobs of marker colour inside region (x0, x1, y0, y1) not within rad of any file value."""
    x0, x1, y0, y1 = region
    sub = m[y0:y1, x0:x1].copy()
    yy, xx = np.mgrid[y0:y1, x0:x1]
    for x, y in zip(px, py):
        sub[(xx - x) ** 2 + (yy - y) ** 2 <= rad ** 2] = False
    seen = np.zeros_like(sub)
    blobs = []
    for sy, sx in zip(*np.nonzero(sub)):
        if seen[sy, sx]:
            continue
        stack, n = [(sy, sx)], 0
        seen[sy, sx] = True
        pts = []
        while stack:
            cy, cx = stack.pop()
            n += 1
            pts.append((cy, cx))
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    ny, nx = cy + dy, cx + dx
                    if 0 <= ny < sub.shape[0] and 0 <= nx < sub.shape[1] and sub[ny, nx] and not seen[ny, nx]:
                        seen[ny, nx] = True
                        stack.append((ny, nx))
        if n >= min_px:
            c = np.mean(pts, 0)
            blobs.append((x0 + c[1], y0 + c[0], n))
    return blobs


rows = []

# --- Figure 4 ------------------------------------------------------------------------------------
m_ring, m_stem = mask(FIG4, "ring"), mask(FIG4, "stem")
draw4 = []
for side, s in (("a", SETS["train"]), ("b", SETS["test"])):
    n = len(s["t"])
    label = "Train Data" if side == "a" else "Test Data"
    # top: output vs target scatter (open circles)
    cal = CAL[f"4{side}_scatter"]
    px, py = to_px(cal, s["t"], s["stored"])
    nx, ny = to_px(cal, s["t"], s["net"])
    ok_s, ok_n = ring_cover(m_ring, px, py) >= 0.4, ring_cover(m_ring, nx, ny) >= 0.4
    reg = (int(cal["x"][0][1] - 1.2 * (cal["x"][1][1] - cal["x"][0][1]) / 7), int(cal["x"][1][1] + 0.6 * (cal["x"][1][1] - cal["x"][0][1]) / 7),
           int(cal["y"][0][1] - 2.7 * (cal["y"][1][1] - cal["y"][0][1]) / 5), int(cal["y"][1][1] + 0.6 * (cal["y"][1][1] - cal["y"][0][1]) / 5))
    left = leftover_marks(m_ring, px, py, RING + 4, reg)
    print("unmatched", side, "scatter", [(round(a), round(b), n) for a, b, n in left])
    tol = 4 * per_px(cal, "y")
    rows.append(dict(panel=f"Fig. 4{side} top ({label}, output vs target)", file_values=n,
                     stored_agree=int(ok_s.sum()), network_agree=int(ok_n.sum()), marks_without_file_value_incl_legend=len(left),
                     tolerance=f"circle of radius {RING} px centred on the value (1 px = {tol / 4:.3f} g/dL)"))
    draw4.append(("scatter", px, py, nx, ny, BOX4[f"4{side}_scatter"], ok_s))
    # middle: error stems, error = target - output
    cal = CAL[f"4{side}_error"]
    k = np.arange(1, n + 1)
    e_st, e_net = s["t"] - s["stored"], s["net_err"]
    px, py = to_px(cal, k, e_st)
    nx, ny = to_px(cal, k, e_net)
    ok_s, ok_n = on_marker(FIG4, m_stem, px, py), on_marker(FIG4, m_stem, nx, ny)
    tol = 4 * per_px(cal, "y")
    # stems are drawn from 0 to the value, so only the dot is tested; blobs = dots away from any value
    reg = (int(cal["x"][0][1]), int(cal["x"][1][1]), int(min(py.min(), cal["y"][0][1]) - 15), int(max(py.max(), cal["y"][1][1]) + 15))
    dots = leftover_marks(eroded(m_stem, 4), px, py, 13, reg, min_px=5)
    print("unmatched", side, "error", [(round(a), round(b), n) for a, b, n in dots])
    rows.append(dict(panel=f"Fig. 4{side} middle ({label}, error stems)", file_values=n,
                     stored_agree=int(ok_s.sum()), network_agree=int(ok_n.sum()), marks_without_file_value_incl_legend=len(dots),
                     tolerance=f"disc of radius 4 px ({tol:.3f} g/dL)"))
    draw4.append(("error", px, py, nx, ny, BOX4[f"4{side}_error"], ok_s))
    # bottom: targets and outputs against sample index (drawn, not counted: a dashed line)
    cal = CAL[f"4{side}_fit"]
    px, py = to_px(cal, k, s["stored"])
    nx, ny = to_px(cal, k, s["net"])
    draw4.append(("fit", px, py, nx, ny, BOX4[f"4{side}_fit"], None))

# --- Figure 5a -----------------------------------------------------------------------------------
m_red, m_blue = mask(FIG5, "red"), mask(FIG5, "blue")
tr, te = SETS["train"], SETS["test"]
p_tr = to_px(CAL5, tr["t"], tr["stored"])
p_te = to_px(CAL5, te["t"], te["stored"])
n_tr = to_px(CAL5, tr["t"], tr["net"])
n_te = to_px(CAL5, te["t"], te["net"])
ok_tr = on_marker(FIG5, m_blue, *p_tr)
ok_te = on_marker(FIG5, m_red, *p_te)
# a red (test) marker can be covered by blue (train) dots and the grey line drawn later: no
# background pixel at its position, but fewer than 3 red pixels
hidden = ~ok_te & (disc_cover(FIG5.min(2) > 225, *p_te) == 0)
reg5 = (96, 1061, 38, 797)
left_red = leftover_marks(m_red, *p_te, 16, reg5)
left_blue = leftover_marks(m_blue, *p_tr, 16, reg5)
tol5 = 4 * per_px(CAL5, "y")
rows.append(dict(panel="Fig. 5a train (blue dots)", file_values=48, stored_agree=int(ok_tr.sum()),
                 network_agree=int(on_marker(FIG5, m_blue, *n_tr).sum()), marks_without_file_value_incl_legend=len(left_blue),
                 tolerance=f"disc of radius 4 px ({tol5:.3f} g/dL)"))
rows.append(dict(panel="Fig. 5a test (red dots)", file_values=20, stored_agree=int(ok_te.sum()),
                 network_agree=int(on_marker(FIG5, m_red, *n_te).sum()), marks_without_file_value_incl_legend=len(left_red),
                 tolerance=f"disc of radius 4 px ({tol5:.3f} g/dL); {int(hidden.sum())} more covered by blue dots or the y = x line"))
rows[-1]["hidden_under_other_marker"] = int(hidden.sum())

with open(HERE / "figure_comparison.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, ["panel", "file_values", "stored_agree", "network_agree", "marks_without_file_value_incl_legend",
                           "hidden_under_other_marker", "tolerance"])
    w.writeheader()
    for r in rows:
        w.writerow({"hidden_under_other_marker": 0, **r})
for r in rows:
    print(r)


# --- drawing -------------------------------------------------------------------------------------
def two_panels(img, title_left, title_right, draw, fname, stacked):
    h, w = img.shape[:2]
    dpi = 100
    if stacked:
        fig, axes = plt.subplots(2, 1, figsize=(w / dpi, 2 * h / dpi + 4.5), dpi=dpi)
    else:
        fig, axes = plt.subplots(1, 2, figsize=(2 * w / dpi, h / dpi + 2.0), dpi=dpi)
    for ax, t in zip(axes, (title_left, title_right)):
        ax.imshow(img, interpolation="nearest")
        ax.set_title(t, fontsize=26 if stacked else 20, pad=12)
        ax.set_axis_off()
    draw(axes[1])
    fig.tight_layout()
    fig.savefig(OUT / fname, dpi=dpi)
    plt.close(fig)


def draw_fig4(ax):
    for kind, px, py, nx, ny, box, ok in draw4:
        top, bottom = box
        inside = (ny >= top) & (ny <= bottom)
        ax.plot(nx[inside], ny[inside], "x", color="blue", ms=10, mew=2)
        ax.plot(nx[ny < top], np.full((ny < top).sum(), top + 6), "^", color="blue", ms=8)
        ax.plot(nx[ny > bottom], np.full((ny > bottom).sum(), bottom - 6), "v", color="blue", ms=8)
        if kind == "fit":
            ax.plot(px, py, "o", mfc="none", mec="red", ms=8, mew=2)
        elif kind == "error":
            ax.plot(px, py, "_", color="red", ms=24, mew=3)
        else:
            ax.plot(px, py, "+", color="red", ms=16, mew=2.5)
    ax.plot([], [], "+", color="red", ms=16, mew=2.5,
            label="MLP_net6.mat stored prediction (trainoutputs / testoutputs = target + TR / TE / TV)")
    ax.plot([], [], "_", color="red", ms=26, mew=3.5, label="target - stored prediction (= minus the noise)")
    ax.plot([], [], "x", color="blue", ms=11, mew=2.5,
            label="the same file's network 'outputs' and its error vectors (trainerror, testerror, valerror)")
    ax.plot([], [], "^", color="blue", ms=8, label="network value outside the axes (arrowhead on the axes edge)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=1, fontsize=20, frameon=True)


def draw_fig5(ax):
    ax.plot(*n_tr, "x", color="cyan", ms=11, mew=2.5)
    ax.plot(*n_te, "x", color="orange", ms=11, mew=2.5)
    ax.plot(*p_tr, "+", color="black", ms=18, mew=2.5)
    ax.plot(*p_te, "+", color="yellow", ms=18, mew=2.5)
    ax.plot([], [], "+", color="black", ms=18, mew=2.5, label="trainoutputs (target + TR), reproduced")
    ax.plot([], [], "+", color="yellow", ms=18, mew=2.5, label="testoutputs (target + TE / TV), reproduced")
    ax.plot([], [], "x", color="cyan", ms=11, mew=2.5, label="network 'outputs', train subjects")
    ax.plot([], [], "x", color="orange", ms=11, mew=2.5, label="network 'outputs', test subjects")
    ax.legend(loc="lower right", bbox_to_anchor=(0.91, 0.21), fontsize=15, frameon=True)


f4 = {r["panel"]: r for r in rows}
n4 = sum(r["stored_agree"] for r in rows if r["panel"].startswith("Fig. 4"))
m4 = sum(r["file_values"] for r in rows if r["panel"].startswith("Fig. 4"))
two_panels(FIG4, "Figure 4 as published",
           f"Fig. 4: {n4} of {m4} scatter circles and error dots sit at a reproduced MLP_net6.mat value "
           f"(network outputs: {sum(r['network_agree'] for r in rows if r['panel'].startswith('Fig. 4'))})",
           draw_fig4, "figure_4_overlay.png", stacked=True)
crop5 = FIG5[:1000, :1160]
n5 = rows[-2]["stored_agree"] + rows[-1]["stored_agree"]
two_panels(crop5, "Figure 5a as published",
           f"Fig. 5a: {n5} of 68 dots at a reproduced value, {rows[-1]['hidden_under_other_marker']} more\n"
           f"covered by other dots; network outputs: {rows[-2]['network_agree'] + rows[-1]['network_agree']} of 68",
           draw_fig5, "figure_5a_overlay.png", stacked=False)
print("wrote", sorted(p.name for p in OUT.glob("*.png")))
