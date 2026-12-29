# Generates nonsymbolic stimuli with controlled non-numerical features
# (cf. Gebuis & Reynvoet, 2011; DeWind et al., 2015).
#
# ITEM SIZE IS CONSTANT: every element in every display (both sides, all
# trials and versions) is scaled to the same silhouette area, ITEM_AREA.
# Total area is therefore always proportional to numerosity and cannot be
# controlled independently of it.
#
# Each display gets one 2-level factor, defined relative to the MORE
# numerous cluster:
#
#   spacing  congruent:   more numerous cluster has larger convex hull
#                         AND is sparser (more hull area per item)
#            incongruent: more numerous cluster has smaller convex hull
#                         AND is denser
#
# The factor is balanced across trials, so spacing does not predict which
# side is more numerous. For "related" and "new" displays it is
# re-assigned so that in half of the trials the cue relation is the same
# as in the study display and in half it is flipped.
#
# The "target" display (test phase) has the same elements, counts and
# convex hulls as the study display, but a new spatial layout.
#
# All features refer to the SILHOUETTE of each element (drawn pixels plus
# any enclosed interior, e.g. the transparent white patches of the cow or
# the inside of the outlined arrow), not to its bounding box, so object
# shape does not bias area. Overlap is checked on the silhouettes too, so
# elements never overlap or nest, and every element is always placed.
#
# Output (results_controlled/):
#   svg/trial_<i>_<version>.svg   version = study, target, related, new
#   png/trial_<i>_<version>.png   rendered with Inkscape
#   design.csv                    conditions and features per cluster

import os
import math
import random
import subprocess
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import binary_dilation, binary_fill_holes
from scipy.spatial import ConvexHull

from nonsymbolic import parse_svg

SEED = 2026
random.seed(SEED)
rng = np.random.default_rng(SEED)

svg_folder = "elements_svg"
out_folder = "results_controlled"
cache_folder = os.path.join(out_folder, "_element_cache")

INKSCAPE = "inkscape"
N_EXPERIMENTAL_TRIALS = 45   # rows 46-49 of the Excel file are training

# Display geometry (SVG units, same canvas as the original stimuli)
CLUSTER_SIZE = 350           # each cluster lives in a 350 x 350 box
SPACING = 175                # gap between the two boxes
PNG_WIDTH = 1750             # rendered width in pixels (2 px per unit)
GRID = 2                     # placement grid cells per SVG unit

# Size of every element: silhouette area in SVG units^2 (1 unit = 2 px in
# the PNGs). With up to 98 elements per cluster, values above ~170 no
# longer fit without making the displays denser.
ITEM_AREA = 160

# Feasibility limits
FA_MAX = math.pi * 165 ** 2  # largest convex hull that fits in the box
MARGIN = math.log(1.10)      # how far past "equal" incongruent cues go
# Settings tried in order until a display is feasible:
# (max total area / convex hull, margin). Denser than ~0.22 makes
# the convex hull hard to hit for thin, elongated drawings.
FALLBACKS = [(0.22, MARGIN), (0.22, 0.0), (0.28, MARGIN), (0.28, 0.0)]
GAP = 1.0                    # minimum gap between drawings (units)

svg_ns = "http://www.w3.org/2000/svg"
ET.register_namespace("", svg_ns)


# =====================================================
# ELEMENTS (drawn pixels of each source SVG)
# =====================================================

def load_elements(names, px_per_unit=4):
    """
    Returns {svg name: dict(bx, by, bw, bh, area, alpha)} where (bx, by,
    bw, bh) is the bounding box of the drawing and `area` its silhouette
    area, both in the element's own SVG units, and `alpha` is the cropped
    silhouette (drawn pixels plus enclosed interiors).
    Renders are cached in cache_folder.
    """
    os.makedirs(cache_folder, exist_ok=True)
    elements = {}
    for name in names:
        png = os.path.join(cache_folder, name.replace(".svg", ".png"))
        if not os.path.exists(png):
            _, w, _ = parse_svg(os.path.join(svg_folder, name))
            subprocess.run([INKSCAPE, os.path.join(svg_folder, name),
                            "--export-type=png", f"--export-filename={png}",
                            "--export-area-page",
                            f"--export-width={int(w * px_per_unit)}",
                            "--export-background-opacity=0"],
                           check=True, capture_output=True)
        alpha = np.array(Image.open(png).convert("RGBA"))[:, :, 3] / 255.0
        alpha = np.maximum(alpha, binary_fill_holes(alpha > 0.05))
        ys, xs = np.nonzero(alpha > 0.05)
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        k = px_per_unit
        elements[name] = dict(bx=x0 / k, by=y0 / k,
                              bw=(x1 - x0) / k, bh=(y1 - y0) / k,
                              area=alpha.sum() / k ** 2,
                              alpha=alpha[y0:y1, x0:x1])
    return elements


def element_mask(element, scale):
    """Boolean mask of the scaled drawing on the placement grid."""
    w = max(1, round(element["bw"] * scale * GRID))
    h = max(1, round(element["bh"] * scale * GRID))
    img = Image.fromarray((element["alpha"] * 255).astype(np.uint8))
    return np.array(img.resize((w, h), Image.BILINEAR)) > 127


# =====================================================
# CONDITIONS
# =====================================================

def balanced(levels, n):
    """n values cycling through levels, shuffled."""
    values = [levels[i % len(levels)] for i in range(n)]
    random.shuffle(values)
    return values


def assign_conditions(n_trials):
    """
    Returns {(trial, version): spacing} with 'cong' / 'incong'.
    Study: balanced. Related and new: same as study in half of the trials
    and flipped in the other half, balanced within each study condition.
    Training trials are assigned the same way, separately.
    """
    flip = {"cong": "incong", "incong": "cong"}

    conditions = {}
    for trials in [range(1, N_EXPERIMENTAL_TRIALS + 1),
                   range(N_EXPERIMENTAL_TRIALS + 1, n_trials + 1)]:
        trials = list(trials)
        study = balanced(["cong", "incong"], len(trials))
        for t, spacing in zip(trials, study):
            conditions[(t, "study")] = spacing
            conditions[(t, "target")] = spacing
        for version in ["related", "new"]:
            for level in ["cong", "incong"]:
                group = [t for t, sp in zip(trials, study) if sp == level]
                for t, flipped in zip(group, balanced([False, True], len(group))):
                    conditions[(t, version)] = flip[level] if flipped else level
    return conditions


# =====================================================
# TARGET FEATURES FOR ONE DISPLAY
# =====================================================

def item_scale(element):
    """Scale that gives the element a silhouette area of ITEM_AREA."""
    return math.sqrt(ITEM_AREA / element["area"])


def solve_display(n_left, n_right, spacing, max_coverage, margin):
    """
    Picks the convex hull area (FA) of both clusters so that the spacing
    condition holds and everything fits. Item size is fixed.
    Returns {'left': FA, 'right': FA}, or None.

    With n = log(N_more / N_less):
      log FA ratio = n + margin (congruent) or -margin (incongruent)
    """
    more = "left" if n_left > n_right else "right"
    less = "right" if more == "left" else "left"
    N = {"left": n_left, "right": n_right}
    n = math.log(N[more] / N[less])
    b = n + margin if spacing == "cong" else -margin   # log FA ratio

    # Candidate hull areas of the less numerous cluster
    candidates = np.exp(np.linspace(math.log(2000), math.log(FA_MAX), 1000))
    fa = {less: candidates, more: candidates * math.exp(b)}

    ok = np.ones_like(candidates, dtype=bool)
    for side in ["left", "right"]:
        ok &= fa[side] <= FA_MAX
        ok &= N[side] * ITEM_AREA / fa[side] <= max_coverage

    idx = np.flatnonzero(ok)
    if len(idx) == 0:
        return None
    i = idx[rng.integers(len(idx))]
    return {side: float(fa[side][i]) for side in ["left", "right"]}


# =====================================================
# PLACEMENT
# =====================================================

def hull_area(mask, positions):
    """Convex hull area (SVG units^2) of all placed drawings."""
    ys, xs = np.nonzero(mask)
    pts = np.column_stack([xs, ys])
    pts = pts[ConvexHull(pts).vertices]          # hull of one drawing
    corners = np.vstack([pts + d for d in [(0, 0), (1, 0), (0, 1), (1, 1)]])
    allpts = np.vstack([corners + p for p in positions])
    return ConvexHull(allpts).volume / GRID ** 2


def place_in_disk(mask, n, radius, max_attempts=100000):
    """
    Random placement of n copies of `mask` whose centres lie uniformly
    in a disk, with no two drawings closer than GAP. Returns top-left
    grid positions or None.
    """
    pad = max(1, round(GAP * GRID))
    size = CLUSTER_SIZE * GRID
    h, w = mask.shape
    if w > size or h > size:
        return None
    grown = binary_dilation(np.pad(mask, pad), iterations=pad)
    occupied = np.zeros((size + 2 * pad, size + 2 * pad), dtype=bool)
    c = size / 2
    r_max = radius * GRID

    positions = []
    for _ in range(max_attempts):
        r = r_max * math.sqrt(random.random())
        angle = random.uniform(0, 2 * math.pi)
        x = int(round(c + r * math.cos(angle) - w / 2))
        y = int(round(c + r * math.sin(angle) - h / 2))
        if x < 0 or y < 0 or x + w > size or y + h > size:
            continue
        window = occupied[y:y + h + 2 * pad, x:x + w + 2 * pad]
        if np.any(window & grown):
            continue
        occupied[y + pad:y + pad + h, x + pad:x + pad + w] |= mask
        positions.append((x, y))
        if len(positions) == n:
            return np.array(positions)
    return None


def place_cluster(mask, n, fa_target, tolerance=0.03):
    """
    Places exactly n drawings so that their convex hull is within
    `tolerance` of fa_target. Returns (positions in SVG units, hull area).
    """
    h, w = mask.shape
    radius = max(math.sqrt(fa_target / math.pi) - max(w, h) / GRID / 2, 1)
    best = None
    failures = 0
    for _ in range(40):
        positions = place_in_disk(mask, n, radius)
        if positions is None:
            failures += 1
            if failures == 6:
                break
            radius *= 1.05          # too crowded: spread out a little
            continue
        fa = hull_area(mask, positions)
        error = abs(fa / fa_target - 1)
        if best is None or error < best[2]:
            best = (positions / GRID, fa, error)
        if error <= tolerance:
            break
        radius *= math.sqrt(fa_target / fa)
    if best is None:
        raise RuntimeError(f"could not place {n} elements")
    return best[0], best[1]


def place_display(el, N, solution, spacing, attempts=5):
    """
    Places both clusters of a display. Retries if convex hull errors
    break the spacing condition. Returns {side: (positions, hull area)}
    or None.
    """
    more = "left" if N["left"] > N["right"] else "right"
    less = "right" if more == "left" else "left"
    for _ in range(attempts):
        placed = {}
        try:
            for side in ["left", "right"]:
                mask = element_mask(el[side], item_scale(el[side]))
                placed[side] = place_cluster(mask, N[side], solution[side])
        except RuntimeError:
            return None
        fa_ratio = placed[more][1] / placed[less][1]
        if spacing == "cong":
            holds = fa_ratio > N[more] / N[less]   # larger hull AND sparser
        else:
            holds = fa_ratio < 1                   # smaller hull AND denser
        if holds:
            return placed
    return None


# =====================================================
# SVG OUTPUT
# =====================================================

def write_display(path, clusters):
    """clusters: list of (svg file, element, scale, positions, x offset)."""
    main_svg = ET.Element("{%s}svg" % svg_ns,
                          width=str(2 * CLUSTER_SIZE + SPACING),
                          height=str(CLUSTER_SIZE))
    for svg_file, element, scale, positions, x_offset in clusters:
        root, _, _ = parse_svg(svg_file)
        for x, y in positions:
            # shift so the drawing's bounding box starts at (x, y)
            tx = x + x_offset - element["bx"] * scale
            ty = y - element["by"] * scale
            g = ET.SubElement(main_svg, "{%s}g" % svg_ns,
                              transform=f"translate({tx},{ty}) scale({scale})")
            for child in list(root):
                g.append(child)
    ET.ElementTree(main_svg).write(path)


def render_png(svg_path, png_path):
    subprocess.run([INKSCAPE, svg_path, "--export-type=png",
                    f"--export-filename={png_path}", "--export-area-page",
                    f"--export-width={PNG_WIDTH}",
                    "--export-background-opacity=0"],
                   check=True, capture_output=True)


# =====================================================
# MAIN
# =====================================================

if __name__ == "__main__":
    os.makedirs(os.path.join(out_folder, "svg"), exist_ok=True)
    os.makedirs(os.path.join(out_folder, "png"), exist_ok=True)

    df = pd.read_excel("stimuli_counts.xlsx")
    names = sorted(set(df["left_svg"]) | set(df["right_svg"]))
    elements = load_elements(names)
    conditions = assign_conditions(len(df))

    design = []
    for i, row in df.iterrows():
        trial = i + 1
        el = {"left": elements[row["left_svg"]],
              "right": elements[row["right_svg"]]}

        placements = {}
        for version in ["study", "related", "new"]:
            n_left, n_right = int(row[f"{version}_left"]), int(row[f"{version}_right"])
            N = {"left": n_left, "right": n_right}
            spacing = conditions[(trial, version)]
            # the target reuses the study features with a new layout
            layouts = ["study", "target"] if version == "study" else [version]

            # draw feasible features until every layout can be placed
            for _ in range(30):
                for max_coverage, margin in FALLBACKS:
                    solution = solve_display(n_left, n_right, spacing,
                                             max_coverage, margin)
                    if solution is not None:
                        break
                if solution is None:
                    raise RuntimeError(f"trial {trial} {version}: no feasible "
                                       f"hulls for {n_left} vs {n_right}")
                placed = [place_display(el, N, solution, spacing) for _ in layouts]
                if all(p is not None for p in placed):
                    break
            else:
                raise RuntimeError(f"trial {trial} {version}: placement failed")

            for layout, p in zip(layouts, placed):
                placements[layout] = (n_left, n_right, spacing, margin,
                                      max_coverage, solution, p)

        for version in ["study", "target", "related", "new"]:
            (n_left, n_right, spacing, margin,
             max_coverage, solution, placed) = placements[version]
            N = {"left": n_left, "right": n_right}

            clusters = []
            for side, svg_name, x_offset in [
                    ("left", row["left_svg"], 0),
                    ("right", row["right_svg"], CLUSTER_SIZE + SPACING)]:
                n = N[side]
                element = el[side]
                scale, fa_target = item_scale(element), solution[side]
                positions, fa_placed = placed[side]
                clusters.append((os.path.join(svg_folder, svg_name), element,
                                 scale, positions, x_offset))
                design.append({
                    "trial": trial,
                    "phase": "experimental" if trial <= N_EXPERIMENTAL_TRIALS else "training",
                    "version": version, "side": side, "element": svg_name,
                    "N": n,
                    "spacing_condition": spacing, "margin": margin,
                    "max_coverage": max_coverage,
                    "scale": scale,
                    "ISA_target": element["area"] * scale ** 2,
                    "TSA_target": n * element["area"] * scale ** 2,
                    "FA_target": fa_target, "FA_placed": fa_placed,
                })

            svg_path = os.path.join(out_folder, "svg", f"trial_{trial}_{version}.svg")
            png_path = os.path.join(out_folder, "png", f"trial_{trial}_{version}.png")
            write_display(svg_path, clusters)
            render_png(svg_path, png_path)
            print(f"trial {trial} {version}: {n_left} vs {n_right}, "
                  f"spacing={spacing}, margin={margin:.2f}")

    pd.DataFrame(design).to_csv(os.path.join(out_folder, "design.csv"), index=False)
    print(f"\nSaved to {out_folder}/ (seed {SEED})")
