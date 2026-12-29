# Measures non-numerical visual features of the nonsymbolic stimuli and
# their correlations with numerosity (cf. Gebuis & Reynvoet, 2011;
# DeWind et al., 2015).
#
# Features are measured on a high-resolution render of each SVG display
# (same image as the PNGs participants see, at 6 px per SVG unit, so thin
# outlines stay closed). Units are pixels of that render. Numerosity is
# counted in the SVG files (the original generator sometimes placed fewer
# elements than stimuli_counts.xlsx asks for).
#
# Usage:
#   python3 stimulus_features.py            # original stimuli (results/)
#   python3 stimulus_features.py controlled # results_controlled/
#
# Per cluster (one side of a display):
#   N            numerosity (counted in the SVG)
#   N_intended   numerosity in stimuli_counts.xlsx
#   TSA          total surface area of the element silhouettes (drawn
#                pixels weighted by opacity, plus enclosed interiors)
#   ISA          item surface area = TSA / N
#   TP           total perimeter (number of contour pixels)
#   CH           convex hull area of all drawn pixels (= DeWind "field area")
#   sparsity     CH / N (DeWind et al., 2015)
#   coverage     TSA / CH ("density" in Gebuis & Reynvoet, 2011)
#   size         TSA * ISA   (DeWind et al., 2015; orthogonal to N)
#   spacing      CH * sparsity (DeWind et al., 2015; orthogonal to N)
#
# Outputs (feature_analysis/<set>/):
#   features_per_cluster.csv     one row per cluster
#   features_per_display.csv     one row per display (left vs right)
#   correlations_cluster.csv     r(log N, log feature) across clusters
#   correlations_ratio.csv       r(log N ratio, log feature ratio) across
#                                displays + % congruent displays

import os
import re
import sys
import subprocess
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
from PIL import Image
from scipy.spatial import ConvexHull
from scipy.ndimage import binary_erosion, binary_fill_holes
from scipy.stats import pearsonr, spearmanr

STIMULUS_SETS = {
    # name: (svg folder, versions)
    "original": ("results", ["study", "related", "new"]),
    "controlled": (os.path.join("results_controlled", "svg"),
                   ["study", "target", "related", "new"]),
}
set_name = sys.argv[1] if len(sys.argv) > 1 else "original"
svg_folder, versions = STIMULUS_SETS[set_name]
out_folder = os.path.join("feature_analysis", set_name)
render_folder = os.path.join(out_folder, "_hires")
os.makedirs(render_folder, exist_ok=True)

PX_PER_UNIT = 6
DISPLAY_WIDTH = 875   # SVG units

# Rows 46-49 of the Excel file are training-phase stimuli
N_EXPERIMENTAL_TRIALS = 45

FEATURES = ["TSA", "ISA", "TP", "CH", "sparsity", "coverage", "size", "spacing"]


def count_elements(svg_path, midline=437.5):
    """Counts placed elements on each side of an SVG display."""
    counts = {"left": 0, "right": 0}
    for g in ET.parse(svg_path).getroot():
        transform = g.attrib.get("transform", "")
        x = sum(float(m) for m in re.findall(r"translate\(([-\d.e]+)", transform))
        counts["left" if x < midline else "right"] += 1
    return counts


def render(svg_path, png_path):
    """High-resolution render of a display (cached until the SVG changes)."""
    if (not os.path.exists(png_path)
            or os.path.getmtime(png_path) < os.path.getmtime(svg_path)):
        subprocess.run(["inkscape", svg_path, "--export-type=png",
                        f"--export-filename={png_path}", "--export-area-page",
                        f"--export-width={DISPLAY_WIDTH * PX_PER_UNIT}",
                        "--export-background-opacity=0"],
                       check=True, capture_output=True)


def measure_cluster(alpha):
    """Computes the features of one cluster from its alpha channel."""
    mask = binary_fill_holes(alpha > 12)    # silhouettes
    tsa = np.where(alpha > 12, alpha / 255.0, mask).sum()
    tp = int((mask & ~binary_erosion(mask)).sum())
    ys, xs = np.nonzero(mask)
    ch = ConvexHull(np.column_stack([xs, ys])).volume  # 2D volume = area
    return tsa, tp, ch


df = pd.read_excel("stimuli_counts.xlsx")

rows = []
for i, row in df.iterrows():
    trial = i + 1
    for version in versions:
        svg_path = os.path.join(svg_folder, f"trial_{trial}_{version}.svg")
        png_path = os.path.join(render_folder, f"trial_{trial}_{version}.png")
        if not os.path.exists(svg_path):
            print(f"missing, skipped: trial {trial} {version}")
            continue
        render(svg_path, png_path)
        counts = count_elements(svg_path)
        intended = "study" if version == "target" else version

        alpha = np.array(Image.open(png_path).convert("RGBA"))[:, :, 3]
        mid = alpha.shape[1] // 2  # clusters are separated by a wide gap

        for side, a, svg in [("left", alpha[:, :mid], row["left_svg"]),
                             ("right", alpha[:, mid:], row["right_svg"])]:
            n = counts[side]
            tsa, tp, ch = measure_cluster(a.astype(float))
            rows.append({
                "trial": trial,
                "phase": "experimental" if trial <= N_EXPERIMENTAL_TRIALS else "training",
                "version": version, "side": side, "element": svg,
                "N": n, "N_intended": int(row[f"{intended}_{side}"]),
                "TSA": tsa, "ISA": tsa / n, "TP": tp, "CH": ch,
                "sparsity": ch / n, "coverage": tsa / ch,
                "size": tsa * tsa / n, "spacing": ch * ch / n,
            })

clusters = pd.DataFrame(rows)
clusters.to_csv(os.path.join(out_folder, "features_per_cluster.csv"), index=False)

exp = clusters[clusters["phase"] == "experimental"]


# ---------------------------------------------------------------
# 1) Cluster level: does a feature covary with numerosity?
# ---------------------------------------------------------------
cluster_corr = []
for feat in FEATURES:
    r, p = pearsonr(np.log(exp["N"]), np.log(exp[feat]))
    rho, p_rho = spearmanr(exp["N"], exp[feat])
    cluster_corr.append({"feature": feat, "n_clusters": len(exp),
                         "pearson_r_log": r, "p": p,
                         "spearman_rho": rho, "p_spearman": p_rho})
cluster_corr = pd.DataFrame(cluster_corr)
cluster_corr.to_csv(os.path.join(out_folder, "correlations_cluster.csv"), index=False)


# ---------------------------------------------------------------
# 2) Display level: in the comparison, is the more numerous side also
#    larger / denser / etc.? (log ratio left/right)
# ---------------------------------------------------------------
left = exp[exp["side"] == "left"].set_index(["trial", "version"])
right = exp[exp["side"] == "right"].set_index(["trial", "version"])
displays = pd.DataFrame({"logratio_N": np.log(left["N"] / right["N"])})
for feat in FEATURES:
    displays[f"logratio_{feat}"] = np.log(left[feat] / right[feat])
displays = displays.reset_index()
displays.to_csv(os.path.join(out_folder, "features_per_display.csv"), index=False)

ratio_corr = []
for feat in FEATURES:
    x, y = displays["logratio_N"], displays[f"logratio_{feat}"]
    r, p = pearsonr(x, y)
    # congruent = the more numerous side also has the larger feature value
    congruent = (np.sign(x) == np.sign(y)).mean() * 100
    ratio_corr.append({"feature": feat, "n_displays": len(displays),
                       "pearson_r_logratio": r, "p": p,
                       "pct_congruent": congruent})
ratio_corr = pd.DataFrame(ratio_corr)
ratio_corr.to_csv(os.path.join(out_folder, "correlations_ratio.csv"), index=False)


pd.set_option("display.float_format", lambda v: f"{v:.3f}")
short = exp[exp["N"] != exp["N_intended"]]
print(f"\nClusters with fewer elements than intended: {len(short)} of {len(exp)}")
print(f"\nExperimental trials 1-{N_EXPERIMENTAL_TRIALS}: "
      f"{len(exp)} clusters, {len(displays)} displays\n")
print("Cluster level: r(log N, log feature)")
print(cluster_corr.to_string(index=False))
print("\nDisplay level: r(log N_L/N_R, log feature_L/feature_R)")
print(ratio_corr.to_string(index=False))


# ---------------------------------------------------------------
# 3) Target vs study: same features, different layout?
# ---------------------------------------------------------------
if "target" in versions:
    keys = ["trial", "side"]
    study = exp[exp["version"] == "study"].set_index(keys)
    target = exp[exp["version"] == "target"].set_index(keys)
    print("\nTarget vs study: mean |difference| in %")
    for feat in ["N"] + FEATURES:
        diff = (100 * (target[feat] / study[feat] - 1)).abs().mean()
        print(f"  {feat:9s} {diff:5.1f}%")
