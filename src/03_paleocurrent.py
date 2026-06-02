"""
03_paleocurrent.py
Module 3 — Paleocurrent & Reservoir Orientation Analysis

RESERVOIR ENGINEERING RELEVANCE:
  Paleocurrent vector mean ties directly to sweep efficiency:
  - Sandstone bodies elongate in paleoflow direction (fluvial point bars, channel fills)
  - In a waterflood or CBM dewatering scenario, injector-producer alignment
    PARALLEL to sandstone elongation = line-drive pattern (high sweep efficiency)
  - PERPENDICULAR alignment → 5-spot pattern → better areal sweep but lower
    connectivity per well pair
  - Optimal well azimuth = perpendicular to paleoflow if wells are targeting
    maximum reservoir intersection width

Run standalone:
  python src/03_paleocurrent.py
"""

import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.patches as patches
import matplotlib.patheffects as pe
from matplotlib.gridspec import GridSpec
from scipy.stats import circmean

from field_data import PALEOCURRENT_RAW, LITHOLOG_RAMNAGAR, LITHOLOG_SHUNURI
from utils import (parse_paleocurrent, save_json, save_figure,
                   PETREL_STYLE, compute_ntg)

RESERVOIR_FACIES = ("Sandstone",)


# ─────────────────────────────────────────────────────────────────────────────
def circular_stats(azimuths: list[float]) -> dict:
    """Compute full circular statistics from paleocurrent azimuths."""
    az = np.array(azimuths)
    n  = len(az)
    az_r = np.radians(az)
    Cx = np.mean(np.cos(az_r))
    Cy = np.mean(np.sin(az_r))
    R  = np.sqrt(Cx**2 + Cy**2)          # mean resultant length (0–1)
    mean_az = (np.degrees(np.arctan2(Cy, Cx))) % 360
    circ_std = np.degrees(np.sqrt(-2 * np.log(R))) if R > 0 else 90.0
    # Rayleigh test p-value (approx)
    rayleigh_z = n * R**2
    rayleigh_p = np.exp(-rayleigh_z) if rayleigh_z < 500 else 0.0
    return {
        "n": n,
        "vector_mean_deg": round(mean_az, 1),
        "resultant_R": round(R, 4),
        "circular_std_deg": round(circ_std, 1),
        "rayleigh_z": round(float(rayleigh_z), 3),
        "rayleigh_p_approx": round(float(rayleigh_p), 5),
        "significance": "Strong preferred direction (p<0.05)" if rayleigh_p < 0.05 else "Not significant",
    }


# ─────────────────────────────────────────────────────────────────────────────
def sweep_efficiency_analysis(mean_az_deg: float, ntg_ram: dict, ntg_shun: dict) -> dict:
    """
    Derive well placement recommendations from paleocurrent vector mean.

    Line-drive pattern:  injectors & producers aligned PARALLEL to sandstone
                         elongation (= paleoflow direction). High sweep in
                         the high-perm direction along channel axis.
    5-spot pattern:      equal spacing in all directions. Better for
                         heterogeneous or isotropic reservoirs.
    Optimal well azimuth for max reservoir intersection width:
                         PERPENDICULAR to paleoflow.
    """
    ss_elongation_az = mean_az_deg % 360         # sandstone body long axis
    optimal_well_az  = (mean_az_deg + 90) % 360  # max width intersection
    line_drive_az    = mean_az_deg % 360          # parallel to elongation

    # OGIP proxy (schematic):  OGIP = A × h × φ × Sg × NTG / Bg
    # NTG directly multiplies OGIP — higher NTG → more gas in place
    # Assume: A=1 km², h=18m, φ=0.12, Sg=0.95, Bg=0.003 (reservoir conditions)
    A_km2, phi, Sg, Bg = 1.0, 0.12, 0.95, 0.003
    h_ram  = ntg_ram["gross_m"]
    h_shun = ntg_shun["gross_m"]
    ogip_ram  = (A_km2 * 1e6) * h_ram  * phi * Sg * ntg_ram["ntg"]  / Bg / 1e6  # MMscf/km²
    ogip_shun = (A_km2 * 1e6) * h_shun * phi * Sg * ntg_shun["ntg"] / Bg / 1e6

    return {
        "sandstone_elongation_azimuth_deg": round(ss_elongation_az, 1),
        "optimal_well_azimuth_deg":         round(optimal_well_az, 1),
        "line_drive_injector_azimuth_deg":  round(line_drive_az, 1),
        "recommended_pattern":              "Line-drive (injectors N–S, producers N–S, spaced E–W)",
        "ntg_ramnagar":                     ntg_ram,
        "ntg_shunuri":                      ntg_shun,
        "schematic_OGIP_ramnagar_MMscf_per_km2":  round(ogip_ram, 1),
        "schematic_OGIP_shunuri_MMscf_per_km2":   round(ogip_shun, 1),
        "reservoir_engineering_note": (
            f"Sandstone bodies elongated ~{ss_elongation_az:.0f}° (paleoflow direction). "
            f"Line-drive pattern: align injector-producer rows at {line_drive_az:.0f}°. "
            f"Optimal well azimuth for max reservoir width: {optimal_well_az:.0f}°. "
            f"NTG (Ramnagar) = {ntg_ram['ntg']:.2f} → "
            f"schematic OGIP ≈ {ogip_ram:.0f} MMscf/km². "
            "Higher NTG in channel sandstones directly multiplies OGIP/reserves."
        ),
    }


# ─────────────────────────────────────────────────────────────────────────────
def plot_paleocurrent(azimuths, stats, sweep, out_plots):
    """
    Petrel-style 4-panel figure:
    [A] Paleocurrent rose with vector mean arrow
    [B] Reservoir geometry map (schematic, with well patterns)
    [C] NTG bar chart
    [D] OGIP sensitivity to NTG
    """
    fig = plt.figure(figsize=(18, 14))
    fig.patch.set_facecolor(PETREL_STYLE["bg_dark"])
    gs = GridSpec(2, 3, figure=fig, hspace=0.38, wspace=0.32,
                  left=0.05, right=0.97, top=0.92, bottom=0.06)

    ax_rose  = fig.add_subplot(gs[0, 0], projection="polar")
    ax_map   = fig.add_subplot(gs[0, 1])
    ax_ntg   = fig.add_subplot(gs[0, 2])
    ax_ogip  = fig.add_subplot(gs[1, 0])
    ax_table = fig.add_subplot(gs[1, 1:])

    az_rad = np.radians(azimuths)
    mean_r = np.radians(stats["vector_mean_deg"])
    R      = stats["resultant_R"]

    # ── A: ROSE DIAGRAM ───────────────────────────────────────────────────
    ax_rose.set_facecolor(PETREL_STYLE["bg_panel"])
    n_bins = 24
    bins   = np.linspace(0, 2*np.pi, n_bins + 1)
    counts, edges = np.histogram(az_rad, bins=bins)
    width = edges[1] - edges[0]
    bar_c = plt.cm.Blues_r(0.3 + 0.7 * counts / (counts.max() + 1e-6))
    ax_rose.bar(edges[:-1], counts + 0.05, width=width, color=bar_c,
                edgecolor=PETREL_STYLE["bg_dark"], linewidth=0.3, alpha=0.95)
    # Vector mean arrow
    r_arrow = (counts.max() + 0.5) * 1.05
    ax_rose.annotate("", xy=(mean_r, r_arrow), xytext=(0, 0),
                     arrowprops=dict(arrowstyle="-|>", color=PETREL_STYLE["accent_gold"],
                                     lw=3, mutation_scale=18))
    ax_rose.text(mean_r, r_arrow * 1.12,
                 f"{stats['vector_mean_deg']:.0f}°\nR={R:.2f}",
                 color=PETREL_STYLE["accent_gold"], fontsize=9.5,
                 fontweight="bold", ha="center",
                 path_effects=[pe.withStroke(linewidth=2.5, foreground="black")])
    # Uncertainty cone (±CSD)
    csd_r = np.radians(stats["circular_std_deg"])
    theta_cone = np.linspace(mean_r - csd_r, mean_r + csd_r, 30)
    ax_rose.fill_between(theta_cone, 0, r_arrow * 0.85,
                          color=PETREL_STYLE["accent_gold"], alpha=0.12)
    ax_rose.set_theta_zero_location("N"); ax_rose.set_theta_direction(-1)
    ax_rose.set_xticks(np.radians([0,45,90,135,180,225,270,315]))
    ax_rose.set_xticklabels(["N","NE","E","SE","S","SW","W","NW"],
                             fontsize=10, color=PETREL_STYLE["text_white"])
    ax_rose.set_yticklabels([]); ax_rose.tick_params(colors=PETREL_STYLE["text_white"])
    ax_rose.set_title(
        f"Paleocurrent Rose — Shunuri Village\n"
        f"Panchet Fm  (n={stats['n']}, CSD={stats['circular_std_deg']:.1f}°)",
        color=PETREL_STYLE["accent_gold"], fontsize=10, fontweight="bold", pad=22)

    # ── B: RESERVOIR GEOMETRY SCHEMATIC ─────────────────────────────────
    ax_map.set_facecolor(PETREL_STYLE["bg_panel"])
    for spine in ax_map.spines.values():
        spine.set_edgecolor(PETREL_STYLE["grid_color"])
    ax_map.set_xlim(-1, 1); ax_map.set_ylim(-1, 1)
    ax_map.set_aspect("equal")
    ax_map.axis("off")

    # Draw elongated sandstone body
    ss_angle_rad = np.radians(stats["vector_mean_deg"])
    ss_len = 0.75; ss_wid = 0.28
    dx = ss_len/2 * np.sin(ss_angle_rad)
    dy = ss_len/2 * np.cos(ss_angle_rad)
    from matplotlib.patches import Ellipse
    ell = Ellipse((0, 0), width=ss_wid, height=ss_len,
                   angle=-(stats["vector_mean_deg"]-90),
                   facecolor=PETREL_STYLE["sand_color"],
                   edgecolor=PETREL_STYLE["accent_gold"],
                   linewidth=2, alpha=0.5, zorder=3)
    ax_map.add_patch(ell)
    ax_map.text(0, 0, "Sandstone\nbody", ha="center", va="center",
                fontsize=8, color=PETREL_STYLE["bg_dark"],
                fontweight="bold", zorder=4)

    # Paleoflow arrow
    ax_map.annotate("", xy=(dx*0.95, dy*0.95), xytext=(-dx*0.7, -dy*0.7),
                    arrowprops=dict(arrowstyle="-|>", color=PETREL_STYLE["accent_blue"],
                                    lw=2.5, mutation_scale=15))
    ax_map.text(dx*0.8, dy*1.05, f"Paleoflow\n{stats['vector_mean_deg']:.0f}°",
                color=PETREL_STYLE["accent_blue"], fontsize=8.5, fontweight="bold",
                ha="center")

    # Line-drive well pattern (injectors & producers along elongation)
    line_r = np.radians(sweep["line_drive_injector_azimuth_deg"])
    perp_r = np.radians(sweep["optimal_well_azimuth_deg"])
    spacing_along = 0.30
    spacing_perp  = 0.26
    for i, offset in enumerate([-1, 0, 1]):
        # Producer wells along elongation axis
        px = offset * spacing_along * np.sin(line_r)
        py = offset * spacing_along * np.cos(line_r)
        ax_map.plot(px, py, "^", color=PETREL_STYLE["accent_green"],
                    markersize=11, zorder=6,
                    label="Producer" if i == 0 else "")
        # Injector wells perpendicular
        ix = offset * spacing_along * np.sin(line_r) + spacing_perp * np.sin(perp_r)
        iy = offset * spacing_along * np.cos(line_r) + spacing_perp * np.cos(perp_r)
        ax_map.plot(ix, iy, "v", color=PETREL_STYLE["accent_red"],
                    markersize=10, zorder=6,
                    label="Injector" if i == 0 else "")
        ax_map.plot([px, ix], [py, iy], "--",
                    color=PETREL_STYLE["text_subtle"], linewidth=0.8, alpha=0.6)

    ax_map.legend(loc="lower right", fontsize=8, facecolor=PETREL_STYLE["bg_dark"],
                  labelcolor=PETREL_STYLE["text_white"], framealpha=0.85)
    ax_map.set_title(
        "Reservoir Geometry & Well Pattern\n"
        f"Line-drive | Inj→{sweep['line_drive_injector_azimuth_deg']:.0f}° | "
        f"Prod⊥{sweep['optimal_well_azimuth_deg']:.0f}°",
        color=PETREL_STYLE["accent_gold"], fontsize=10, fontweight="bold")
    # North arrow
    ax_map.annotate("N", xy=(0.93, 0.93), xycoords="axes fraction",
                    color="white", fontsize=12, fontweight="bold", ha="center")
    ax_map.annotate("", xy=(0.93, 0.97), xytext=(0.93, 0.89),
                    xycoords="axes fraction",
                    arrowprops=dict(arrowstyle="-|>", color="white", lw=1.5))

    # ── C: NTG BAR CHART ─────────────────────────────────────────────────
    ax_ntg.set_facecolor(PETREL_STYLE["bg_panel"])
    wells = ["Ramnagar\n(Barakar Fm)", "Shunuri\n(Panchet Fm)"]
    ntg_v = [sweep["ntg_ramnagar"]["ntg"], sweep["ntg_shunuri"]["ntg"]]
    net_v = [sweep["ntg_ramnagar"]["net_m"], sweep["ntg_shunuri"]["net_m"]]
    coal_v= [sweep["ntg_ramnagar"]["coal_m"], sweep["ntg_shunuri"]["coal_m"]]
    bars_ntg = ax_ntg.bar(wells, ntg_v,
                           color=[PETREL_STYLE["accent_green"] if v > 0.4
                                  else PETREL_STYLE["accent_gold"] for v in ntg_v],
                           edgecolor="white", linewidth=0.8, width=0.5, alpha=0.9)
    for bar, ntg_, net_, coal_ in zip(bars_ntg, ntg_v, net_v, coal_v):
        ax_ntg.text(bar.get_x() + bar.get_width()/2,
                    bar.get_height() + 0.012,
                    f"NTG={ntg_:.2f}\nNet={net_:.1f}m\nCoal={coal_:.1f}m",
                    ha="center", va="bottom",
                    color=PETREL_STYLE["text_white"], fontsize=9, fontweight="bold")
    ax_ntg.axhline(0.4, color=PETREL_STYLE["accent_gold"], linewidth=1.5,
                    linestyle="--", label="NTG=0.40 (economic threshold)")
    ax_ntg.set_ylim(0, 1.0)
    ax_ntg.set_ylabel("Net-to-Gross (NTG)", color=PETREL_STYLE["text_white"], fontsize=10)
    ax_ntg.set_title("Net-to-Gross Ratio\nNTG × Gross H = Net Pay → OGIP Input",
                     color=PETREL_STYLE["accent_gold"], fontsize=10, fontweight="bold")
    ax_ntg.tick_params(colors=PETREL_STYLE["text_white"], labelsize=9)
    for spine in ax_ntg.spines.values():
        spine.set_edgecolor(PETREL_STYLE["grid_color"])
    ax_ntg.legend(fontsize=8, facecolor=PETREL_STYLE["bg_panel"],
                  labelcolor=PETREL_STYLE["text_white"], framealpha=0.85)
    ax_ntg.grid(axis="y", color=PETREL_STYLE["grid_color"],
                 linewidth=0.5, linestyle="--", alpha=0.6)
    ax_ntg.yaxis.label.set_color(PETREL_STYLE["text_white"])

    # ── D: OGIP SENSITIVITY TO NTG ──────────────────────────────────────
    ax_ogip.set_facecolor(PETREL_STYLE["bg_panel"])
    ntg_range = np.linspace(0.1, 0.9, 100)
    # OGIP = A × h × φ × Sg × NTG / Bg   (schematic per km² per gross interval)
    phi, Sg, Bg = 0.12, 0.95, 0.003
    for h_gross, col, label in [
        (18, PETREL_STYLE["accent_green"], "Ramnagar (18m gross)"),
        (10, PETREL_STYLE["accent_blue"],  "Shunuri (10.5m gross)"),
    ]:
        ogip = (1e6) * h_gross * phi * Sg * ntg_range / Bg / 1e6
        ax_ogip.plot(ntg_range, ogip, color=col, linewidth=2.5, label=label)

    for ntg_, col_ in [
        (sweep["ntg_ramnagar"]["ntg"], PETREL_STYLE["accent_green"]),
        (sweep["ntg_shunuri"]["ntg"],  PETREL_STYLE["accent_blue"]),
    ]:
        h_ = 18 if col_ == PETREL_STYLE["accent_green"] else 10.5
        ogip_ = 1e6 * h_ * phi * Sg * ntg_ / Bg / 1e6
        ax_ogip.axvline(ntg_, color=col_, linewidth=1.5, linestyle=":",  alpha=0.8)
        ax_ogip.scatter([ntg_], [ogip_], color=col_, s=80, zorder=6)
        ax_ogip.text(ntg_ + 0.015, ogip_ + 0.02,
                     f"NTG={ntg_:.2f}\n{ogip_:.1f} MMscf",
                     color=col_, fontsize=8, fontweight="bold")

    ax_ogip.set_xlabel("Net-to-Gross (NTG)", color=PETREL_STYLE["text_white"], fontsize=10)
    ax_ogip.set_ylabel("Schematic OGIP (MMscf/km²)", color=PETREL_STYLE["text_white"], fontsize=10)
    ax_ogip.set_title("OGIP Sensitivity to NTG\nOGIP = A·h·φ·Sg·NTG / Bg",
                      color=PETREL_STYLE["accent_gold"], fontsize=10, fontweight="bold")
    ax_ogip.tick_params(colors=PETREL_STYLE["text_white"], labelsize=9)
    ax_ogip.xaxis.label.set_color(PETREL_STYLE["text_white"])
    ax_ogip.yaxis.label.set_color(PETREL_STYLE["text_white"])
    for spine in ax_ogip.spines.values():
        spine.set_edgecolor(PETREL_STYLE["grid_color"])
    ax_ogip.grid(color=PETREL_STYLE["grid_color"], linewidth=0.5,
                  linestyle="--", alpha=0.6)
    ax_ogip.legend(fontsize=8.5, facecolor=PETREL_STYLE["bg_panel"],
                   labelcolor=PETREL_STYLE["text_white"], framealpha=0.85)

    # ── E: SUMMARY TABLE ─────────────────────────────────────────────────
    ax_table.set_facecolor(PETREL_STYLE["bg_panel"])
    ax_table.axis("off")
    rows_t = [
        ["Parameter",                "Value",                "Reservoir Engineering Implication"],
        ["Paleoflow vector mean",    f"{stats['vector_mean_deg']:.0f}° (~SW)",
         "Sandstone bodies elongated SW-NE → channel connectivity in that direction"],
        ["Resultant R (consistency)",f"{stats['resultant_R']:.3f}",
         "R>0.7 = strong preferred direction → anisotropic permeability confirmed"],
        ["Circular Std Dev",         f"{stats['circular_std_deg']:.1f}°",
         "<30° = low dispersion → consistent braided fluvial transport regime"],
        ["Rayleigh Test",            stats["significance"],
         "Directional signal statistically significant → use for well planning"],
        ["NTG (Ramnagar)",           f"{sweep['ntg_ramnagar']['ntg']:.2f}  ({sweep['ntg_ramnagar']['net_m']:.1f}m net / {sweep['ntg_ramnagar']['gross_m']:.1f}m gross)",
         "NTG multiplies OGIP → Ramnagar reservoir viable for CBM development"],
        ["NTG (Shunuri)",            f"{sweep['ntg_shunuri']['ntg']:.2f}  ({sweep['ntg_shunuri']['net_m']:.1f}m net / {sweep['ntg_shunuri']['gross_m']:.1f}m gross)",
         "Lower NTG → more shale baffles → compartmentalised reservoir; beware sweep"],
        ["Recommended well pattern", sweep["recommended_pattern"],
         "Maximises sweep along SS body long axis; reduces water cut during dewatering"],
        ["OGIP proxy (Ramnagar)",    f"{sweep['schematic_OGIP_ramnagar_MMscf_per_km2']:.0f} MMscf/km²",
         "Schematic: A=1km², φ=12%, Sg=0.95, Bg=0.003; refine with log data"],
    ]
    col_widths = [0.22, 0.26, 0.52]
    row_h = 1.0 / (len(rows_t) + 0.5)
    for ri, row_r in enumerate(rows_t):
        x = 0.0
        for ci, (cell, cw) in enumerate(zip(row_r, col_widths)):
            bg = PETREL_STYLE["accent_gold"] if ri == 0 else (
                 PETREL_STYLE["bg_dark"] if ri % 2 == 0 else PETREL_STYLE["bg_panel"])
            fc = PETREL_STYLE["bg_dark"] if ri == 0 else PETREL_STYLE["text_white"]
            fw = "bold" if ri == 0 or ci == 0 else "normal"
            ax_table.text(x + cw/2, 1 - (ri + 0.5)*row_h, cell,
                          ha="center", va="center", fontsize=7.5,
                          color=fc, fontweight=fw,
                          transform=ax_table.transAxes,
                          bbox=dict(boxstyle="round,pad=0.15", facecolor=bg,
                                    edgecolor=PETREL_STYLE["grid_color"], alpha=0.95))
            x += cw

    fig.suptitle(
        "Module 3 — Paleocurrent & Reservoir Orientation Analysis | Shunuri Village\n"
        "Panchet / Barakar Formation | CBM Sweep Efficiency & Well Placement",
        color=PETREL_STYLE["accent_gold"], fontsize=13, fontweight="bold", y=0.97)

    save_figure(fig, os.path.join(out_plots, "paleocurrent_rose.png"), dpi=230)


# ─────────────────────────────────────────────────────────────────────────────
def run(out_dir="outputs/"):
    out_plots  = os.path.join(out_dir, "plots")
    out_metrics= os.path.join(out_dir, "metrics")
    out_field  = os.path.join(out_dir, "field_data")
    for d in [out_plots, out_metrics, out_field]:
        os.makedirs(d, exist_ok=True)

    print("\n" + "═"*60)
    print("  MODULE 3 — Paleocurrent & Reservoir Orientation")
    print("═"*60)

    azimuths = [parse_paleocurrent(s) for s in PALEOCURRENT_RAW]
    azimuths = [a for a in azimuths if a is not None]
    stats    = circular_stats(azimuths)
    print(f"  Vector mean={stats['vector_mean_deg']:.1f}°  "
          f"R={stats['resultant_R']:.3f}  CSD={stats['circular_std_deg']:.1f}°  "
          f"{stats['significance']}")

    ntg_ram  = compute_ntg(LITHOLOG_RAMNAGAR)
    ntg_shun = compute_ntg(LITHOLOG_SHUNURI)
    print(f"  NTG Ramnagar={ntg_ram['ntg']:.2f}  NTG Shunuri={ntg_shun['ntg']:.2f}")

    sweep = sweep_efficiency_analysis(stats["vector_mean_deg"], ntg_ram, ntg_shun)
    plot_paleocurrent(azimuths, stats, sweep, out_plots)

    # Save CSVs
    pd.DataFrame({
        "measurement": PALEOCURRENT_RAW,
        "azimuth_deg": [parse_paleocurrent(s) for s in PALEOCURRENT_RAW],
    }).to_csv(os.path.join(out_field, "paleocurrent_data.csv"), index=False)

    # Metrics JSON
    save_json({**stats, **sweep}, os.path.join(out_metrics, "paleocurrent_stats.json"))
    save_json({
        "ntg_ramnagar":  ntg_ram,
        "ntg_shunuri":   ntg_shun,
        "OGIP_ramnagar_MMscf_per_km2": sweep["schematic_OGIP_ramnagar_MMscf_per_km2"],
        "OGIP_shunuri_MMscf_per_km2":  sweep["schematic_OGIP_shunuri_MMscf_per_km2"],
        "note": "OGIP = A × h × φ × Sg × NTG / Bg; A=1km², φ=0.12, Sg=0.95, Bg=0.003",
    }, os.path.join(out_metrics, "net_to_gross.json"))
    print("  ✓  Module 3 complete\n")
    return stats, sweep


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="outputs/")
    args = p.parse_args()
    run(args.out)
