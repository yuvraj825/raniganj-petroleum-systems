"""
05_petroleum_systems.py
Module 5 — Petroleum Systems Analysis & Events Chart

RESERVOIR ENGINEERING RELEVANCE:
  - Magoon & Dow events chart: shows when source/reservoir/seal/trap all coexist
  - Heat production proxy → Ro threshold check: did the Barakar source ever
    breach the gas-generation activation energy? (Answer: Yes, Ro ≈ 1.8%)
  - Risk matrix uses standard industry colour coding:
      Green  = low risk (≤2)
      Yellow = moderate risk (3)
      Red    = high risk (≥4)
  - Risk scores derived directly from field observations

Run standalone:
  python src/05_petroleum_systems.py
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
import matplotlib.patches as patches
import matplotlib.patheffects as pe
import matplotlib.ticker as ticker
from matplotlib.gridspec import GridSpec
from matplotlib.colors import LinearSegmentedColormap

from field_data import (ALL_FIELD_DATA, ALL_CLASSES, CLASS_COLORS,
                         SPECTRAL_SIGS, HEAT_PRODUCTION, MATURITY_THRESHOLDS,
                         GONDWANA_STRATIGRAPHY, PURULIA_DATA)
from utils import (save_json, save_figure, generate_synthetic_stack,
                   PETREL_STYLE, styled_colorbar)

RANDOM_STATE = 42


# ─────────────────────────────────────────────────────────────────────────────
# INDUSTRY RISK MATRIX (scores 1–5; based on field observations)
# Convention: 1 = very low risk, 5 = very high risk
# Green=1–2, Yellow=3, Red=4–5
# ─────────────────────────────────────────────────────────────────────────────
RISK_DATA = {
    "Prospect":    ["Barakar_CBM_North",  "Barakar_CBM_South",
                    "Raniganj_Shallowest","Panchet_SS_Trap",
                    "Basement_HydroFrac"],
    "Reservoir\nQuality":  [2, 2, 3, 2, 4],   # low number = low risk = good reservoir
    "Source\nRock":        [1, 1, 3, 4, 5],
    "Seal\nIntegrity":     [2, 3, 2, 3, 4],
    "Trap\nGeometry":      [3, 2, 3, 2, 1],
    "Timing\n(Critical M.)": [2, 2, 3, 3, 4],
    "Overall\nRisk":       [2, 2, 3, 3, 4],
}
# Note: Basement_HydroFrac scores high risk — speculative, no source nearby


# ─────────────────────────────────────────────────────────────────────────────
def petroleum_systems_events_chart(out_plots):
    """
    Magoon & Dow (1994) style petroleum systems events chart.
    Time axis: 300 Ma → present (left=old, right=young).
    Y-axis: petroleum system elements.
    Bar thickness encodes confidence level.
    Maturity window annotated with Ro% threshold.
    """
    elements = [
        # (label, t_start, t_end, color, style, confidence)
        ("CGC Basement\n(heat source, trap template)",  500, 300, "#C9A84C", "solid",   "confirmed"),
        ("Talchir Fm.\n(basal glacial seal)",           290, 280, "#4A90D9", "solid",   "confirmed"),
        ("Barakar Fm.\n★ Source + Reservoir",           280, 260, "#1C2833", "solid",   "confirmed"),
        ("Barren Measures\n(regional shale seal)",      260, 250, "#7F8C8D", "solid",   "confirmed"),
        ("Raniganj Fm.\n(secondary reservoir)",         250, 240, "#5D4E75", "solid",   "confirmed"),
        ("Panchet Fm.\n(cap rock / local seal)",        240, 220, "#FAD7A0", "solid",   "confirmed"),
        ("Overburden",                                  220,   0, "#3a3a3a", "solid",   "confirmed"),
        ("Trap Formation\n(basement fault reactivation)",290, 150, "#C0392B", "solid",   "confirmed"),
        ("Gas Generation\n(Ro>0.7%, Barakar coals)",   180,  10, "#00c851", "solid",   "confirmed"),
        ("Primary Migration",                           160,  10, "#27AE60", "dashed",  "inferred"),
        ("Accumulation / Entrapment",                   120,  10, "#2980B9", "solid",   "confirmed"),
        ("Lamproite Intrusion\n(maturity spike)",       100,  80, "#8E44AD", "solid",   "confirmed"),
        ("Preservation",                                 80,   0, "#4da6ff", "solid",   "inferred"),
    ]
    t_max = 300
    n_el  = len(elements)
    confidence_alpha = {"confirmed": 0.90, "inferred": 0.55, "speculative": 0.30}

    fig = plt.figure(figsize=(20, 11))
    fig.patch.set_facecolor(PETREL_STYLE["bg_dark"])
    gs = GridSpec(1, 1, left=0.21, right=0.97, top=0.90, bottom=0.12)
    ax = fig.add_subplot(gs[0])
    ax.set_facecolor(PETREL_STYLE["bg_panel"])
    for spine in ax.spines.values():
        spine.set_edgecolor(PETREL_STYLE["grid_color"])

    ax.set_xlim(t_max, 0)      # old → young (left → right)
    ax.set_ylim(-0.5, n_el - 0.5)
    ax.set_xlabel("Geological Time (Ma before present)",
                   color=PETREL_STYLE["text_white"], fontsize=11)
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f"{int(x)}"))
    ax.tick_params(colors=PETREL_STYLE["text_white"], labelsize=9)
    ax.set_yticks(range(n_el))
    ax.set_yticklabels([e[0] for e in elements],
                        color=PETREL_STYLE["text_white"], fontsize=9)
    ax.grid(axis="x", color=PETREL_STYLE["grid_color"],
             linewidth=0.6, linestyle=":", alpha=0.7)
    ax.invert_yaxis()

    # Era / period shading
    for (t0, t1, label, era_col) in [
        (300, 252, "Permian",   "#1a1a2e"),
        (252, 201, "Triassic",  "#16213e"),
        (201,  66, "Jurassic+", "#0f3460"),
        (66,    0, "Cenozoic",  "#533483"),
    ]:
        if t0 > t_max: t0 = t_max
        ax.axvspan(t0, t1, facecolor=era_col, alpha=0.3, zorder=0)
        ax.text((t0 + min(t1, t_max)) / 2, -0.45, label,
                 ha="center", va="center", fontsize=8,
                 color=PETREL_STYLE["text_subtle"], style="italic")

    # Draw bars
    bar_h = 0.65
    for ri, (label, t_start, t_end, color, style, conf) in enumerate(elements):
        t_s = min(t_start, t_max)
        t_e = max(t_end, 0)
        width = t_s - t_e
        if width <= 0: continue
        alpha = confidence_alpha[conf]
        ls = "-" if style == "solid" else "--"
        rect = patches.FancyBboxPatch(
            (t_e, ri - bar_h/2), width, bar_h,
            boxstyle="round,pad=0.5",
            facecolor=color, edgecolor="white",
            linewidth=0.9, alpha=alpha, linestyle=ls
        )
        ax.add_patch(rect)
        if width > 15:
            ax.text(t_e + width/2, ri,
                     f"{conf[0].upper()}" if conf != "confirmed" else "",
                     ha="center", va="center", fontsize=7,
                     color="white", alpha=0.7, fontweight="bold")

    # Formation age boundaries (vertical lines)
    for age, label in [
        (290,"Talchir"),(280,"Barakar"),(260,"Barren M."),(250,"Raniganj"),
        (240,"Panchet"), (220,"Supr.Panch."),(190,"Post-Gond."),
    ]:
        if age <= t_max:
            ax.axvline(age, color=PETREL_STYLE["grid_color"],
                        linewidth=0.9, linestyle=":", alpha=0.8)
            ax.text(age, n_el - 0.2, label, ha="center", va="bottom",
                     fontsize=7, color=PETREL_STYLE["text_subtle"], rotation=45)

    # Critical moment arrow
    ax.axvline(50, color=PETREL_STYLE["accent_red"], linewidth=2.0,
                linestyle="--", label="Critical moment (~50 Ma)")
    ax.text(50, -0.45, "Critical\nMoment\n~50 Ma",
             ha="center", va="center", fontsize=8,
             color=PETREL_STYLE["accent_red"], fontweight="bold")

    # Maturity Ro annotation box
    ax.annotate(
        f"Barakar Ro ≈ {MATURITY_THRESHOLDS['estimated_barakar_ro']} %\n"
        f"Dry gas / CBM window  ✓\n"
        f"(threshold: Ro > {MATURITY_THRESHOLDS['wet_gas']} %)",
        xy=(100, 8), xytext=(200, 10.5),
        color=PETREL_STYLE["accent_green"], fontsize=9, fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=PETREL_STYLE["accent_green"], lw=1.5),
        bbox=dict(boxstyle="round,pad=0.5", facecolor=PETREL_STYLE["bg_dark"],
                   edgecolor=PETREL_STYLE["accent_green"], alpha=0.92)
    )

    # Legend
    from matplotlib.lines import Line2D
    legend_items = [
        patches.Patch(facecolor="#444", edgecolor="white",
                       label="Confirmed (solid bar)"),
        patches.Patch(facecolor="#444", edgecolor="white",
                       linestyle="--", label="Inferred (dashed bar)"),
        Line2D([0],[0], color=PETREL_STYLE["accent_red"],
               linewidth=2, linestyle="--", label="Critical moment"),
    ]
    ax.legend(handles=legend_items, loc="upper right", fontsize=8.5,
               facecolor=PETREL_STYLE["bg_panel"],
               labelcolor=PETREL_STYLE["text_white"], framealpha=0.85)

    fig.suptitle(
        "Petroleum Systems Events Chart — Raniganj Gondwana Basin\n"
        "Magoon & Dow (1994) Convention  |  IIT Kharagpur Field Campaigns 2024",
        color=PETREL_STYLE["accent_gold"], fontsize=13, fontweight="bold", y=0.97)

    save_figure(fig, os.path.join(out_plots, "petroleum_systems_chart.png"), dpi=230)


# ─────────────────────────────────────────────────────────────────────────────
def basin_cross_section(out_plots):
    """
    NNW→SSE schematic cross-section: CGC basement → Gondwana basin surface.
    Styled after Petrel depth-domain section.
    """
    fig, ax = plt.subplots(figsize=(20, 9))
    fig.patch.set_facecolor(PETREL_STYLE["bg_dark"])
    ax.set_facecolor(PETREL_STYLE["bg_panel"])
    for spine in ax.spines.values():
        spine.set_edgecolor(PETREL_STYLE["grid_color"])
    ax.set_xlim(0, 20)
    ax.set_ylim(-7.5, 0.5)
    ax.set_xlabel("Distance NNW → SSE  (schematic km)",
                   color=PETREL_STYLE["text_white"], fontsize=11)
    ax.set_ylabel("Depth (km, schematic)",
                   color=PETREL_STYLE["text_white"], fontsize=11)
    ax.tick_params(colors=PETREL_STYLE["text_white"], labelsize=9)
    ax.grid(axis="y", color=PETREL_STYLE["grid_color"],
             linewidth=0.5, linestyle="--", alpha=0.5)
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda y, _: f"{y:.1f}"))

    # Layers (top, bot_left, bot_right, color, hatch, label)
    layers = [
        (0.0,   0.0,  -0.3,  -0.3,  PETREL_STYLE["accent_blue"],  "",    "Alluvium / Recent cover"),
        (-0.3,  -0.3, -0.9,  -0.7,  "#E59866",                    "",    "Suprapanchet"),
        (-0.9,  -0.7, -1.6,  -1.4,  "#FAD7A0",                    "---", "Panchet (cap rock)"),
        (-1.6,  -1.4, -2.3,  -2.1,  "#5D4E75",                    "XXX", "Raniganj (coal + SS)"),
        (-2.3,  -2.1, -2.9,  -2.7,  "#7F8C8D",                    "///", "Barren Measures (regional seal)"),
        (-2.9,  -2.7, -4.0,  -3.8,  "#1C2833",                    "XXX", "★ Barakar (CBM source + reservoir)"),
        (-4.0,  -3.8, -4.6,  -4.4,  "#4A90D9",                    "...", "Talchir (glacial basal seal)"),
        (-4.6,  -4.4, -7.5,  -7.5,  "#C9A84C",                    "///", "CGC Basement (Gneiss / Charnockite)"),
    ]
    for (top_l, top_r, bot_l, bot_r, color, hatch, label) in layers:
        xs = [0, 20, 20,  0,  0]
        ys = [top_l, top_r, bot_r, bot_l, top_l]
        ax.fill(xs, ys, facecolor=color, hatch=hatch,
                edgecolor="#444", linewidth=0.6, alpha=0.90)
        mid_y = (top_l + top_r + bot_l + bot_r) / 4
        thick_m = abs(bot_l - top_l + bot_r - top_r) / 2 * 1000
        ax.text(10, mid_y, f"{label}  ({thick_m:.0f} m)",
                 ha="center", va="center", fontsize=9.5,
                 fontweight="bold",
                 color="white" if color in ["#1C2833","#5D4E75","#C9A84C"] else "#111",
                 path_effects=[pe.withStroke(linewidth=2.2, foreground="#111")])

    # Nonconformity bold line
    ax.plot([0, 20], [-4.6, -4.4], color=PETREL_STYLE["accent_red"],
             linewidth=3.0, zorder=10, label="Nonconformity")
    ax.text(1.0, -4.5, "NONCONFORMITY", color=PETREL_STYLE["accent_red"],
             fontsize=9.5, fontweight="bold", va="bottom",
             path_effects=[pe.withStroke(linewidth=2, foreground="black")])

    # Coal seam markers
    barakar_top = -2.9
    for i, (frac, label) in enumerate([(0.25,"Barakar coal seam 1"),
                                         (0.55,"Barakar coal seam 2"),
                                         (0.80,"Barakar coal seam 3")]):
        y_coal = barakar_top - frac * 1.1
        ax.plot([0.3, 19.7], [y_coal, y_coal],
                 color="black", linewidth=3.5, alpha=0.95, zorder=8)
        ax.plot([0.3, 19.7], [y_coal, y_coal],
                 color=PETREL_STYLE["accent_gold"],
                 linewidth=1.2, linestyle="--", zorder=9, alpha=0.7)
        ax.text(20.2, y_coal, label, va="center", fontsize=8,
                 color=PETREL_STYLE["accent_gold"], fontweight="bold")

    # Basement normal faults (inherited lineaments)
    fault_positions = [3.5, 8.0, 13.5, 17.5]
    for fx in fault_positions:
        heave = 0.2
        ax.plot([fx, fx + heave], [-4.6, -7.5], color=PETREL_STYLE["accent_red"],
                 linewidth=2.2, zorder=7, label="Basement fault" if fx == 3.5 else "")
        ax.plot([fx - heave, fx], [-4.4, -2.5], color=PETREL_STYLE["accent_red"],
                 linewidth=2.2, zorder=7, linestyle="--", alpha=0.7)
        ax.text(fx + 0.1, -6.0, "F", color=PETREL_STYLE["accent_red"],
                 fontsize=9.5, fontweight="bold", ha="left")

    # Lamproite dyke
    ax.add_patch(patches.FancyArrow(
        9.5, -7.3, 0, 7.5, width=0.22,
        head_width=0.0, head_length=0.0,
        facecolor="#8E44AD", edgecolor="#C39BD3",
        linewidth=1.2, alpha=0.88, zorder=8
    ))
    ax.text(9.75, -3.8, "Lamproite\ndyke",
             color="#C39BD3", fontsize=8.5, fontweight="bold", va="center")

    # Shear zone in basement
    ax.fill_between([1.5, 4.5], [-5.0, -5.5], [-5.3, -5.9],
                     color=PETREL_STYLE["accent_red"], alpha=0.35,
                     label="Hasdima shear zone")
    ax.text(3.0, -5.2, "Hasdima\nShear Zone",
             ha="center", va="center", fontsize=8,
             color=PETREL_STYLE["accent_red"], fontweight="bold")

    # Gas migration arrows
    for gx in [4.5, 9.5, 14.5]:
        ax.annotate("", xy=(gx, -2.4), xytext=(gx, -3.5),
                     arrowprops=dict(arrowstyle="-|>",
                                     color=PETREL_STYLE["accent_green"],
                                     lw=1.8, mutation_scale=12))
    ax.text(18.5, -3.0, "↑ Gas\nmigration",
             color=PETREL_STYLE["accent_green"], fontsize=8.5,
             fontweight="bold", ha="right")

    # NNW / SSE labels
    ax.text(0.2, 0.3, "NNW\n(Basement)", ha="left", va="top", fontsize=9,
             color=PETREL_STYLE["text_subtle"], style="italic")
    ax.text(19.8, 0.3, "SSE\n(Basin centre)", ha="right", va="top", fontsize=9,
             color=PETREL_STYLE["text_subtle"], style="italic")

    ax.legend(loc="lower left", fontsize=8.5,
               facecolor=PETREL_STYLE["bg_panel"],
               labelcolor=PETREL_STYLE["text_white"], framealpha=0.85)
    fig.suptitle(
        "Schematic Basin Cross-Section — CGC Basement → Raniganj Basin Surface\n"
        "NNW–SSE Transect | Depth Domain | IIT Kharagpur Field Campaigns 2024",
        color=PETREL_STYLE["accent_gold"], fontsize=13, fontweight="bold", y=0.99)
    save_figure(fig, os.path.join(out_plots, "basin_cross_section.png"), dpi=230)


# ─────────────────────────────────────────────────────────────────────────────
def heat_production_map(out_plots, pred_map, bbox):
    """
    Basement radiogenic heat production proxy map.
    Highlights whether Barakar source breached activation energy (Ro > 1.3%).
    Includes maturity assessment annotation.
    """
    n_rows, n_cols = pred_map.shape
    lat_min, lat_max, lon_min, lon_max = bbox

    heat_map = np.zeros((n_rows, n_cols), dtype=np.float32)
    for ci, rock in enumerate(ALL_CLASSES):
        hp = HEAT_PRODUCTION.get(rock, 1.0)
        mask = (pred_map == ci)
        heat_map[mask] = hp

    fig, axes = plt.subplots(1, 2, figsize=(18, 8),
                              gridspec_kw={"width_ratios":[3, 1]})
    fig.patch.set_facecolor(PETREL_STYLE["bg_dark"])

    ax_map, ax_ann = axes
    ax_map.set_facecolor(PETREL_STYLE["bg_panel"])
    for spine in ax_map.spines.values():
        spine.set_edgecolor(PETREL_STYLE["grid_color"])

    # Focus on basement area
    bsm_row = int(n_rows * (lat_max - 23.65) / (lat_max - lat_min))
    heat_bsm = heat_map[:bsm_row]
    extent   = [lon_min, lon_max, 23.65, lat_max]

    im = ax_map.imshow(heat_bsm, cmap="hot_r", origin="upper",
                        extent=extent, vmin=0.5, vmax=4.0, aspect="auto")
    cbar = styled_colorbar(im, ax_map, "Radiogenic Heat Production (μW/m³)", fig)

    # GPS overlay
    for loc_id, d in PURULIA_DATA.items():
        if 23.65 < d["lat"] < lat_max and lon_min < d["lon"] < lon_max:
            hp = HEAT_PRODUCTION.get(d["rock"], 1.0)
            c  = plt.cm.hot_r((hp - 0.5) / 3.5)
            ax_map.scatter(d["lon"], d["lat"], s=70, c=[c],
                            edgecolors="white", linewidths=0.8, zorder=8)

    # Maturity zones overlay
    # High-heat (>2.5 μW/m³) → elevated Ro; annotate
    high_heat_contour = heat_bsm.copy()
    high_heat_contour[heat_bsm < 2.5] = np.nan
    from matplotlib.colors import LinearSegmentedColormap as LSC
    cmap_h = LSC.from_list("hl", ["#00000000","#00ff0055"])
    ax_map.imshow(high_heat_contour, cmap=cmap_h, origin="upper",
                   extent=extent, aspect="auto",
                   vmin=2.5, vmax=4.0, alpha=0.4)
    ax_map.text(lon_min + 0.02, 23.68,
                "Green outline = High HFU zone\n"
                "(HP > 2.5 μW/m³ → elevated Ro\n"
                "→ Barakar in gas/CBM window)",
                color=PETREL_STYLE["accent_green"],
                fontsize=8.5, fontweight="bold",
                bbox=dict(boxstyle="round", facecolor=PETREL_STYLE["bg_dark"],
                           edgecolor=PETREL_STYLE["accent_green"], alpha=0.9))

    ax_map.set_xlabel("Longitude (°E)", color=PETREL_STYLE["text_white"], fontsize=10)
    ax_map.set_ylabel("Latitude (°N)", color=PETREL_STYLE["text_white"], fontsize=10)
    ax_map.tick_params(colors=PETREL_STYLE["text_white"], labelsize=8.5)
    ax_map.grid(True, color=PETREL_STYLE["grid_color"],
                 linewidth=0.4, linestyle="--", alpha=0.5)
    ax_map.set_title("Basement Radiogenic Heat Production Proxy\n"
                      "CGC Basement — Purulia Block E + Maithon",
                      color=PETREL_STYLE["accent_gold"], fontsize=11, fontweight="bold")

    # ── Maturity Assessment panel ─────────────────────────────────────────
    ax_ann.set_facecolor(PETREL_STYLE["bg_panel"])
    for spine in ax_ann.spines.values():
        spine.set_edgecolor(PETREL_STYLE["grid_color"])
    ax_ann.axis("off")

    mt = MATURITY_THRESHOLDS
    # Ro gradient bar
    ro_values = np.linspace(0.3, 2.5, 300).reshape(-1, 1)
    cmap_ro = LinearSegmentedColormap.from_list(
        "ro", ["#4da6ff","#00c851","#f0a500","#ff4444","#8E44AD"])
    ax_ro = ax_ann.inset_axes([0.1, 0.08, 0.35, 0.82])
    ax_ro.imshow(ro_values[::-1], cmap=cmap_ro, aspect="auto",
                  vmin=0.3, vmax=2.5)
    ax_ro.set_xticks([])
    ax_ro.yaxis.tick_right()
    ax_ro.set_yticks(np.linspace(0, 299, 10))
    ax_ro.set_yticklabels([f"{v:.1f}%" for v in np.linspace(2.5, 0.3, 10)],
                           fontsize=7.5, color=PETREL_STYLE["text_white"])
    ax_ro.set_ylabel("Ro (%)", color=PETREL_STYLE["text_white"], fontsize=9)
    ax_ro.yaxis.set_label_position("right")
    ax_ro.tick_params(colors=PETREL_STYLE["text_white"])

    # Threshold markers on bar
    for ro_thresh, label, col in [
        (mt["immature"],   "Immature",    "#4da6ff"),
        (mt["early_oil"],  "Early oil",   "#00c851"),
        (mt["main_oil"],   "Main oil",    "#f0a500"),
        (mt["wet_gas"],    "Wet gas ✓",   "#ff4444"),
        (mt["dry_gas"],    "Dry gas / CBM","#8E44AD"),
    ]:
        frac = (2.5 - ro_thresh) / (2.5 - 0.3)
        idx  = int(frac * 299)
        ax_ro.axhline(idx, color=col, linewidth=1.4, linestyle="--")
        ax_ann.text(0.52, 0.08 + frac*0.82,
                     f"← {ro_thresh}%  {label}",
                     transform=ax_ann.transAxes,
                     va="center", ha="left", fontsize=7.5,
                     color=col, fontweight="bold")

    # Estimated Barakar position
    ro_est  = mt["estimated_barakar_ro"]
    frac_est= (2.5 - ro_est) / (2.5 - 0.3)
    idx_est = int(frac_est * 299)
    ax_ro.axhline(idx_est, color=PETREL_STYLE["accent_gold"],
                   linewidth=2.5, linestyle="-")
    ax_ann.text(0.52, 0.08 + frac_est*0.82 - 0.04,
                 f"★ Barakar\n  Ro≈{ro_est}%\n  CBM ACTIVE",
                 transform=ax_ann.transAxes, va="center", ha="left",
                 fontsize=8, color=PETREL_STYLE["accent_gold"], fontweight="bold",
                 bbox=dict(boxstyle="round", facecolor=PETREL_STYLE["bg_dark"],
                            edgecolor=PETREL_STYLE["accent_gold"], alpha=0.9))

    ax_ann.set_title("Source Rock\nMaturity Assessment",
                      color=PETREL_STYLE["accent_gold"],
                      fontsize=10, fontweight="bold", pad=10)

    fig.suptitle(
        "Module 5 — Basement Heat Production Map & Source Rock Maturity\n"
        "Barakar coals in Dry Gas / CBM window (Ro ≈ 1.8%) — Activation energy BREACHED",
        color=PETREL_STYLE["accent_gold"], fontsize=12, fontweight="bold", y=1.01)
    save_figure(fig, os.path.join(out_plots, "heat_production_map.png"), dpi=230)


# ─────────────────────────────────────────────────────────────────────────────
def risk_matrix(out_plots):
    """
    Industry-standard petroleum systems risk matrix.
    Green=low risk (1-2), Yellow=moderate (3), Red=high (4-5).
    Score annotation with field evidence references.
    """
    df = pd.DataFrame(RISK_DATA)
    prospects = df["Prospect"].tolist()
    categories = [c for c in df.columns if c != "Prospect"]
    scores = df[categories].values   # shape (n_prospects, n_categories)

    # Industry colour convention:
    # 1=dark green, 2=green, 3=yellow, 4=orange, 5=red
    # Build custom cmap: Green→Yellow→Red (inverted from typical heatmap)
    cmap_risk = LinearSegmentedColormap.from_list(
        "risk", ["#00703c","#39b54a","#ffc200","#ff6600","#cc0000"]
    )

    fig, (ax_risk, ax_ev) = plt.subplots(
        1, 2, figsize=(18, 8),
        gridspec_kw={"width_ratios":[1.8, 1]}
    )
    fig.patch.set_facecolor(PETREL_STYLE["bg_dark"])

    for ax in (ax_risk, ax_ev):
        ax.set_facecolor(PETREL_STYLE["bg_panel"])
        for spine in ax.spines.values():
            spine.set_edgecolor(PETREL_STYLE["grid_color"])

    # ── Risk heatmap ──────────────────────────────────────────────────────
    im = ax_risk.imshow(scores, cmap=cmap_risk, vmin=1, vmax=5,
                         aspect="auto", alpha=0.92)
    cbar = fig.colorbar(im, ax=ax_risk, fraction=0.04, pad=0.02)
    cbar.set_label("Risk Score  (1=Low, 5=High)",
                    color=PETREL_STYLE["text_white"], fontsize=10)
    cbar.set_ticks([1, 2, 3, 4, 5])
    cbar.set_ticklabels(["1 Low","2 Low","3 Moderate","4 High","5 V.High"],
                         color=PETREL_STYLE["text_white"])
    cbar.ax.tick_params(labelsize=9)

    ax_risk.set_xticks(range(len(categories)))
    ax_risk.set_xticklabels(categories, color=PETREL_STYLE["text_white"],
                              fontsize=10, rotation=0, ha="center")
    ax_risk.set_yticks(range(len(prospects)))
    ax_risk.set_yticklabels(prospects, color=PETREL_STYLE["text_white"], fontsize=9.5)
    ax_risk.tick_params(top=True, labeltop=True, bottom=False, labelbottom=False,
                         colors=PETREL_STYLE["text_white"])

    # Score annotations with traffic-light text
    for ri in range(len(prospects)):
        for ci, cat in enumerate(categories):
            s = scores[ri, ci]
            tc = "#003300" if s <= 2 else ("#5c4400" if s == 3 else "#330000")
            ax_risk.text(ci, ri, str(s), ha="center", va="center",
                          fontsize=16, fontweight="bold", color=tc)

    ax_risk.set_title("Petroleum Systems Risk Matrix\n"
                       "Score 1–5 based on field evidence (IIT Kharagpur 2024)",
                       color=PETREL_STYLE["accent_gold"], fontsize=11, fontweight="bold")

    # ── Evidence panel ────────────────────────────────────────────────────
    ax_ev.axis("off")
    evidence = [
        ("Risk Parameter",         "Field Evidence Basis"),
        ("Reservoir Quality (2)",  "Barakar SS: medium-coarse grained, channel\n"
                                    "facies, NTG 0.44 — GOOD permeability expected"),
        ("Source Rock (1)",        "Barakar coals: thick seams, Ro≈1.8%\n"
                                    "→ Dry gas window — EXCELLENT source"),
        ("Seal Integrity (2)",     "Barren Measures 35m shale — regional seal\n"
                                    "confirmed; no fault breach observed"),
        ("Trap Geometry (2–3)",    "N20°E basement faults observed at Maithon;\n"
                                    "rollover anticlines speculative — moderate"),
        ("Timing (2)",             "Critical moment ~50 Ma; gas generation\n"
                                    "active before trap formation — FAVOURABLE"),
        ("Overall Barakar CBM",    "LOW risk — all elements present & confirmed\n"
                                    "→ RECOMMENDED FOR FURTHER APPRAISAL"),
    ]
    row_h = 1.0 / (len(evidence) + 0.5)
    for ri, (a, b) in enumerate(evidence):
        bg = PETREL_STYLE["accent_gold"] if ri == 0 else (
             PETREL_STYLE["bg_dark"] if ri % 2 else PETREL_STYLE["bg_panel"])
        fc = PETREL_STYLE["bg_dark"] if ri == 0 else PETREL_STYLE["text_white"]
        fw = "bold" if ri == 0 or ri == len(evidence)-1 else "normal"
        col_b = (PETREL_STYLE["accent_green"] if ri == len(evidence)-1
                  else PETREL_STYLE["text_subtle"] if ri > 0
                  else PETREL_STYLE["bg_dark"])
        ax_ev.text(0.02, 1 - (ri+0.4)*row_h, a,
                    transform=ax_ev.transAxes, va="center",
                    fontsize=8.5, color=fc, fontweight=fw,
                    bbox=dict(boxstyle="round,pad=0.25", facecolor=bg,
                               edgecolor=PETREL_STYLE["grid_color"], alpha=0.95))
        ax_ev.text(0.35, 1 - (ri+0.4)*row_h, b,
                    transform=ax_ev.transAxes, va="center",
                    fontsize=7.8, color=col_b, fontweight=fw)
    ax_ev.set_title("Risk Score Evidence\n(from IIT Kharagpur field observations)",
                     color=PETREL_STYLE["accent_gold"], fontsize=10, fontweight="bold")

    fig.suptitle(
        "Petroleum Systems Risk Matrix — Raniganj Basin Prospects\n"
        "Green=Low Risk | Yellow=Moderate | Red=High Risk  (Industry Convention)",
        color=PETREL_STYLE["accent_gold"], fontsize=13, fontweight="bold", y=1.01)
    save_figure(fig, os.path.join(out_plots, "petroleum_systems_risk_matrix.png"), dpi=230)


# ─────────────────────────────────────────────────────────────────────────────
def run(out_dir="outputs/", pred_map=None, bbox=None):
    out_plots  = os.path.join(out_dir, "plots")
    out_metrics= os.path.join(out_dir, "metrics")
    for d in [out_plots, out_metrics]:
        os.makedirs(d, exist_ok=True)

    print("\n" + "═"*60)
    print("  MODULE 5 — Petroleum Systems Analysis")
    print("═"*60)

    petroleum_systems_events_chart(out_plots)
    basin_cross_section(out_plots)

    # Generate prediction map if not supplied
    if pred_map is None or bbox is None:
        print("  Generating synthetic raster for heat map …")
        bbox = (23.46, 23.98, 86.60, 86.95)
        stack, _, _, band_names, pred_map = generate_synthetic_stack(
            bbox, ALL_CLASSES, SPECTRAL_SIGS, ALL_FIELD_DATA,
            pixel_size=0.0006, seed=RANDOM_STATE
        )

    heat_production_map(out_plots, pred_map, bbox)
    risk_matrix(out_plots)

    # Metrics
    from field_data import MATURITY_THRESHOLDS as MT
    save_json({
        "risk_matrix": RISK_DATA,
        "maturity_assessment": {
            "estimated_barakar_Ro_percent": MT["estimated_barakar_ro"],
            "gas_generation_threshold_Ro": MT["wet_gas"],
            "status": "Barakar coals in dry gas / CBM window — activation energy BREACHED",
            "implications": (
                "Ro ≈ 1.8% confirms late gas-stage maturity. "
                "CBM play active. Tight gas in Barakar sandstone probable. "
                "Lamproite dykes (~80-100 Ma) provided local maturity spikes. "
                "High-HFU basement rocks (Neph. Syenite 3.8, Charnockite 3.0 μW/m³) "
                "elevate geothermal gradient by ~10-15% above regional average."
            ),
        },
        "recommended_prospect": "Barakar_CBM_North (Overall Risk = 2 — LOW)",
    }, os.path.join(out_metrics, "petroleum_systems.json"))

    print("  ✓  Module 5 complete\n")


# Need for LinearSegmentedColormap used inline
from matplotlib.colors import LinearSegmentedColormap

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="outputs/")
    args = p.parse_args()
    run(args.out)
