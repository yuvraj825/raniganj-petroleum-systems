"""
01_structural_analysis.py
Module 1 — Basement Structural Analysis

RESERVOIR ENGINEERING RELEVANCE:
  Basement shear zones and fault architectures define the boundary conditions for:
  (1) Heat flow → controls thermal maturity of Barakar coals (gas vs. oil window)
  (2) Fault-seal integrity → leaking faults can destroy hydrocarbon accumulations
  (3) Basement lineaments → inherited by Gondwana cover as normal faults that
      create trapping geometries for CBM and sandstone reservoirs

Run standalone:
  python src/01_structural_analysis.py
"""

import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import json, warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.patheffects as pe
import matplotlib.gridspec as gridspec
from scipy.stats import circmean
import mplstereonet

from field_data import PURULIA_DATA, MAITHON_DATA, HEAT_PRODUCTION, MATURITY_THRESHOLDS
from utils import (parse_dip_dir, save_json, save_figure,
                   petrel_figure, PETREL_STYLE)

RANDOM_STATE = 42


# ─────────────────────────────────────────────────────────────────────────────
def build_structural_df():
    """Combine all Purulia + relevant Maithon basement structural data."""
    rows = []
    for loc_id, d in PURULIA_DATA.items():
        dd = parse_dip_dir(d.get("dip_dir","N"), d.get("strike",90))
        rows.append({
            "loc_id": loc_id, "rock": d["rock"],
            "lat": d["lat"], "lon": d["lon"],
            "strike": float(d.get("strike",90)),
            "dip":    float(d.get("dip",0)),
            "dip_dir_deg": dd,
            "campaign": "Purulia (Block E)",
        })
    basement_maithon = [
        "Maithon_Dam","Tiluri_Hill","Tiluri_Saltora",
        "Saltora_Ano","Saltora_Gran","Loc2_Gabbro",
        "Loc5_GneissGab","Loc6_CoFold",
    ]
    for loc in basement_maithon:
        d = MAITHON_DATA[loc]
        dd = parse_dip_dir(d.get("dip_dir","N"), d.get("strike",90))
        rows.append({
            "loc_id": loc, "rock": d["rock"],
            "lat": d["lat"], "lon": d["lon"],
            "strike": float(d.get("strike",90)),
            "dip":    float(d.get("dip",0)),
            "dip_dir_deg": dd,
            "campaign": "Maithon",
        })
    return pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────────────────────
def plot_stereonet_and_rose(df, out_plots):
    """
    Combined Petrel-style figure:
    Left  — Equal-area stereonet (poles + density + mean foliation plane)
    Right — Strike rose with inherited fault trends annotated
    Bottom — Basement lineament summary table for reservoir engineers
    """
    strikes  = df["strike"].values.astype(float)
    dips     = df["dip"].values.astype(float)
    valid    = dips > 0

    # Rock-type colour map
    rock_types = df["rock"].unique()
    palette = plt.cm.tab10(np.linspace(0, 0.9, len(rock_types)))
    rtc = {rt: palette[i] for i, rt in enumerate(rock_types)}

    # ── Figure layout ────────────────────────────────────────────────────
    fig = plt.figure(figsize=(18, 13))
    fig.patch.set_facecolor(PETREL_STYLE["bg_dark"])
    gs = gridspec.GridSpec(2, 3, figure=fig,
                           height_ratios=[3.5, 1],
                           hspace=0.35, wspace=0.3,
                           left=0.05, right=0.97, top=0.92, bottom=0.06)

    ax_stereo = fig.add_subplot(gs[0, 0], projection="stereonet")
    ax_rose   = fig.add_subplot(gs[0, 1], projection="polar")
    ax_heat   = fig.add_subplot(gs[0, 2])
    ax_table  = fig.add_subplot(gs[1, :])

    # ── STEREONET ────────────────────────────────────────────────────────
    for _, row in df.iterrows():
        if row["dip"] > 0:
            ax_stereo.pole(row["strike"], row["dip"], "o",
                           color=rtc.get(row["rock"], "grey"),
                           markersize=7.5, markeredgecolor="white",
                           markeredgewidth=0.4, alpha=0.88, zorder=5)

    if valid.sum() >= 4:
        try:
            ax_stereo.density_contourf(strikes[valid], dips[valid],
                                       measurement="poles",
                                       cmap="Blues", alpha=0.35, levels=5)
            ax_stereo.density_contour(strikes[valid], dips[valid],
                                      measurement="poles",
                                      colors="#4da6ff", alpha=0.7,
                                      levels=5, linewidths=0.9)
        except Exception: pass

    mean_s = float(np.mean(strikes[valid])) if valid.sum() else 90
    mean_d = float(np.mean(dips[valid]))    if valid.sum() else 45
    try:
        ax_stereo.plane(mean_s, mean_d, color=PETREL_STYLE["accent_gold"],
                        linewidth=2.5, label=f"Mean: {mean_s:.0f}°/{mean_d:.0f}°")
    except Exception: pass

    ax_stereo.grid(True, color="#2a3a4a", linewidth=0.5, alpha=0.7)
    ax_stereo.set_title("Poles to Foliation\n(Lower Hemisphere, Schmidt Net)",
                        color=PETREL_STYLE["accent_gold"], fontsize=10,
                        fontweight="bold", pad=14)

    patches_s = [mpatches.Patch(color=rtc[rt], label=rt.split("/")[0].strip()[:22])
                 for rt in rock_types]
    ax_stereo.legend(handles=patches_s, loc="lower left", fontsize=6.5,
                     framealpha=0.7, facecolor=PETREL_STYLE["bg_panel"],
                     labelcolor=PETREL_STYLE["text_white"],
                     title="Rock Type", title_fontsize=7)

    # ── ROSE DIAGRAM ─────────────────────────────────────────────────────
    ax_rose.set_facecolor(PETREL_STYLE["bg_panel"])
    n_bins = 36
    bins   = np.linspace(0, 2*np.pi, n_bins + 1)
    s_fold = strikes % 180
    s_rad  = np.radians(np.concatenate([s_fold, s_fold + 180]))
    counts, edges = np.histogram(s_rad, bins=bins)
    width = edges[1] - edges[0]
    bar_colors = plt.cm.YlOrRd(counts / (counts.max() + 1e-6))
    ax_rose.bar(edges[:-1], counts, width=width, color=bar_colors,
                edgecolor=PETREL_STYLE["bg_dark"], linewidth=0.3, alpha=0.92)

    mean_sr = circmean(np.radians(strikes), high=np.pi, low=0)
    r_max   = counts.max() * 1.12
    ax_rose.plot([mean_sr, mean_sr + np.pi], [0, r_max],
                 color=PETREL_STYLE["accent_gold"], linewidth=2.5,
                 label=f"Mean {np.degrees(mean_sr):.0f}°")

    # Inherited fault trends from Maithon — annotated for reservoir engineers
    fault_trends = [
        (20,  "#ff4444", "N20°E — Talchir fault\n(potential trap boundary)"),
        (25,  "#4da6ff", "N25°E — Joint set\n(fracture permeability)"),
        (65,  "#00c851", "N65°E — Joint set\n(secondary connectivity)"),
    ]
    for az, col, label in fault_trends:
        ax_rose.plot([np.radians(az), np.radians(az+180)],
                     [0, r_max * 0.85], "--", color=col,
                     linewidth=1.8, alpha=0.8, label=label)

    ax_rose.set_theta_zero_location("N"); ax_rose.set_theta_direction(-1)
    ax_rose.set_xticks(np.radians([0,45,90,135,180,225,270,315]))
    ax_rose.set_xticklabels(["N","NE","E","SE","S","SW","W","NW"],
                             fontsize=9, color=PETREL_STYLE["text_white"])
    ax_rose.set_yticklabels([])
    ax_rose.tick_params(colors=PETREL_STYLE["text_white"])
    ax_rose.legend(loc="upper right", fontsize=6.5, framealpha=0.75,
                   facecolor=PETREL_STYLE["bg_panel"],
                   labelcolor=PETREL_STYLE["text_white"])
    ax_rose.set_title(f"Strike Rose  (n={len(strikes)}, mean={np.degrees(mean_sr):.0f}°)\n"
                      "Dashed = basement lineaments inherited by basin faults",
                      color=PETREL_STYLE["accent_gold"], fontsize=10,
                      fontweight="bold", pad=18)

    # ── HEAT PRODUCTION BAR CHART ─────────────────────────────────────────
    ax_heat.set_facecolor(PETREL_STYLE["bg_panel"])
    rocks_hp = list(HEAT_PRODUCTION.keys())
    hp_vals  = [HEAT_PRODUCTION[r] for r in rocks_hp]
    bar_c = ["#ff4444" if v >= 3.0 else "#f0a500" if v >= 2.0 else "#00c851"
             for v in hp_vals]
    bars = ax_heat.barh(rocks_hp, hp_vals, color=bar_c, edgecolor="white",
                        linewidth=0.5, alpha=0.88, height=0.65)
    ax_heat.axvline(2.5, color=PETREL_STYLE["accent_gold"], linewidth=1.5,
                    linestyle="--", label="High heat threshold (2.5 μW/m³)")
    for bar, val in zip(bars, hp_vals):
        ax_heat.text(val + 0.05, bar.get_y() + bar.get_height()/2,
                     f"{val:.1f}", va="center", ha="left",
                     color=PETREL_STYLE["text_white"], fontsize=9,
                     fontweight="bold")
    ax_heat.set_xlabel("Radiogenic Heat Production (μW/m³)",
                        color=PETREL_STYLE["text_white"], fontsize=9)
    ax_heat.set_title("Basement Heat Production by Rock Type\n"
                      "Red = High HFU → accelerated coal maturation",
                      color=PETREL_STYLE["accent_gold"], fontsize=10,
                      fontweight="bold")
    ax_heat.tick_params(colors=PETREL_STYLE["text_white"], labelsize=7.5)
    ax_heat.xaxis.label.set_color(PETREL_STYLE["text_white"])
    for spine in ax_heat.spines.values():
        spine.set_edgecolor(PETREL_STYLE["grid_color"])
    ax_heat.legend(fontsize=8, facecolor=PETREL_STYLE["bg_panel"],
                   labelcolor=PETREL_STYLE["text_white"], framealpha=0.8)
    ax_heat.grid(axis="x", color=PETREL_STYLE["grid_color"],
                  linewidth=0.5, linestyle="--", alpha=0.6)
    # Vitrinite Ro annotation
    ax_heat.text(0.97, 0.04,
                 f"Estimated Barakar Ro ≈ {MATURITY_THRESHOLDS['estimated_barakar_ro']} %\n"
                 f"(Dry gas / CBM window: Ro > {MATURITY_THRESHOLDS['wet_gas']} %)",
                 transform=ax_heat.transAxes, ha="right", va="bottom",
                 fontsize=8, color=PETREL_STYLE["accent_green"],
                 bbox=dict(boxstyle="round,pad=0.4", facecolor=PETREL_STYLE["bg_dark"],
                           edgecolor=PETREL_STYLE["accent_green"], alpha=0.9))

    # ── SUMMARY TABLE ─────────────────────────────────────────────────────
    ax_table.set_facecolor(PETREL_STYLE["bg_panel"])
    ax_table.axis("off")
    fold_axis_trend  = (np.degrees(mean_sr) + 90) % 180
    fold_axis_plunge = max(0, 90 - mean_d)
    table_data = [
        ["Parameter",               "Value",                         "Reservoir Engineering Implication"],
        ["Mean basement strike",    f"{np.degrees(mean_sr):.0f}° (E–W)",
         "Controls basin bounding fault orientation → trap geometry"],
        ["Mean foliation dip",      f"{mean_d:.0f}° N",
         "Dipping basement → asymmetric heat flow → maturity gradient across basin"],
        ["Fold axis trend/plunge",  f"{fold_axis_trend:.0f}° / {fold_axis_plunge:.0f}°",
         "Basement fold axis ≈ basin long axis → elongate structural traps"],
        ["Hasdima shear zone",      "Strike 80°, Dip 65° N",
         "High-strain zone → fault-seal risk; juxtaposition leakage possible"],
        ["Basement fault trends",   "N20°E, N25°E, N65°E",
         "Inherited in Talchir cover as normal faults → bounding traps for CBM"],
        ["Dominant heat producers", "Neph. Syenite 3.8, Charnockite 3.0 μW/m³",
         "Elevated HFU zones → Ro > 1.3% → dry gas / CBM window in Barakar"],
        ["Est. Barakar maturity",  f"Ro ≈ {MATURITY_THRESHOLDS['estimated_barakar_ro']} %",
         "Barakar coals in late gas window → CBM and tight-gas play active"],
    ]
    col_widths = [0.22, 0.22, 0.56]
    row_h = 1.0 / (len(table_data) + 0.5)
    for ri, row in enumerate(table_data):
        x = 0.0
        for ci, (cell, cw) in enumerate(zip(row, col_widths)):
            bg = PETREL_STYLE["accent_gold"] if ri == 0 else (
                 PETREL_STYLE["bg_dark"] if ri % 2 == 0 else PETREL_STYLE["bg_panel"])
            fc = PETREL_STYLE["bg_dark"] if ri == 0 else PETREL_STYLE["text_white"]
            fw = "bold" if ri == 0 or ci == 0 else "normal"
            ax_table.text(x + cw/2, 1 - (ri+0.5)*row_h, cell,
                          ha="center", va="center", fontsize=7.5,
                          color=fc, fontweight=fw,
                          transform=ax_table.transAxes,
                          bbox=dict(boxstyle="round,pad=0.15", facecolor=bg,
                                    edgecolor=PETREL_STYLE["grid_color"],
                                    alpha=0.95))
            x += cw

    # ── Super-title ───────────────────────────────────────────────────────
    fig.suptitle(
        "Module 1 — Basement Structural Analysis | Chotanagpur Gneissic Complex\n"
        "Purulia Block E + Maithon Traverse | IIT Kharagpur Field Campaigns 2024",
        color=PETREL_STYLE["accent_gold"], fontsize=13, fontweight="bold", y=0.97
    )
    path = os.path.join(out_plots, "structural_stereonet.png")
    save_figure(fig, path, dpi=230)

    # ── Separate rose diagram (standalone) ───────────────────────────────
    fig2 = plt.figure(figsize=(9, 9))
    fig2.patch.set_facecolor(PETREL_STYLE["bg_dark"])
    ax2 = fig2.add_subplot(111, projection="polar")
    ax2.set_facecolor(PETREL_STYLE["bg_panel"])
    ax2.bar(edges[:-1], counts, width=width, color=bar_colors,
            edgecolor=PETREL_STYLE["bg_dark"], linewidth=0.3, alpha=0.92)
    ax2.plot([mean_sr, mean_sr+np.pi], [0, r_max],
             color=PETREL_STYLE["accent_gold"], linewidth=2.5,
             label=f"Mean {np.degrees(mean_sr):.0f}°")
    for az, col, label in fault_trends:
        ax2.plot([np.radians(az), np.radians(az+180)],
                 [0, r_max*0.85], "--", color=col, linewidth=1.8, alpha=0.8, label=label)
    ax2.set_theta_zero_location("N"); ax2.set_theta_direction(-1)
    ax2.set_xticks(np.radians([0,45,90,135,180,225,270,315]))
    ax2.set_xticklabels(["N","NE","E","SE","S","SW","W","NW"],
                         fontsize=11, color=PETREL_STYLE["text_white"])
    ax2.set_yticklabels([]); ax2.tick_params(colors=PETREL_STYLE["text_white"])
    ax2.legend(loc="upper right", fontsize=8.5, framealpha=0.8,
               facecolor=PETREL_STYLE["bg_panel"], labelcolor=PETREL_STYLE["text_white"])
    ax2.set_title(f"Strike Rose Diagram — CGC Basement\n"
                  f"n={len(strikes)}, Mean={np.degrees(mean_sr):.0f}°, Dominant E–W trend",
                  color=PETREL_STYLE["accent_gold"], fontsize=11,
                  fontweight="bold", pad=22)
    save_figure(fig2, os.path.join(out_plots, "structural_rose_diagram.png"), dpi=230)


# ─────────────────────────────────────────────────────────────────────────────
def run(out_dir="outputs/"):
    out_plots  = os.path.join(out_dir, "plots")
    out_metrics= os.path.join(out_dir, "metrics")
    out_field  = os.path.join(out_dir, "field_data")
    for d in [out_plots, out_metrics, out_field]:
        os.makedirs(d, exist_ok=True)

    print("\n" + "═"*60)
    print("  MODULE 1 — Basement Structural Analysis")
    print("═"*60)

    df = build_structural_df()
    strikes = df["strike"].values.astype(float)
    dips    = df["dip"].values.astype(float)
    valid   = dips > 0

    mean_s_rad      = circmean(np.radians(strikes), high=np.pi, low=0)
    mean_s_deg      = float(np.degrees(mean_s_rad))
    mean_d          = float(np.mean(dips[valid])) if valid.sum() else 45.0
    fold_ax_trend   = (mean_s_deg + 90) % 180
    fold_ax_plunge  = max(0.0, 90 - mean_d)

    print(f"  n={len(df)}  mean strike={mean_s_deg:.1f}°  "
          f"mean dip={mean_d:.1f}°  fold axis {fold_ax_trend:.1f}°/{fold_ax_plunge:.1f}°")

    plot_stereonet_and_rose(df, out_plots)

    # Save CSV
    df.to_csv(os.path.join(out_field, "basement_structural_data.csv"), index=False)

    # Metrics JSON
    stats = {
        "n_measurements": int(len(df)),
        "mean_strike_deg": round(mean_s_deg, 1),
        "mean_dip_deg":    round(mean_d, 1),
        "fold_axis_trend_deg":  round(fold_ax_trend, 1),
        "fold_axis_plunge_deg": round(fold_ax_plunge, 1),
        "dominant_structural_trend": "E-W to WNW-ESE (~280°)",
        "basement_lineaments":  ["E-W 280°", "NW-SE 315°", "NNE 020°"],
        "basin_fault_trends":   ["N20°E (Talchir fault)", "N25°E joint", "N65°E joint"],
        "estimated_Ro_percent": MATURITY_THRESHOLDS["estimated_barakar_ro"],
        "maturity_window":      "Dry gas / CBM (Ro > 1.3%)",
        "reservoir_engineering_note": (
            "E-W basement fabric controls Gondwana basin bounding faults. "
            "Hasdima shear zone (80°/65°N) poses fault-seal risk for structural traps. "
            "High-HFU basement rocks (Neph. Syenite 3.8, Charnockite 3.0 μW/m³) "
            "drive Barakar coal into dry gas/CBM window (Ro≈1.8%). "
            "Basement-inherited N20°E and N65°E fractures provide secondary permeability."
        ),
    }
    save_json(stats, os.path.join(out_metrics, "structural_analysis.json"))
    print("  ✓  Module 1 complete\n")
    return df, mean_s_deg, mean_d


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="outputs/")
    args = p.parse_args()
    run(args.out)
