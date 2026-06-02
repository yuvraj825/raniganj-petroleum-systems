"""
04_stratigraphic_logs.py
Module 4 — Stratigraphic Correlation & Pseudo-Well Log Generation

RESERVOIR ENGINEERING RELEVANCE:
  Net-to-gross (NTG) is the golden metric:
    OGIP  = A × h × φ × NTG × Sg / Bg
    STOIIP = A × h × φ × NTG × (1-Sw) / Bo
  NTG feeds directly into volumetric equations.
  The GR proxy track is calibrated to discriminate reservoir (sand) from
  non-reservoir (shale/coal/silt) using the same cut-offs used in Petrel.
  Coal seams are highlighted as CBM pay intervals with thickness annotation.

Run standalone:
  python src/04_stratigraphic_logs.py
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

from field_data import (LITHOLOG_RAMNAGAR, LITHOLOG_SHUNURI,
                        LITHOLOG_DUBURDI, GONDWANA_STRATIGRAPHY, GR_PROXY)
from utils import (save_json, save_figure, compute_ntg,
                   PETREL_STYLE, LITHOLOGY_COLORS, LITHOLOGY_HATCHES)

# ── GR cut-off for sand/shale discrimination (Vshale = 0.5 line) ────────────
GR_CLEAN_SAND   = 30    # API  — 100% clean sand
GR_SHALE_POINT  = 120   # API  — 100% shale
GR_NTG_CUTOFF   = 75    # API  — above = non-reservoir


def _gr_interp(lith: str) -> float:
    """Return GR proxy value for a lithology string."""
    for key, val in GR_PROXY.items():
        if key.lower() in lith.lower():
            return float(val)
    return 65.0   # default intermediate


def _lith_color(lith: str) -> str:
    for key, col in LITHOLOGY_COLORS.items():
        if key.lower() in lith.lower():
            return col
    return "#AAAAAA"


def _lith_hatch(lith: str) -> str:
    for key, ht in LITHOLOGY_HATCHES.items():
        if key.lower() in lith.lower():
            return ht
    return ""


def _is_reservoir(lith: str) -> bool:
    return "sandstone" in lith.lower()


def _is_coal(lith: str) -> bool:
    return "coal" in lith.lower()


# ─────────────────────────────────────────────────────────────────────────────
def draw_single_log(fig, gs_col, litholog: list, title: str,
                    title_color: str, show_ylabel: bool = True):
    """
    Draw one pseudo-well log column in Techlog style.
    Panels (left→right):
      [0] Lithology fill (colour + hatch)
      [1] GR track with NTG shading
    Returns axes (ax_lith, ax_gr).
    """
    max_depth = litholog[-1]["depth_m"] + 1.5

    # Sub-gridspec: lith (wide) + GR track (narrow) + annotations
    inner = gs_col.subgridspec(1, 3,
                                width_ratios=[1.8, 1.4, 0.6],
                                wspace=0.0)
    ax_lith = fig.add_subplot(inner[0])
    ax_gr   = fig.add_subplot(inner[1])
    ax_ann  = fig.add_subplot(inner[2])

    for ax in (ax_lith, ax_gr, ax_ann):
        ax.set_facecolor(PETREL_STYLE["bg_panel"])
        ax.set_ylim(max_depth, 0)          # depth increasing downward
        for spine in ax.spines.values():
            spine.set_edgecolor(PETREL_STYLE["grid_color"])

    # ── Lithology track ───────────────────────────────────────────────────
    ax_lith.set_xlim(0, 1)
    ax_lith.set_xticks([])
    if show_ylabel:
        ax_lith.set_ylabel("Depth (m)", color=PETREL_STYLE["text_white"],
                            fontsize=10, labelpad=4)
    ax_lith.tick_params(axis="y", colors=PETREL_STYLE["text_white"],
                         labelsize=8.5, length=4)
    ax_lith.yaxis.set_major_locator(ticker.MultipleLocator(2))
    ax_lith.grid(axis="y", color=PETREL_STYLE["grid_color"],
                  linewidth=0.5, linestyle="--", alpha=0.5)

    ntg_intervals = []   # collect (top, bot, is_reservoir) for GR shading

    for i in range(len(litholog) - 1):
        top_d = litholog[i]["depth_m"]
        bot_d = litholog[i + 1]["depth_m"]
        thick = bot_d - top_d
        lith  = litholog[i]["lithology"]
        fc    = _lith_color(lith)
        ht    = _lith_hatch(lith)
        is_res= _is_reservoir(lith)
        is_c  = _is_coal(lith)

        rect = patches.Rectangle(
            (0.04, top_d), 0.92, thick,
            facecolor=fc, hatch=ht, edgecolor="#555", linewidth=0.6, alpha=0.92
        )
        ax_lith.add_patch(rect)

        # Coal: bold black bar
        if is_c:
            ax_lith.add_patch(patches.Rectangle(
                (0, top_d), 1, thick,
                facecolor=PETREL_STYLE["coal_color"],
                edgecolor=PETREL_STYLE["accent_gold"], linewidth=1.4, alpha=0.95
            ))
            ax_lith.text(0.5, (top_d + bot_d) / 2,
                         f"COAL  {thick:.1f}m",
                         ha="center", va="center", fontsize=8,
                         color=PETREL_STYLE["accent_gold"],
                         fontweight="bold",
                         path_effects=[pe.withStroke(linewidth=2, foreground="black")])
        elif thick >= 0.8:
            ax_lith.text(0.5, (top_d + bot_d) / 2,
                         lith, ha="center", va="center",
                         fontsize=6.8, color="white" if fc < "#777777" else "#222",
                         fontweight="bold",
                         path_effects=[pe.withStroke(linewidth=1.5, foreground="#111")])

        # Net pay highlight
        if is_res:
            ax_lith.add_patch(patches.Rectangle(
                (0, top_d), 0.04, thick,
                facecolor=PETREL_STYLE["accent_green"],
                linewidth=0, alpha=0.95
            ))
        ntg_intervals.append((top_d, bot_d, is_res, is_c))

    # ── GR Track ─────────────────────────────────────────────────────────
    ax_gr.set_xlim(0, 150)
    ax_gr.set_xticks([0, 30, 60, 90, 120, 150])
    ax_gr.set_xticklabels(["0","30","60","90","120","150"],
                            fontsize=6.5, color=PETREL_STYLE["text_subtle"])
    ax_gr.tick_params(axis="y", labelleft=False, length=3)
    ax_gr.grid(color=PETREL_STYLE["grid_color"], linewidth=0.4,
                linestyle="--", alpha=0.5)

    # GR trace — step function between sample points
    for i in range(len(litholog) - 1):
        top_d = litholog[i]["depth_m"]
        bot_d = litholog[i + 1]["depth_m"]
        gr    = _gr_interp(litholog[i]["lithology"])
        mid   = (top_d + bot_d) / 2.0

        # Colour fill: green=sand, grey=shale, black=coal
        if gr <= GR_NTG_CUTOFF:
            fc = PETREL_STYLE["accent_green"]
        elif gr >= GR_SHALE_POINT:
            fc = PETREL_STYLE["shale_color"]
        else:
            fc = PETREL_STYLE["accent_gold"]

        ax_gr.fill_betweenx([top_d, bot_d], [0, 0], [gr, gr],
                             color=fc, alpha=0.55)
        ax_gr.plot([gr, gr], [top_d, bot_d],
                   color=fc, linewidth=2.0, solid_capstyle="butt")

    # GR cut-off line
    ax_gr.axvline(GR_NTG_CUTOFF, color=PETREL_STYLE["accent_red"],
                   linewidth=1.2, linestyle="--", alpha=0.8)
    ax_gr.text(GR_NTG_CUTOFF + 2, max_depth * 0.04,
               f"GR={GR_NTG_CUTOFF}\n(NTG cut-off)",
               color=PETREL_STYLE["accent_red"], fontsize=6.0, va="top")

    # Track header
    ax_gr.set_xlabel("GR (API)\n0 ────── 150",
                      color=PETREL_STYLE["text_subtle"], fontsize=7)
    ax_gr.xaxis.set_label_position("top")
    ax_gr.xaxis.tick_top()

    # ── Annotations track ─────────────────────────────────────────────────
    ax_ann.set_xlim(0, 1)
    ax_ann.set_xticks([])
    ax_ann.tick_params(axis="y", labelleft=False, length=0)

    for i, (top_d, bot_d, is_res, is_c) in enumerate(ntg_intervals):
        struct = litholog[i].get("structure", "")
        if struct:
            ax_ann.text(0.05, (top_d + bot_d) / 2, struct,
                         va="center", ha="left", fontsize=5.8,
                         color=PETREL_STYLE["text_subtle"],
                         style="italic",
                         clip_on=True)

    # Column title
    ax_lith.set_title(title, color=title_color,
                       fontsize=10, fontweight="bold", pad=8,
                       backgroundcolor=PETREL_STYLE["bg_dark"])

    # Track header labels
    ax_lith.text(0.5, -0.5, "LITHOLOGY", transform=ax_lith.transData,
                  ha="center", va="top", fontsize=7,
                  color=PETREL_STYLE["text_subtle"])
    return ax_lith, ax_gr, ax_ann


# ─────────────────────────────────────────────────────────────────────────────
def plot_pseudo_well_logs(ntg_ram, ntg_shun, ntg_dub, out_plots):
    """
    Three-column Techlog-grade pseudo-well log display.
    Each column: lithology fill + GR proxy track + annotations.
    Correlation lines connect marker beds across wells.
    """
    fig = plt.figure(figsize=(20, 16))
    fig.patch.set_facecolor(PETREL_STYLE["bg_dark"])

    # Top strip for header
    gs_main = GridSpec(2, 1, figure=fig,
                        height_ratios=[0.06, 0.94],
                        hspace=0.02, top=0.96, bottom=0.04,
                        left=0.04, right=0.98)
    ax_header = fig.add_subplot(gs_main[0])
    ax_header.set_facecolor(PETREL_STYLE["bg_dark"])
    ax_header.axis("off")
    ax_header.text(0.5, 0.5,
                    "PSEUDO-WELL LOG DISPLAY  |  Raniganj Basin — Barakar & Panchet Formations\n"
                    "Ramnagar Colliery  ◆  Shunuri Village  ◆  Duburdi Coal Section  "
                    "│  GR Proxy: Coal=20 | Sand=30 | Silt=70 | Shale=120 API",
                    ha="center", va="center",
                    color=PETREL_STYLE["accent_gold"], fontsize=11,
                    fontweight="bold", transform=ax_header.transAxes)

    gs_logs = GridSpec(1, 3, figure=fig,
                        wspace=0.0, hspace=0,
                        top=0.92, bottom=0.04,
                        left=0.04, right=0.98)
    # Sub-columns for each log
    gs0 = gs_logs[0, 0]
    gs1 = gs_logs[0, 1]
    gs2 = gs_logs[0, 2]

    ax0_lith, ax0_gr, ax0_ann = draw_single_log(
        fig, gs0, LITHOLOG_RAMNAGAR,
        "RAMNAGAR COLLIERY\nBarakar Formation (CBM Play)",
        PETREL_STYLE["accent_green"], show_ylabel=True
    )
    ax1_lith, ax1_gr, ax1_ann = draw_single_log(
        fig, gs1, LITHOLOG_SHUNURI,
        "SHUNURI VILLAGE\nPanchet / Barakar Contact",
        PETREL_STYLE["accent_blue"], show_ylabel=False
    )
    ax2_lith, ax2_gr, ax2_ann = draw_single_log(
        fig, gs2, LITHOLOG_DUBURDI,
        "DUBURDI SECTION\nBarakar Formation (Coal Seam)",
        PETREL_STYLE["accent_gold"], show_ylabel=False
    )

    # ── Correlation lines ─────────────────────────────────────────────────
    # Coal seam: Ramnagar @ 6.0m ↔ Duburdi @ 6.5m (same formation)
    # Shale marker: Ramnagar @ 9.0m ↔ Shunuri @ 3.0m (approx correlative)
    for (ax_from, d_from, ax_to, d_to, color, label) in [
        (ax0_lith, 6.0, ax2_lith, 6.5,
         PETREL_STYLE["coal_color"], "Coal marker"),
        (ax0_lith, 9.0, ax1_lith, 3.0,
         PETREL_STYLE["accent_blue"], "Shale correlative"),
        (ax0_lith, 3.0, ax2_lith, 3.5,
         PETREL_STYLE["shale_color"], "Base sand"),
    ]:
        con = matplotlib.patches.ConnectionPatch(
            xyA=(1.0, d_from), coordsA=ax_from.transData,
            xyB=(0.0, d_to),   coordsB=ax_to.transData,
            color=color, linewidth=1.6, linestyle="--",
            alpha=0.75, zorder=10
        )
        fig.add_artist(con)

    # ── NTG Summary bar (bottom strip) ────────────────────────────────────
    # Overlay NTG boxes on each log title area
    for ax_l, ntg_d, color in [
        (ax0_lith, ntg_ram, PETREL_STYLE["accent_green"]),
        (ax1_lith, ntg_shun, PETREL_STYLE["accent_blue"]),
        (ax2_lith, ntg_dub, PETREL_STYLE["accent_gold"]),
    ]:
        ax_l.text(
            0.98, 0.995,
            f"NTG = {ntg_d['ntg']:.2f}\n"
            f"Net  = {ntg_d['net_m']:.1f} m\n"
            f"Coal = {ntg_d['coal_m']:.1f} m\n"
            f"Gross= {ntg_d['gross_m']:.1f} m",
            transform=ax_l.transAxes,
            ha="right", va="top", fontsize=8.5, fontweight="bold",
            color=color,
            bbox=dict(boxstyle="round,pad=0.4",
                       facecolor=PETREL_STYLE["bg_dark"],
                       edgecolor=color, alpha=0.92)
        )

    # Legend strip
    legend_items = [
        patches.Patch(facecolor=LITHOLOGY_COLORS["Sandstone"],
                       hatch=LITHOLOGY_HATCHES["Sandstone"],
                       edgecolor="grey", label="Sandstone (Reservoir)"),
        patches.Patch(facecolor=LITHOLOGY_COLORS["Shale"],
                       hatch=LITHOLOGY_HATCHES["Shale"],
                       edgecolor="grey", label="Shale (Seal)"),
        patches.Patch(facecolor=LITHOLOGY_COLORS["Coal"],
                       hatch=LITHOLOGY_HATCHES["Coal"],
                       edgecolor="grey", label="Coal (CBM Source)"),
        patches.Patch(facecolor=LITHOLOGY_COLORS["Siltstone"],
                       hatch=LITHOLOGY_HATCHES["Siltstone"],
                       edgecolor="grey", label="Siltstone"),
        patches.Patch(facecolor=LITHOLOGY_COLORS["Carbonaceous shale"],
                       edgecolor="grey", label="Carbonaceous Shale"),
        patches.Patch(facecolor=PETREL_STYLE["accent_green"],
                       label="Net pay interval (left bar)"),
    ]
    fig.legend(handles=legend_items, loc="lower center", ncol=6,
                fontsize=8.5, framealpha=0.8,
                facecolor=PETREL_STYLE["bg_panel"],
                labelcolor=PETREL_STYLE["text_white"],
                bbox_to_anchor=(0.5, 0.001))

    save_figure(fig, os.path.join(out_plots, "pseudo_well_logs.png"), dpi=230)


# ─────────────────────────────────────────────────────────────────────────────
def plot_stratigraphic_column(out_plots):
    """
    Standalone Gondwana stratigraphic column styled like a Petrel formation chart.
    """
    fig, (ax_col, ax_leg) = plt.subplots(1, 2, figsize=(13, 11),
                                           gridspec_kw={"width_ratios":[2,1]})
    fig.patch.set_facecolor(PETREL_STYLE["bg_dark"])

    strat_entries = [
        # (Formation, thick_px, color, hatch, age_range, petroleum_note)
        ("Suprapanchet",      30, "#E59866", "ooo",  "190–220 Ma", "Unconformity marker"),
        ("Panchet",           50, "#FAD7A0", "---",  "220–240 Ma", "Reservoir SS + cap rock"),
        ("Raniganj",          40, "#5D4E75", "XXX",  "240–250 Ma", "Secondary CBM reservoir"),
        ("Barren Measures",   35, "#7F8C8D", "///",  "250–260 Ma", "Shale seal (regional)"),
        ("Barakar",           70, "#1C2833", "XXX",  "260–280 Ma", "★ Primary CBM source + reservoir"),
        ("Talchir",           25, "#4A90D9", "...",  "280–290 Ma", "Glacial tillite — basal seal"),
        ("CGC Basement",      55, "#C9A84C", "///",  "> 500 Ma",   "Heat source, fault template"),
    ]

    ax_col.set_facecolor(PETREL_STYLE["bg_panel"])
    for spine in ax_col.spines.values():
        spine.set_edgecolor(PETREL_STYLE["grid_color"])
    ax_col.set_xlim(0, 10)
    y_cur = 0
    y_positions = []
    for (name, thick, color, hatch, age, note) in strat_entries:
        # Main formation block
        rect = patches.Rectangle((0.5, y_cur), 7.0, thick,
                                   facecolor=color, hatch=hatch,
                                   edgecolor="white", linewidth=1.0, alpha=0.92)
        ax_col.add_patch(rect)
        # Formation name
        ax_col.text(4.0, y_cur + thick/2, name,
                     ha="center", va="center", fontsize=11, fontweight="bold",
                     color="white" if color in ["#1C2833","#5D4E75","#C9A84C"] else "#1a1a1a",
                     path_effects=[pe.withStroke(linewidth=2, foreground="#111")])
        # Age label
        ax_col.text(8.0, y_cur + thick/2, age,
                     ha="left", va="center", fontsize=9,
                     color=PETREL_STYLE["text_subtle"])
        # Petroleum note
        ax_col.text(0.3, y_cur + thick/2, note,
                     ha="left", va="center", fontsize=7.8, style="italic",
                     color=PETREL_STYLE["accent_gold"] if "★" in note else PETREL_STYLE["text_subtle"])
        y_positions.append((y_cur, y_cur + thick, name, color))
        y_cur += thick

    # Unconformity line
    unconformity_y = sum(e[1] for e in strat_entries[2:])
    ax_col.axhline(strat_entries[5][1] + strat_entries[4][1] +
                    strat_entries[3][1] + strat_entries[2][1] +
                    strat_entries[1][1] + strat_entries[0][1],
                    color=PETREL_STYLE["accent_red"],
                    linewidth=2.5, linestyle="--", zorder=10)
    ax_col.text(5, strat_entries[5][1]+strat_entries[4][1]+
                strat_entries[3][1]+strat_entries[2][1]+
                strat_entries[1][1]+strat_entries[0][1] + 1,
                "─── NONCONFORMITY ───",
                ha="center", color=PETREL_STYLE["accent_red"],
                fontsize=10, fontweight="bold")

    # Lamproite dyke
    dyke_x = 7.9
    ax_col.add_patch(patches.FancyArrow(
        dyke_x, 0, 0, y_cur,
        width=0.25, head_width=0.0, head_length=0.0,
        facecolor="#8E44AD", edgecolor="#C39BD3", linewidth=1.2,
        alpha=0.85, zorder=8
    ))
    ax_col.text(dyke_x + 0.18, y_cur / 2,
                "Lamproite\ndyke\n(youngest)",
                color="#C39BD3", fontsize=8, fontweight="bold", va="center")

    # Coal seam indicators
    for y_top, y_bot, name, _ in y_positions:
        if "Barakar" in name:
            for coal_y in [y_top + 15, y_top + 35, y_top + 55]:
                if coal_y < y_bot:
                    ax_col.add_patch(patches.Rectangle(
                        (0.5, coal_y), 7.0, 2.5,
                        facecolor="black", edgecolor=PETREL_STYLE["accent_gold"],
                        linewidth=0.8, alpha=0.9, zorder=6
                    ))
                    ax_col.text(4.0, coal_y + 1.25, "━━ Coal seam ━━",
                                ha="center", va="center", fontsize=7.5,
                                color=PETREL_STYLE["accent_gold"], fontweight="bold")

    ax_col.set_ylim(y_cur + 5, -5)   # depth increases downward
    ax_col.set_xlim(0, 10)
    ax_col.set_xlabel("←  Formation extent  →",
                       color=PETREL_STYLE["text_white"], fontsize=10)
    ax_col.set_ylabel("Relative stratigraphic depth (schematic m)",
                       color=PETREL_STYLE["text_white"], fontsize=10)
    ax_col.tick_params(colors=PETREL_STYLE["text_white"], labelsize=9)
    ax_col.set_xticks([])
    ax_col.set_title("Gondwana Stratigraphic Column\nRaniganj Basin — Basement to Surface",
                      color=PETREL_STYLE["accent_gold"], fontsize=12, fontweight="bold")

    # ── Petroleum systems summary (right panel) ───────────────────────────
    ax_leg.set_facecolor(PETREL_STYLE["bg_panel"])
    for spine in ax_leg.spines.values():
        spine.set_edgecolor(PETREL_STYLE["grid_color"])
    ax_leg.axis("off")

    ps_rows = [
        ("Petroleum System Element", "Formation",         "Quality"),
        ("★ Source Rock",            "Barakar coals",     "EXCELLENT\n(Ro≈1.8%, gas window)"),
        ("Reservoir",                "Barakar sandstone", "GOOD (NTG 0.44–0.50)"),
        ("Reservoir (secondary)",    "Raniganj/Panchet",  "MODERATE (NTG 0.40)"),
        ("Regional Seal",            "Barren Measures",   "GOOD (thick shale)"),
        ("Local Seal",               "Panchet mudstone",  "MODERATE"),
        ("Trap",                     "Basement faults",   "GOOD (N20°E faults)"),
        ("Trap (secondary)",         "Rollover anticlines","SPECULATIVE"),
        ("Timing",                   "Post-Triassic",     "FAVOURABLE (CBM)"),
        ("Critical Moment",          "~50 Ma",            "Gas generation active"),
        ("Maturity (estimated)",     "Ro ≈ 1.8 %",        "Dry gas / CBM window"),
    ]

    row_h = 0.088
    for ri, (a, b, c) in enumerate(ps_rows):
        y = 1.0 - ri * row_h
        bg = PETREL_STYLE["accent_gold"] if ri == 0 else (
             PETREL_STYLE["bg_dark"] if ri % 2 else PETREL_STYLE["bg_panel"])
        fc = PETREL_STYLE["bg_dark"] if ri == 0 else PETREL_STYLE["text_white"]
        cq = (PETREL_STYLE["accent_green"] if "EXCELLENT" in c or "GOOD" in c
               else PETREL_STYLE["accent_gold"] if "MODERATE" in c
               else PETREL_STYLE["text_subtle"])
        ax_leg.text(0.02, y - row_h/2, a, transform=ax_leg.transAxes,
                     va="center", ha="left", fontsize=8.5,
                     fontweight="bold" if ri == 0 else "normal",
                     color=fc if ri == 0 else PETREL_STYLE["text_white"],
                     bbox=dict(boxstyle="round,pad=0.2", facecolor=bg,
                                edgecolor=PETREL_STYLE["grid_color"], alpha=0.95))
        ax_leg.text(0.36, y - row_h/2, b, transform=ax_leg.transAxes,
                     va="center", ha="left", fontsize=8,
                     color=PETREL_STYLE["text_subtle"])
        ax_leg.text(0.65, y - row_h/2, c, transform=ax_leg.transAxes,
                     va="center", ha="left", fontsize=8,
                     color=cq if ri > 0 else fc, fontweight="bold" if ri == 0 else "normal")
    ax_leg.set_title("Petroleum Systems Summary",
                      color=PETREL_STYLE["accent_gold"], fontsize=11, fontweight="bold")

    fig.suptitle(
        "Module 4 — Stratigraphic Correlation & Petroleum Systems Summary\n"
        "Raniganj Gondwana Basin | IIT Kharagpur Field Campaigns 2024",
        color=PETREL_STYLE["accent_gold"], fontsize=13, fontweight="bold", y=0.99)

    save_figure(fig, os.path.join(out_plots, "stratigraphic_correlation.png"), dpi=230)


# ─────────────────────────────────────────────────────────────────────────────
def run(out_dir="outputs/"):
    out_plots  = os.path.join(out_dir, "plots")
    out_metrics= os.path.join(out_dir, "metrics")
    out_field  = os.path.join(out_dir, "field_data")
    for d in [out_plots, out_metrics, out_field]:
        os.makedirs(d, exist_ok=True)

    print("\n" + "═"*60)
    print("  MODULE 4 — Stratigraphic Logs & Correlation")
    print("═"*60)

    ntg_ram  = compute_ntg(LITHOLOG_RAMNAGAR)
    ntg_shun = compute_ntg(LITHOLOG_SHUNURI)
    ntg_dub  = compute_ntg(LITHOLOG_DUBURDI)

    print(f"  NTG: Ramnagar={ntg_ram['ntg']:.2f}  "
          f"Shunuri={ntg_shun['ntg']:.2f}  Duburdi={ntg_dub['ntg']:.2f}")
    print(f"  Coal: Ram={ntg_ram['coal_m']:.1f}m  "
          f"Shun={ntg_shun['coal_m']:.1f}m  Dub={ntg_dub['coal_m']:.1f}m")

    plot_pseudo_well_logs(ntg_ram, ntg_shun, ntg_dub, out_plots)
    plot_stratigraphic_column(out_plots)

    # Save CSVs
    for df_, name in [
        (LITHOLOG_RAMNAGAR, "litholog_ramnagar"),
        (LITHOLOG_SHUNURI,  "litholog_shunuri"),
        (LITHOLOG_DUBURDI,  "litholog_duburdi"),
    ]:
        pd.DataFrame(df_).to_csv(
            os.path.join(out_field, f"{name}.csv"), index=False)
    pd.DataFrame(GONDWANA_STRATIGRAPHY).to_csv(
        os.path.join(out_field, "gondwana_stratigraphy.csv"), index=False)

    save_json({
        "ntg_ramnagar": ntg_ram,
        "ntg_shunuri":  ntg_shun,
        "ntg_duburdi":  ntg_dub,
        "gr_cutoffs": {
            "clean_sand_api": GR_CLEAN_SAND,
            "shale_point_api": GR_SHALE_POINT,
            "ntg_cutoff_api": GR_NTG_CUTOFF,
        },
        "reservoir_note": (
            "NTG (Ramnagar Barakar) = {:.2f} — {:.1f}m net sand / {:.1f}m gross. "
            "Coal = {:.1f}m (Duburdi seam). "
            "OGIP ∝ NTG: 10% NTG increase → 10% OGIP increase. "
            "GR cut-off = {} API (Vshale = 0.5 line).".format(
                ntg_ram["ntg"], ntg_ram["net_m"], ntg_ram["gross_m"],
                ntg_dub["coal_m"], GR_NTG_CUTOFF
            )
        ),
    }, os.path.join(out_metrics, "net_to_gross.json"))

    print("  ✓  Module 4 complete\n")
    return ntg_ram, ntg_shun, ntg_dub


# Need this import inside the function body for ConnectionPatch
import matplotlib

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="outputs/")
    args = p.parse_args()
    run(args.out)
