"""
utils.py — Shared utilities for all pipeline modules
"""
import re, os, json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches


# ─────────────────────────────────────────────────────────────────────────────
# Petrel/Techlog-grade style config
# ─────────────────────────────────────────────────────────────────────────────
PETREL_STYLE = {
    "bg_dark":        "#0d1117",
    "bg_panel":       "#141b26",
    "grid_color":     "#1f2d3d",
    "text_white":     "#e8edf2",
    "text_subtle":    "#8ba3bf",
    "accent_gold":    "#f0a500",
    "accent_green":   "#00c851",
    "accent_red":     "#ff4444",
    "accent_blue":    "#4da6ff",
    "sand_color":     "#F5CBA7",
    "shale_color":    "#7F8C8D",
    "coal_color":     "#1C2833",
    "carb_shale":     "#4A4A4A",
    "silt_color":     "#D4AC0D",
    "mud_color":      "#873600",
}

LITHOLOGY_COLORS = {
    "Sandstone":          "#F5CBA7",
    "Siltstone":          "#D4AC0D",
    "Shale":              "#7F8C8D",
    "Carbonaceous shale": "#4A4A4A",
    "Coal":               "#1C2833",
    "Mudstone":           "#873600",
    "Conglomerate":       "#E59866",
    "Limestone":          "#AED6F1",
}

LITHOLOGY_HATCHES = {
    "Sandstone":          ".....",
    "Siltstone":          "---",
    "Shale":              "///",
    "Carbonaceous shale": "xxx",
    "Coal":               "XXX",
    "Mudstone":           "\\\\\\",
    "Conglomerate":       "ooo",
}


# ─────────────────────────────────────────────────────────────────────────────
# Parsing helpers
# ─────────────────────────────────────────────────────────────────────────────
def parse_dip_dir(dip_dir_str: str, strike: float) -> float:
    """Convert a dip-direction string (e.g. 'N10E', 'NW', 'N') to azimuth degrees."""
    s = str(dip_dir_str).strip().upper()
    if s in ("N","NORTH"):    return (strike + 90) % 360
    if s in ("S","SOUTH"):    return (strike - 90) % 360
    if s in ("E","EAST"):     return 90.0
    if s in ("W","WEST"):     return 270.0
    if s == "NW":             return 315.0
    if s == "SW":             return 225.0
    if s == "NE":             return 45.0
    if s == "SE":             return 135.0
    m = re.match(r"N(\d+)([EW])", s)
    if m:
        deg = int(m.group(1))
        return float(deg) if m.group(2) == "E" else float(360 - deg)
    return float((strike + 90) % 360)


def parse_paleocurrent(raw: str) -> float | None:
    """Convert e.g. 'S40W' → azimuth degrees (0=N, CW)."""
    s = raw.strip().upper()
    m = re.match(r"([NS])(\d+)([EW])", s)
    if not m: return None
    ns, deg, ew = m.group(1), int(m.group(2)), m.group(3)
    if ns == "N" and ew == "E": return float(deg)
    if ns == "N" and ew == "W": return float(360 - deg)
    if ns == "S" and ew == "E": return float(180 - deg)
    if ns == "S" and ew == "W": return float(180 + deg)
    return None


# ─────────────────────────────────────────────────────────────────────────────
# I/O helpers
# ─────────────────────────────────────────────────────────────────────────────
def save_json(data: dict, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
    print(f"    Saved → {path}")


def save_figure(fig: plt.Figure, path: str, dpi: int = 240):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close(fig)
    kb = os.path.getsize(path) / 1024
    print(f"    Saved → {path}  ({kb:.0f} KB)")


# ─────────────────────────────────────────────────────────────────────────────
# Petrel-style figure factory
# ─────────────────────────────────────────────────────────────────────────────
def petrel_figure(nrows=1, ncols=1, figsize=(14, 9), **kwargs):
    """Return a figure pre-styled to look like Petrel/Techlog output."""
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, **kwargs)
    fig.patch.set_facecolor(PETREL_STYLE["bg_dark"])
    for ax in (axes if hasattr(axes, "__iter__") else [axes]):
        try:
            ax.set_facecolor(PETREL_STYLE["bg_panel"])
            ax.tick_params(colors=PETREL_STYLE["text_white"], labelsize=9)
            ax.xaxis.label.set_color(PETREL_STYLE["text_white"])
            ax.yaxis.label.set_color(PETREL_STYLE["text_white"])
            ax.title.set_color(PETREL_STYLE["accent_gold"])
            for spine in ax.spines.values():
                spine.set_edgecolor(PETREL_STYLE["grid_color"])
            ax.grid(True, color=PETREL_STYLE["grid_color"],
                    linewidth=0.5, linestyle="--", alpha=0.7)
        except Exception:
            pass
    return fig, axes


def styled_colorbar(im, ax, label, fig):
    cbar = fig.colorbar(im, ax=ax, pad=0.02, fraction=0.035)
    cbar.set_label(label, color=PETREL_STYLE["text_white"], fontsize=9)
    cbar.ax.yaxis.set_tick_params(color=PETREL_STYLE["text_white"])
    plt.setp(cbar.ax.yaxis.get_ticklabels(),
             color=PETREL_STYLE["text_white"])
    return cbar


# ─────────────────────────────────────────────────────────────────────────────
# Net-to-gross calculator
# ─────────────────────────────────────────────────────────────────────────────
def compute_ntg(litholog: list, reservoir_facies=("Sandstone",),
                non_reservoir_facies=("Shale","Mudstone","Coal","Carbonaceous shale","Siltstone")) -> dict:
    """
    Compute Net-to-Gross ratio from a litholog list of dicts with 'depth_m' and 'lithology'.
    NTG = Net pay (reservoir) / Gross interval
    NTG feeds directly into OGIP = A × h × φ × Sg × NTG / Bg
    """
    if len(litholog) < 2:
        return {"ntg": 0, "net_m": 0, "gross_m": 0, "coal_m": 0}
    gross, net, coal = 0.0, 0.0, 0.0
    for i in range(len(litholog) - 1):
        thick = litholog[i+1]["depth_m"] - litholog[i]["depth_m"]
        lith  = litholog[i]["lithology"]
        gross += thick
        if any(f.lower() in lith.lower() for f in reservoir_facies):
            net += thick
        if "coal" in lith.lower():
            coal += thick
    ntg = net / gross if gross > 0 else 0.0
    return {
        "ntg":     round(ntg, 4),
        "net_m":   round(net, 2),
        "gross_m": round(gross, 2),
        "coal_m":  round(coal, 2),
        "percent_net":  round(ntg * 100, 1),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Synthetic Sentinel-2 + DEM stack generator
# ─────────────────────────────────────────────────────────────────────────────
def generate_synthetic_stack(bbox, all_classes, spectral_sigs,
                              all_field_data, pixel_size=0.0004, seed=42):
    """
    Build a spatially-coherent synthetic Sentinel-2 + DEM stack.
    Returns (stack, transform, crs, band_names, class_map).
    """
    from scipy.ndimage import gaussian_filter
    import rasterio
    from rasterio.transform import from_bounds
    from rasterio.crs import CRS

    rng = np.random.default_rng(seed)
    lat_min, lat_max, lon_min, lon_max = bbox
    n_rows = max(50, int((lat_max - lat_min) / pixel_size))
    n_cols = max(50, int((lon_max - lon_min) / pixel_size))
    transform = from_bounds(lon_min, lat_min, lon_max, lat_max, n_cols, n_rows)
    crs = CRS.from_epsg(4326)

    lats = np.linspace(lat_max, lat_min, n_rows)
    lons = np.linspace(lon_min, lon_max, n_cols)
    LON, LAT = np.meshgrid(lons, lats)

    class_probs = np.zeros((len(all_classes), n_rows, n_cols))
    for loc_id, d in all_field_data.items():
        rock = d["rock"]
        if rock not in all_classes: continue
        ci = all_classes.index(rock)
        dist = np.sqrt((LAT - d["lat"])**2 + (LON - d["lon"])**2)
        w = np.exp(-0.5 * (dist / 0.018)**2)
        class_probs[ci] += w

    # Geological background priors
    class_probs[0] += 0.28   # GGG dominant basement
    class_probs[7] += 0.18   # Barakar
    class_probs[6] += 0.08   # Talchir
    class_probs[10] += 0.07  # Alluvium
    prob_sum = class_probs.sum(axis=0, keepdims=True)
    class_probs /= np.where(prob_sum == 0, 1, prob_sum)
    class_map = gaussian_filter(
        class_probs.argmax(axis=0).astype(float), sigma=5
    )
    class_map = np.clip(np.round(class_map).astype(int), 0, len(all_classes)-1)

    bands = ["B2","B3","B4","B8","B11","B12"]
    band_stack = np.zeros((len(bands), n_rows, n_cols), dtype=np.float32)
    for bi, band in enumerate(bands):
        layer = np.zeros((n_rows, n_cols), dtype=np.float32)
        for ci, rock in enumerate(all_classes):
            sig = spectral_sigs[rock][band]
            mask = (class_map == ci)
            if mask.sum():
                layer[mask] = rng.normal(sig, sig*0.055, mask.sum())
        band_stack[bi] = gaussian_filter(np.clip(layer, 0.001, 1.0), sigma=1.5)

    # DEM
    elev = np.zeros((n_rows, n_cols), dtype=np.float32)
    for ci, rock in enumerate(all_classes):
        mask = (class_map == ci)
        if mask.sum():
            elev[mask] = spectral_sigs[rock]["elev"] + rng.normal(0, 6, mask.sum())
    elev = gaussian_filter(np.clip(elev + np.linspace(0,20,n_rows)[:,None], 85, 240), sigma=5)

    dy, dx = np.gradient(elev)
    slope = np.degrees(np.arctan(np.sqrt(dy**2+dx**2)/pixel_size/111320))
    slope = np.clip(slope, 0, 45).astype(np.float32)
    aspect = (np.degrees(np.arctan2(-dx, dy)) % 360).astype(np.float32)
    slope_rad = np.radians(np.clip(slope, 0.5, 45))
    elev_norm = (elev - elev.min()) / (np.ptp(elev) + 1e-6)
    twi = np.log(1/(elev_norm+0.01) / (np.tan(slope_rad)+0.001)).astype(np.float32)
    hillshade = np.clip(
        np.cos(np.radians(45))*np.cos(slope_rad) +
        np.sin(np.radians(45))*np.sin(slope_rad)*np.cos(np.radians(315)-np.radians(aspect)),
        0, 1
    ).astype(np.float32)

    full_stack = np.concatenate([
        band_stack,
        elev[None].astype(np.float32),
        slope[None], aspect[None], twi[None], hillshade[None],
    ], axis=0)
    band_names = bands + ["elev","slope","aspect","twi","hillshade"]
    return full_stack, transform, crs, band_names, class_map
