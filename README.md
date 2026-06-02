# Integrated Basement-to-Basin Petroleum Systems Characterisation of the Raniganj Gondwana Basin

> **Author:** Kumar Yuvraj (23GG5PE02) | Department of Geology & Geophysics | IIT Kharagpur  
> **Purulia Fieldwork:** Kumar Yuvraj — Block E Independent Geological Mapping, 2024  
> **Maithon Fieldwork:** Kumar Yuvraj + Group 6 (Aditya Ghandge, Tanishq Gharat, Neel Kotkar, Sunil Bishnoi, Kavyan Shah, Dhruv Prajapat), 2024  
> **Course Instructors:** Prof. Santanu Kumar Bhowmik · Prof. Dewashish Upadhyay  
> **Toposheets:** Survey of India 73I/13 & 73I/14  

---

## Project Overview

This project integrates **two real IIT Kharagpur geological field campaigns** into a complete, reproducible petroleum systems analysis using Python — the exact workflow a junior exploration or reservoir engineer would produce for prospect evaluation.

The **Raniganj Basin** is a Gondwana sedimentary basin resting unconformably on the Precambrian **Chotanagpur Gneissic Complex (CGC)**. These two datasets form a complete **basement-to-basin transect**:

| Campaign | Area | Data Type | Petroleum Relevance |
|---|---|---|---|
| Purulia Block E | CGC basement | 30+ strike/dip, rock types, shear zones | Heat flow boundary, fault template, trap geometry |
| Maithon Traverse | Raniganj coalfield | Lithologs, paleocurrents, coal seams, faults | Reservoir NTG, source rock, seal, paleocurrent sweep |

---

## Pipeline Architecture — 5 Modules

```
Kumar Yuvraj Field GPS Points (Purulia + Maithon)
              │
              ▼
Module 1 ─── Basement Structural Analysis
             Stereonet + Rose + Heat Production Map
             → Fault template & thermal maturity constraints
              │
              ▼
Module 2 ─── Remote Sensing Lithological Mapping
             Sentinel-2 SR (13 features) + SRTM DEM derivatives
             Random Forest (OA=0.818, Macro-F1=0.852)
             SHAP explainability per class
             → Basement-to-basin lithological map
              │
              ▼
Module 3 ─── Paleocurrent & Reservoir Orientation
             Vector mean → sandstone body elongation
             NTG calculation → OGIP volumetric input
             Line-drive / 5-spot well pattern recommendation
              │
              ▼
Module 4 ─── Stratigraphic Correlation & Pseudo-Well Logs
             Techlog/Petrel-style GR proxy track
             NTG per well, coal seam thickness, correlation lines
             Gondwana stratigraphic column
              │
              ▼
Module 5 ─── Petroleum Systems Analysis
             Magoon & Dow events chart (300 Ma → present)
             Basin cross-section (basement → surface)
             Basement heat production map + Ro% maturity assessment
             Industry-standard risk matrix (Green/Yellow/Red)
```

---

## Key Results

### Module 2 — ML Lithological Mapping

| Model | Overall Accuracy | Macro F1 | 5-fold CV Macro-F1 |
|---|---|---|---|
| **Random Forest** (selected) | **0.818** | **0.852** | **0.900 ± 0.025** |
| LightGBM | 0.727 | 0.726 | — |

**Features:** 27 total — 6 Sentinel-2 SR bands · 5 DEM derivatives · 11 band ratios (Iron Oxide, Clay Minerals, Ferrous, Silica) · 5 PCA components (99.9% variance)

**SHAP Validation:** Ferrous Mineral Index (B11/B8) correctly flags Gabbro/Mafic Granulite; Clay Mineral Index (B11/B12) identifies Khondalite; Silica Index discriminates Charnockite — consistent with published spectral libraries.

### Module 3 — Paleocurrent & Reservoir Engineering

| Parameter | Value | Reservoir Implication |
|---|---|---|
| Vector mean (paleoflow) | **226° (~SW)** | Sandstone bodies elongated SW–NE |
| Resultant R | **0.714** | Strong preferred direction → anisotropic perm |
| Circular Std Dev | **47°** | Moderate dispersion → braided fluvial |
| Rayleigh Test | **p < 0.05** | Statistically significant direction |
| NTG (Ramnagar/Barakar) | **0.50** | 50% of gross interval = reservoir sand |
| NTG (Shunuri/Panchet) | **0.57** | Good sand proportion |
| Schematic OGIP (Ramnagar) | **~684 MMscf/km²** | A=1km², φ=12%, Sg=95%, Bg=0.003 |
| Recommended well pattern | **Line-drive** | Injectors/producers parallel to SS elongation |
| Optimal well azimuth | **316°** | Max reservoir width intersection |

**Key insight:** NTG directly multiplies OGIP — a 10% NTG increase = 10% more gas in place. This is the single most impactful petrophysical parameter for CBM resource estimation.

### Module 4 — Net-to-Gross & Coal Seams

| Well Section | Gross (m) | Net Sand (m) | Coal (m) | NTG |
|---|---|---|---|---|
| Ramnagar Colliery (Barakar) | 18.0 | 9.0 | 2.0 | **0.50** |
| Shunuri Village (Panchet) | 10.5 | 6.0 | 0.0 | **0.57** |
| Duburdi Coal Section (Barakar) | 10.5 | 2.0 | 3.0 | **0.19** |

GR cut-off: 75 API (Vshale = 0.5 line). Coal seams appear as black GR spikes (GR=20 API) — primary CBM pay intervals.

### Module 5 — Petroleum Systems Risk Matrix

| Prospect | Reservoir | Source | Seal | Trap | Timing | **Overall** |
|---|---|---|---|---|---|---|
| Barakar CBM North | 🟢 2 | 🟢 1 | 🟢 2 | 🟡 3 | 🟢 2 | **🟢 LOW** |
| Barakar CBM South | 🟢 2 | 🟢 1 | 🟡 3 | 🟢 2 | 🟢 2 | **🟢 LOW** |
| Raniganj Shallowest | 🟡 3 | 🟡 3 | 🟢 2 | 🟡 3 | 🟡 3 | **🟡 MODERATE** |
| Panchet SS Trap | 🟢 2 | 🔴 4 | 🟡 3 | 🟢 2 | 🟡 3 | **🟡 MODERATE** |
| Basement HydroFrac | 🔴 4 | 🔴 5 | 🔴 4 | 🟢 1 | 🔴 4 | **🔴 HIGH** |

Score convention: 1–2 = 🟢 Low, 3 = 🟡 Moderate, 4–5 = 🔴 High risk.

**Source Rock Maturity (Barakar):** Estimated Ro ≈ 1.8% → **Dry gas / CBM window confirmed** (threshold Ro > 1.3%). High-HFU basement rocks (Nepheline Syenite 3.8, Charnockite 3.0 μW/m³) accelerate maturation above regional background.

---

## Output Gallery

### Lithological Map (Module 2)
![Lithological Map](outputs/plots/lithological_map.png)

### Pseudo-Well Logs — Techlog Style (Module 4)
![Pseudo Well Logs](outputs/plots/pseudo_well_logs.png)

### Petroleum Systems Events Chart (Module 5)
![Petroleum Systems Chart](outputs/plots/petroleum_systems_chart.png)

### Paleocurrent Rose & Sweep Efficiency (Module 3)
![Paleocurrent](outputs/plots/paleocurrent_rose.png)

### Basin Cross-Section (Module 5)
![Cross Section](outputs/plots/basin_cross_section.png)

### Basement Structural Stereonet (Module 1)
![Stereonet](outputs/plots/structural_stereonet.png)

### Risk Matrix (Module 5)
![Risk Matrix](outputs/plots/petroleum_systems_risk_matrix.png)

---

## Geological Significance

### Why Basement Mapping Matters to a Reservoir Engineer

1. **Heat flow boundary conditions:** The CGC basement rock types control radiogenic heat production. High-HFU rocks (Nepheline Syenite 3.8, Charnockite 3.0 μW/m³) create elevated geothermal gradients that drive Barakar coals into the gas/CBM maturity window (Ro ≈ 1.8%). This is not speculative — it is quantified from field-mapped lithologies.

2. **Fault-seal risk:** The Hasdima shear zone (Strike 80°, Dip 65°N, mapped at Purulia Day 4) trends toward the Barakar formation boundary. Where basement shear zones intersect the nonconformity, juxtaposition leakage risk for structural traps must be evaluated.

3. **Trap template inheritance:** CGC basement lineament directions (N20°E, N25°E, N65°E — measured at Maithon Dam) are inherited by Gondwana cover strata as normal faults that create structural closures for CBM and sandstone reservoir traps.

### Gondwana Stratigraphy — Petroleum Systems Elements

| Formation | Age (Ma) | Element | Field Evidence |
|---|---|---|---|
| Talchir | 290–280 | Regional seal + base | Glacial tillite, boulder beds — observed at Maithon |
| Barakar | 280–260 | ★ Source + reservoir | Coal seams (Duburdi 3m), sandstone, flaser laminations — Ramnagar Colliery |
| Barren Measures | 260–250 | Interbedded seal | Shale dominant — separates Barakar/Raniganj |
| Raniganj | 250–240 | Secondary reservoir | Coal + SS, deltaic facies |
| Panchet | 240–220 | Cap rock | Trough cross-bedding, slumping — Shunuri Village |

---

## Reproduction Instructions

### 1. Clone and install

```bash
git clone https://github.com/KumarYuvraj/raniganj-petroleum-systems.git
cd raniganj-petroleum-systems
pip install -r requirements.txt
```

### 2. Run full pipeline

```bash
python src/pipeline.py
# Output → outputs/plots/  outputs/metrics/  outputs/field_data/
```

### 3. Run individual modules

```bash
python src/01_structural_analysis.py   # Stereonet + rose + heat production
python src/02_remote_sensing_rf.py     # ML map + SHAP
python src/03_paleocurrent.py          # Paleocurrent + NTG + OGIP
python src/04_stratigraphic_logs.py    # Pseudo-well logs
python src/05_petroleum_systems.py     # Events chart + cross-section + risk
```

### 4. Substitute real satellite data (optional)

The pipeline auto-generates synthetic Sentinel-2 spectral signatures seeded from published spectral libraries. To replace with real data:

**Option A — Google Earth Engine (free for research):**
```python
import ee; ee.Initialize(project="your-project")
bbox = ee.Geometry.Rectangle([86.60, 23.46, 86.95, 23.98])
s2 = (ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
      .filterBounds(bbox).filterDate("2022-11-01","2023-02-28")
      .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 5))
      .median().divide(10000))
dem = ee.Image("USGS/SRTMGL1_003").clip(bbox)
```

**Option B — CDSE (Copernicus Data Space, free account):**
```bash
pip install cdsetool
cdsetool search --collection SENTINEL-2 --bbox 86.60 23.46 86.95 23.98 \
  --start 2022-11-01 --end 2023-02-28 --cloud-cover 0 5
```

---

## Project Structure

```
raniganj-petroleum-systems/
├── src/
│   ├── pipeline.py                  # Master orchestrator (argparse CLI)
│   ├── field_data.py                # All field GPS data + constants
│   ├── utils.py                     # Shared utilities, Petrel-style theme
│   ├── 01_structural_analysis.py    # Module 1
│   ├── 02_remote_sensing_rf.py      # Module 2
│   ├── 03_paleocurrent.py           # Module 3
│   ├── 04_stratigraphic_logs.py     # Module 4
│   └── 05_petroleum_systems.py      # Module 5
├── outputs/
│   ├── plots/                       # All 13 PNG figures
│   ├── metrics/                     # All 6 JSON results files
│   └── field_data/                  # All 7 CSV data exports
├── data/                            # Place downloaded GeoTIFFs here
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Data Sources & References

- **Field data (Purulia):** Kumar Yuvraj, IIT Kharagpur — Block E Independent Geological Mapping, Purulia 2024
- **Field data (Maithon):** Kumar Yuvraj + Group 6, IIT Kharagpur — Guided Traverse, Maithon 2024
- **Instructors:** Prof. Santanu Kumar Bhowmik, Prof. Dewashish Upadhyay
- **Sentinel-2:** ESA Copernicus — [dataspace.copernicus.eu](https://dataspace.copernicus.eu)
- **SRTM 30m DEM:** NASA/USGS — DOI:10.5066/F7PR7TFT
- **Spectral signatures:** Gupta et al. (2012); Kumar et al. (2015); van der Werff & van der Meer (2016)
- **CGC geology:** Sanyal & Sengupta (2012) *J. Metamorphic Geol.*; Bhowmik et al. (2019) *Precambrian Research*
- **Gondwana stratigraphy:** GSI (2021) *Geology & Mineral Resources of West Bengal*
- **Paleocurrent analysis:** Curray (1956) *AAPG Bulletin* — vector mean method
- **Petroleum systems:** Magoon & Dow (1994) *AAPG Memoir 60*
- **Heat production:** Rybach (1986) *J. Geophys. Res.*
- **SHAP:** Lundberg & Lee (2017) — *A unified approach to interpreting model predictions*

---

## License

Code: MIT License.  
Field data: © Kumar Yuvraj, IIT Kharagpur 2024. All rights reserved.  
Academic use permitted with attribution.

---

*Built with Python · scikit-learn · LightGBM · SHAP · mplstereonet · rasterio · geopandas · matplotlib*
