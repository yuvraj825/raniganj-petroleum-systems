"""
================================================================================
field_data.py — Master Field Data Repository
================================================================================
Field observations by:
  Kumar Yuvraj, IIT Kharagpur — Purulia Block E Mapping 2024
  Kumar Yuvraj + Group 6 (Aditya Ghandge, Tanishq Gharat, Neel Kotkar, Sunil Bishnoi,
           Kavyan Shah, Dhruv Prajapat) — Maithon Fieldwork 2024
================================================================================
"""

# ─────────────────────────────────────────────────────────────────────────────
# PURULIA CGC BASEMENT  (Kumar Yuvraj, Block E Mapping 2024)
# ─────────────────────────────────────────────────────────────────────────────
PURULIA_DATA = {
    "Loc1":   dict(lat=23.5314, lon=86.8741, rock="Garnetiferous Granitic Gneiss",
                   strike=280, dip=46, dip_dir="N10E", campaign="Purulia_BlockE"),
    "Loc2":   dict(lat=23.5313, lon=86.8746, rock="Enderbite",
                   strike=285, dip=48, dip_dir="N15E", campaign="Purulia_BlockE"),
    "Loc3":   dict(lat=23.5331, lon=86.8849, rock="Enderbite",
                   strike=280, dip=46, dip_dir="N10E", campaign="Purulia_BlockE"),
    "Loc4":   dict(lat=23.5331, lon=86.8849, rock="Garnetiferous Granitic Gneiss",
                   strike=250, dip=70, dip_dir="N20W", campaign="Purulia_BlockE"),
    "Loc5":   dict(lat=23.5358, lon=86.8839, rock="Enderbite",
                   strike=280, dip=52, dip_dir="N10E", campaign="Purulia_BlockE"),
    "Loc6":   dict(lat=23.5335, lon=86.8856, rock="Garnetiferous Granitic Gneiss",
                   strike=250, dip=66, dip_dir="N20W", campaign="Purulia_BlockE"),
    "Loc7":   dict(lat=23.5316, lon=86.8744, rock="Enderbite",
                   strike=260, dip=50, dip_dir="N10W", campaign="Purulia_BlockE"),
    "Loc8":   dict(lat=23.5341, lon=86.8764, rock="Enderbite",
                   strike=280, dip=52, dip_dir="N10E", campaign="Purulia_BlockE"),
    "Loc9":   dict(lat=23.5336, lon=86.8768, rock="Garnetiferous Granitic Gneiss",
                   strike=270, dip=46, dip_dir="N",    campaign="Purulia_BlockE"),
    "Loc10":  dict(lat=23.5352, lon=86.8786, rock="Garnetiferous Granitic Gneiss",
                   strike=270, dip=50, dip_dir="N",    campaign="Purulia_BlockE"),
    "Loc11":  dict(lat=23.5428, lon=86.8750, rock="Garnetiferous Granitic Gneiss",
                   strike=272, dip=46, dip_dir="N2E",  campaign="Purulia_BlockE"),
    "Loc12":  dict(lat=23.5425, lon=86.8764, rock="Garnetiferous Granitic Gneiss",
                   strike=250, dip=30, dip_dir="N20W", campaign="Purulia_BlockE"),
    "Loc13":  dict(lat=23.5622, lon=86.8786, rock="Garnetiferous Granitic Gneiss",
                   strike=280, dip=30, dip_dir="N10E", campaign="Purulia_BlockE"),
    "Loc14T": dict(lat=23.5494, lon=86.8758, rock="Charnockite",
                   strike=238, dip=35, dip_dir="N",    campaign="Purulia_BlockE"),
    "Loc14F": dict(lat=23.5347, lon=86.8847, rock="Gabbro / Mafic Granulite",
                   strike=342, dip=32, dip_dir="N",    campaign="Purulia_BlockE"),
    "Loc17":  dict(lat=23.5453, lon=86.8778, rock="Garnetiferous Granitic Gneiss",
                   strike=90,  dip=70, dip_dir="N",    campaign="Purulia_BlockE"),
    "Loc18":  dict(lat=23.5508, lon=86.8775, rock="Garnetiferous Granitic Gneiss",
                   strike=90,  dip=44, dip_dir="N",    campaign="Purulia_BlockE"),
    "Loc20I": dict(lat=23.5440, lon=86.8768, rock="Garnetiferous Granitic Gneiss",
                   strike=150, dip=40, dip_dir="N60E", campaign="Purulia_BlockE"),
    "Loc20II":dict(lat=23.5441, lon=86.8769, rock="Garnetiferous Granitic Gneiss",
                   strike=130, dip=65, dip_dir="N40E", campaign="Purulia_BlockE"),
    "Loc21A": dict(lat=23.5361, lon=86.8694, rock="Enderbite",
                   strike=90,  dip=0,  dip_dir="N",    campaign="Purulia_BlockE"),
    "Loc21B": dict(lat=23.5361, lon=86.8694, rock="Garnetiferous Granitic Gneiss",
                   strike=90,  dip=33, dip_dir="N",    campaign="Purulia_BlockE"),
    "Loc22A": dict(lat=23.5469, lon=86.8739, rock="Garnetiferous Granitic Gneiss",
                   strike=90,  dip=30, dip_dir="N",    campaign="Purulia_BlockE"),
    "Loc22B": dict(lat=23.5361, lon=86.8694, rock="Enderbite",
                   strike=90,  dip=0,  dip_dir="E",    campaign="Purulia_BlockE"),
    "Loc23A": dict(lat=23.5475, lon=86.8711, rock="Enderbite",
                   strike=315, dip=0,  dip_dir="N",    campaign="Purulia_BlockE"),
    "G_Mig1": dict(lat=23.5207, lon=86.8260, rock="Migmatite / Leucosome",
                   strike=85,  dip=30, dip_dir="N",    campaign="Purulia_BlockE"),
    "G_Mig2": dict(lat=23.5239, lon=86.8257, rock="Migmatite / Leucosome",
                   strike=95,  dip=48, dip_dir="N",    campaign="Purulia_BlockE"),
    "G_Ano":  dict(lat=23.4561, lon=86.8944, rock="Gabbro / Mafic Granulite",
                   strike=80,  dip=35, dip_dir="N",    campaign="Purulia_BlockE"),
    "G_Cha":  dict(lat=23.5444, lon=86.9111, rock="Charnockite",
                   strike=238, dip=35, dip_dir="N",    campaign="Purulia_BlockE"),
    "G_Nep":  dict(lat=23.5504, lon=86.8014, rock="Nepheline Syenite / Syenite",
                   strike=100, dip=40, dip_dir="N",    campaign="Purulia_BlockE"),
    "Hasdima":dict(lat=23.5311, lon=86.8744, rock="Mylonite / Shear Zone",
                   strike=80,  dip=65, dip_dir="N",    campaign="Purulia_BlockE"),
}

# ─────────────────────────────────────────────────────────────────────────────
# MAITHON SEDIMENTARY BASIN  (Group 6, Maithon Fieldwork 2024)
# ─────────────────────────────────────────────────────────────────────────────
MAITHON_DATA = {
    "Maithon_Dam":    dict(lat=23.7851, lon=86.8119, rock="Gabbro / Mafic Granulite",
                           strike=75,  dip=50, dip_dir="NW", campaign="Maithon"),
    "Barakar_River":  dict(lat=23.7794, lon=86.8236, rock="Talchir Formation",
                           strike=135, dip=5,  dip_dir="W",  campaign="Maithon"),
    "Tiluri_Hill":    dict(lat=23.5537, lon=86.9121, rock="Garnetiferous Granitic Gneiss",
                           strike=120, dip=30, dip_dir="NW", campaign="Maithon"),
    "Tiluri_Saltora": dict(lat=23.5463, lon=86.9185, rock="Mylonite / Shear Zone",
                           strike=80,  dip=55, dip_dir="N",  campaign="Maithon"),
    "Saltora_Ano":    dict(lat=23.5117, lon=86.9643, rock="Gabbro / Mafic Granulite",
                           strike=80,  dip=30, dip_dir="N",  campaign="Maithon"),
    "Saltora_Gran":   dict(lat=23.5117, lon=86.9643, rock="Charnockite",
                           strike=90,  dip=35, dip_dir="N",  campaign="Maithon"),
    "Purulia_Pegm":   dict(lat=23.5932, lon=86.7500, rock="Garnetiferous Granitic Gneiss",
                           strike=90,  dip=20, dip_dir="N",  campaign="Maithon"),
    "Joychandi":      dict(lat=23.5235, lon=86.7685, rock="Nepheline Syenite / Syenite",
                           strike=90,  dip=25, dip_dir="N",  campaign="Maithon"),
    "Mafic_Gran":     dict(lat=23.5168, lon=86.6214, rock="Gabbro / Mafic Granulite",
                           strike=90,  dip=30, dip_dir="N",  campaign="Maithon"),
    "Kellai_Hills":   dict(lat=23.8585, lon=86.8493, rock="Gabbro / Mafic Granulite",
                           strike=40,  dip=45, dip_dir="N",  campaign="Maithon"),
    "Loc2_Gabbro":    dict(lat=23.9060, lon=86.8414, rock="Gabbro / Mafic Granulite",
                           strike=40,  dip=40, dip_dir="N",  campaign="Maithon"),
    "Loc5_GneissGab": dict(lat=23.9669, lon=86.8228, rock="Gabbro / Mafic Granulite",
                           strike=320, dip=40, dip_dir="N",  campaign="Maithon"),
    "Loc6_CoFold":    dict(lat=23.9745, lon=86.8325, rock="Gabbro / Mafic Granulite",
                           strike=340, dip=30, dip_dir="SW", campaign="Maithon"),
    "Ramnagar_Coal":  dict(lat=23.7555, lon=86.8364, rock="Barakar Formation",
                           strike=90,  dip=5,  dip_dir="N",  campaign="Maithon"),
    "Shunuri_Panch":  dict(lat=23.6397, lon=86.8747, rock="Panchet / Suprapanchet",
                           strike=90,  dip=8,  dip_dir="N",  campaign="Maithon"),
    "Shunuri_Barak":  dict(lat=23.6400, lon=86.8750, rock="Barakar Formation",
                           strike=90,  dip=5,  dip_dir="N",  campaign="Maithon"),
}

ALL_FIELD_DATA = {**PURULIA_DATA, **MAITHON_DATA}

# ─────────────────────────────────────────────────────────────────────────────
# LITHOLOGICAL CLASSES
# ─────────────────────────────────────────────────────────────────────────────
ALL_CLASSES = [
    "Garnetiferous Granitic Gneiss", "Enderbite", "Charnockite",
    "Gabbro / Mafic Granulite",      "Nepheline Syenite / Syenite",
    "Mylonite / Shear Zone",         "Talchir Formation",
    "Barakar Formation",             "Barren Measures / Raniganj",
    "Panchet / Suprapanchet",        "Alluvium",
]
CLASS_COLORS = [
    "#C9A84C", "#4A90D9", "#3D9970",
    "#6C3483",             "#C39BD3",
    "#C0392B",             "#85929E",
    "#1C2833",             "#717D7E",
    "#E59866",             "#AED6F1",
]

# ─────────────────────────────────────────────────────────────────────────────
# SPECTRAL SIGNATURES (Sentinel-2 SR, normalised reflectance)
# Sources: Gupta et al. 2012, Kumar et al. 2015
# ─────────────────────────────────────────────────────────────────────────────
SPECTRAL_SIGS = {
    "Garnetiferous Granitic Gneiss": {"B2":0.065,"B3":0.082,"B4":0.092,"B8":0.132,"B11":0.155,"B12":0.148,"elev":190,"slope":8},
    "Enderbite":                     {"B2":0.058,"B3":0.075,"B4":0.085,"B8":0.128,"B11":0.148,"B12":0.140,"elev":185,"slope":10},
    "Charnockite":                   {"B2":0.055,"B3":0.072,"B4":0.082,"B8":0.126,"B11":0.145,"B12":0.138,"elev":200,"slope":12},
    "Gabbro / Mafic Granulite":      {"B2":0.048,"B3":0.060,"B4":0.070,"B8":0.108,"B11":0.175,"B12":0.165,"elev":175,"slope":15},
    "Nepheline Syenite / Syenite":   {"B2":0.080,"B3":0.100,"B4":0.115,"B8":0.152,"B11":0.130,"B12":0.122,"elev":210,"slope":20},
    "Mylonite / Shear Zone":         {"B2":0.060,"B3":0.078,"B4":0.088,"B8":0.128,"B11":0.168,"B12":0.160,"elev":188,"slope":18},
    "Talchir Formation":             {"B2":0.088,"B3":0.105,"B4":0.115,"B8":0.138,"B11":0.200,"B12":0.190,"elev":100,"slope":3},
    "Barakar Formation":             {"B2":0.045,"B3":0.055,"B4":0.060,"B8":0.090,"B11":0.120,"B12":0.115,"elev":105,"slope":4},
    "Barren Measures / Raniganj":    {"B2":0.075,"B3":0.092,"B4":0.102,"B8":0.125,"B11":0.160,"B12":0.152,"elev":108,"slope":5},
    "Panchet / Suprapanchet":        {"B2":0.092,"B3":0.112,"B4":0.125,"B8":0.148,"B11":0.178,"B12":0.168,"elev":112,"slope":4},
    "Alluvium":                      {"B2":0.110,"B3":0.135,"B4":0.150,"B8":0.165,"B11":0.155,"B12":0.145,"elev":95,"slope":2},
}

# ─────────────────────────────────────────────────────────────────────────────
# GONDWANA STRATIGRAPHY
# ─────────────────────────────────────────────────────────────────────────────
GONDWANA_STRATIGRAPHY = [
    {"Formation":"Suprapanchet",     "Age_Ma_top":190,"Age_Ma_base":220,
     "Lithology":"Conglomerate, red/green sandstone, desiccation cracks",
     "Env":"Post-Gondwana fluvial/lacustrine","Petroleum":"Unconformity marker"},
    {"Formation":"Panchet",          "Age_Ma_top":220,"Age_Ma_base":240,
     "Lithology":"Red/green sandstone, siltstone, mudstone, cross-bedding, slumping",
     "Env":"Fluvial, drier climate","Petroleum":"Reservoir sandstone, cap rock"},
    {"Formation":"Raniganj",         "Age_Ma_top":240,"Age_Ma_base":250,
     "Lithology":"Coal seams, sandstone, shale",
     "Env":"Fluvial/deltaic","Petroleum":"Secondary CBM reservoir"},
    {"Formation":"Barren Measures",  "Age_Ma_top":250,"Age_Ma_base":260,
     "Lithology":"Sandstone, shale, no coal",
     "Env":"Lacustrine/floodplain","Petroleum":"Interbedded seal"},
    {"Formation":"Barakar",          "Age_Ma_top":260,"Age_Ma_base":280,
     "Lithology":"Coal seams, sandstone, shale, flaser laminations",
     "Env":"Braided fluvial/swamp","Petroleum":"Primary CBM reservoir + source"},
    {"Formation":"Talchir",          "Age_Ma_top":280,"Age_Ma_base":290,
     "Lithology":"Tillite, boulder beds, dropstones, varved shale",
     "Env":"Glacial/proglacial","Petroleum":"Regional seal, unconformity base"},
]

# ─────────────────────────────────────────────────────────────────────────────
# LITHOLOGS
# ─────────────────────────────────────────────────────────────────────────────
LITHOLOG_RAMNAGAR = [
    {"depth_m":0.0,  "lithology":"Sandstone",          "grain_size":"coarse","structure":"River channel facies (top)"},
    {"depth_m":1.5,  "lithology":"Sandstone",          "grain_size":"medium","structure":"Transitional beds"},
    {"depth_m":3.0,  "lithology":"Shale",              "grain_size":"fine",  "structure":"Overbank silt"},
    {"depth_m":4.5,  "lithology":"Carbonaceous shale", "grain_size":"fine",  "structure":"Flaser laminations"},
    {"depth_m":6.0,  "lithology":"Coal",               "grain_size":"none",  "structure":"Barakar coal seam (Duburdi)"},
    {"depth_m":8.0,  "lithology":"Carbonaceous shale", "grain_size":"fine",  "structure":"Above coal seam"},
    {"depth_m":9.0,  "lithology":"Shale",              "grain_size":"fine",  "structure":"Alternating sand/shale"},
    {"depth_m":10.5, "lithology":"Sandstone",          "grain_size":"medium","structure":"Trough cross-bedding (thick)"},
    {"depth_m":12.0, "lithology":"Sandstone",          "grain_size":"fine",  "structure":"Trough cross-bedding (thin)"},
    {"depth_m":13.5, "lithology":"Sandstone",          "grain_size":"medium","structure":"Tabular cross-bedding"},
    {"depth_m":15.0, "lithology":"Siltstone",          "grain_size":"fine",  "structure":"PCD structures"},
    {"depth_m":16.5, "lithology":"Sandstone",          "grain_size":"medium","structure":"Trough cross-bedding (base)"},
    {"depth_m":18.0, "lithology":"Siltstone",          "grain_size":"fine",  "structure":"PCD structures at base"},
]

LITHOLOG_SHUNURI = [
    {"depth_m":0.0,  "lithology":"Sandstone", "grain_size":"coarse","structure":"PCD structures (top)"},
    {"depth_m":1.5,  "lithology":"Siltstone", "grain_size":"fine",  "structure":"Small scale slump structures"},
    {"depth_m":3.0,  "lithology":"Siltstone", "grain_size":"fine",  "structure":"Shale/silt"},
    {"depth_m":4.5,  "lithology":"Sandstone", "grain_size":"coarse","structure":"Shale pebbles 1.5m"},
    {"depth_m":7.5,  "lithology":"Sandstone", "grain_size":"medium","structure":"Sand"},
    {"depth_m":9.0,  "lithology":"Siltstone", "grain_size":"fine",  "structure":"Silt"},
    {"depth_m":10.5, "lithology":"Mudstone",  "grain_size":"clay",  "structure":"Clay (base)"},
]

LITHOLOG_DUBURDI = [
    {"depth_m":0.0,  "lithology":"Sandstone",          "grain_size":"coarse","structure":"River channel (top)"},
    {"depth_m":2.0,  "lithology":"Siltstone",          "grain_size":"fine",  "structure":"Transitional beds"},
    {"depth_m":3.5,  "lithology":"Shale",              "grain_size":"fine",  "structure":"Overbank"},
    {"depth_m":5.0,  "lithology":"Carbonaceous shale", "grain_size":"fine",  "structure":"Pre-coal carbonaceous"},
    {"depth_m":6.5,  "lithology":"Coal",               "grain_size":"none",  "structure":"Duburdi Coal Seam (3m)"},
    {"depth_m":9.5,  "lithology":"Carbonaceous shale", "grain_size":"fine",  "structure":"Post-coal shale"},
    {"depth_m":10.5, "lithology":"Shale",              "grain_size":"fine",  "structure":"Shale cap"},
]

# ─────────────────────────────────────────────────────────────────────────────
# PALEOCURRENT DATA  (Shunuri Village, Panchet Fm cross-bedding foresets)
# ─────────────────────────────────────────────────────────────────────────────
PALEOCURRENT_RAW = [
    "S40W","S24W","S6W","N27E","S78W",
    "S42W","S72W","S78W","S42W","S10W",
]

# ─────────────────────────────────────────────────────────────────────────────
# PETROPHYSICAL / GEOCHEMICAL CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────
GR_PROXY = {
    "Coal":20,"Shale":120,"Carbonaceous shale":100,
    "Sandstone":30,"Siltstone":70,"Conglomerate":20,"Mudstone":110,
}

# Radiogenic heat production (μW/m³) — Rybach 1986
HEAT_PRODUCTION = {
    "Garnetiferous Granitic Gneiss":2.5,
    "Enderbite":2.0, "Charnockite":3.0,
    "Gabbro / Mafic Granulite":0.5,
    "Nepheline Syenite / Syenite":3.8,
    "Mylonite / Shear Zone":2.0,
    "Migmatite / Leucosome":3.2,
}

# Vitrinite reflectance proxy (Ro %) thresholds
# Gas generation window: Ro > 1.3%  |  Threshold for dry gas: Ro > 2.0%
# Based on Basin modelling: depth ~3.5-4 km, geothermal gradient ~35°C/km
MATURITY_THRESHOLDS = {
    "immature":   0.5,   # Ro < 0.5%
    "early_oil":  0.7,   # 0.5 - 0.7%
    "main_oil":   1.0,   # 0.7 - 1.0%
    "wet_gas":    1.3,   # 1.0 - 1.3%
    "dry_gas":    2.0,   # >1.3% (CBM / shale gas range)
    "estimated_barakar_ro": 1.8,  # estimated from burial history
}
