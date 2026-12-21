# -*- coding: utf-8 -*-
"""Shared English terminology and number formatting for the English tables and figures
(follows ../THUAT_NGU_EN.md). Imported by every *_en.py script so tables and figures read alike."""

# ---- number formatting: decimal point, LaTeX minus in tables
def so(v, d=2):
    return f"{v:.{d}f}".replace("-", "$-$")


LT001 = "$<$0.001"          # p-value below 0.001
SEP = ", "                  # separator inside intervals [a, b]

# ---- shapes of confidence sets
EMPTY = "empty"
ENTIRE = "entire line"
TWO_HALF = "two half-lines"
NONCONVEX = "non-convex"

# ---- control / density columns
YES, NO = "Yes", "No"
CTRL = {"none": "None", "density": "Density", "physical": "Physical", "physical_density": "Physical + density"}
MIN_J = "minimum-$J$ point"

# ---- variance estimators
VAR = {"dong": "Homoskedastic", "vung": "Heteroskedasticity-robust", "hac25": "HAC 25 km", "hac50": "HAC 50 km",
       "hac100": "\\textbf{HAC 100 km}"}

# ---- wind-oriented weight matrices
WIND = {"co_so": "Baseline (6 neighbors)", "xuoi": "Downwind", "nguoc": "Upwind", "doi_xung": "Symmetric"}
AS_LEFT = "as left column"

# ---- robustness variants (table rows); figure labels use the same wording in plain text
VARIANT = {"knn4": "4 neighbors", "knn8": "8 neighbors", "knn10": "10 neighbors", "ke": "Contiguity matrix",
           "kd50": "Inverse distance, 50 km", "K3": "$K=3$", "K5": "$K=5$",
           "y_kho": "NO$_2$, dry season", "y_mua": "NO$_2$, rainy season",
           "y_L3": "Level-3 NO$_2$, area-weighted", "y_cu": "Level-3 NO$_2$, assigned by cell centroid",
           "ht708": "708 districts (Example~\\ref{ex:full} + \\eqref{eq:ht})", "che": "Night lights with point-source mask",
           "ngoai": "External instruments: elevation, ruggedness", "hai_ho": "Two instrument families",
           "gop": "Merged units (districts smaller than 119 km$^2$)"}
VARIANT_FIG = dict(VARIANT, co_ban="Baseline (6 neighbors)", K3="K = 3", K5="K = 5", ht708="708 districts",
                   gop="Merged units (districts < 119 km$^2$)")

# ---- simulation design prefixes (TC = fixed proportion, NH = rare labels)
FP, RL = "FP", "RL"
