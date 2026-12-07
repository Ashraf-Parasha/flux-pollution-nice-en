"""Step 4: future traffic flows and their consequences for pollution in 2030, and the Overture figure.

Combines the trend forecast (series.py), the traffic share (lockdown and PDE) and the gains of the
optimisation (pde_optim.py). Assumptions are written out explicitly below.
"""
import json

import matplotlib
import numpy as np
import pandas as pd
import shapely

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

r = json.load(open("results.json"))
S, E = r["series"], r["pde_optimisation"]
D, RD = "data", "report/data"

# ---------- flows: TMJA counts on the A8 at Nice ----------
t = pd.read_csv(f"{D}/tmja_nice.csv")
a8 = t[(t.road == "A0008") & t.prD.isin([186, 190, 200])]
tab = a8.pivot_table(index="prD", columns="file_year", values="TMJA")
hgv = a8.pivot_table(index="prD", columns="file_year", values="ratio_PL")
growth = float((tab[2024] / tab[2023]).mean() - 1)  # two years measured outside lockdowns
flows = {"tmja_2024": {str(k): float(v) for k, v in tab[2024].items()},
         "hgv_ratio_2024": {str(k): float(v) for k, v in hgv[2024].items()},
         "growth_2023_2024": growth}
year = np.arange(2024, 2031)
vol = (1 + growth) ** (year - 2024)
no2_obs = S["forecast"]["observed_annual"]
slope = S["forecast"]["slope_per_year"]
factor = (1 + slope) / (1 + growth) - 1  # implied decline in emissions per vehicle
flows["emission_factor_per_vehicle_per_year"] = factor
flows["volume_2030_vs_2024"] = float(vol[-1] - 1)

# ---------- 2030 scenarios ----------
base = S["forecast"]["annual"]["2030"][0]
s_min = -S["lockdown"]["no2_P"]["effect"]          # minimum traffic share in NO2 (lockdown)
phi = E["optimisation"]["phi"]
scen = {
    "trend": 0.0,
    "modal_shift_10pc_cars": 0.10 * (1 - phi),  # -10% cars: -7% of traffic emissions
    "clean_freight_half": 0.5 * phi,             # half of deliveries electric or CNG
}
scen["combined"] = 1 - (1 - scen["modal_shift_10pc_cars"]) * (1 - scen["clean_freight_half"])
out = {}
for k, emission_cut in scen.items():
    v = base * (1 - s_min * emission_cut)
    out[k] = {"emission_cut": emission_cut, "no2_2030": v, "vs_who_10": v - 10}
gain_p = E["optimisation"]["promenade"]["extended_5_22"]["exposure_gain"]
gain_s = E["optimisation"]["street"]["extended_5_22"]["exposure_gain"]
r["scenarios_2030"] = {"min_traffic_share": s_min, "trend_no2": base, "flows": flows, "scenarios": out,
                       "delivery_exposure_gain": {"promenade": gain_p, "street": gain_s}}
pd.DataFrame({"year": year, "volume": 100 * vol,
              "no2": [no2_obs.get(str(a), np.nan) if a <= 2026 else S["forecast"]["annual"][str(a)][0] for a in year]}
             ).to_csv(f"{RD}/flux_no2.dat", sep=" ", index=False, float_format="%.4g")
json.dump(r, open("results.json", "w"), indent=1, ensure_ascii=False)
print(json.dumps(r["scenarios_2030"], indent=1, ensure_ascii=False))

# ---------- figure: activities and roads of Nice (Overture) ----------
places = pd.read_csv(f"{D}/overture_places_nice.csv")
roads = pd.read_csv(f"{D}/overture_roads_nice.csv")
fig, ax = plt.subplots(figsize=(7.2, 5.4), dpi=200)
styles = {"motorway": ("#9C3D6B", 1.6), "trunk": ("#9C3D6B", 1.3), "primary": ("#D9822B", 1.0),
          "secondary": ("#D9822B", 0.6), "tertiary": ("#7A808C", 0.4)}
for cl, (c, w) in styles.items():
    g = shapely.from_wkt(roads.loc[roads["class"] == cl, "wkt"].values)
    for line in g:
        xy = np.asarray(line.coords)
        ax.plot(xy[:, 0], xy[:, 1], color=c, lw=w, alpha=0.9, zorder=2)
dl = places[places.category.isin(["food_and_drink", "shopping", "lodging"]) & (places.confidence >= 0.5)]
hb = ax.hexbin(dl.lon, dl.lat, gridsize=55, cmap="Blues", mincnt=3, bins="log", zorder=1, linewidths=0)
cb = fig.colorbar(hb, ax=ax, shrink=0.75, pad=0.02)
cb.set_label("Shops, restaurants and hotels per hexagon", fontsize=8)
cb.ax.tick_params(labelsize=7)
for name, (lo, la), txt in [("Promenade station", (7.2421, 43.6893), (7.252, 43.672)),
                            ("Arson station", (7.2863, 43.7021), (7.295, 43.725))]:
    ax.plot(lo, la, "o", color="#2E8B6E", mec="white", ms=6, zorder=4)
    ax.annotate(name, (lo, la), txt, fontsize=7, zorder=5, arrowprops=dict(arrowstyle="-", lw=0.6),
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))
ax.set_xlim(7.19, 7.32)
ax.set_ylim(43.655, 43.76)
ax.set_aspect(1 / np.cos(np.radians(43.7)))
ax.tick_params(labelsize=7)
ax.set_xlabel("Longitude", fontsize=8)
ax.set_ylabel("Latitude", fontsize=8)
ax.legend([Line2D([], [], color="#9C3D6B", lw=1.6), Line2D([], [], color="#D9822B", lw=1.0),
           Line2D([], [], color="#7A808C", lw=0.6), Line2D([], [], marker="o", color="#2E8B6E", lw=0)],
          ["A8 motorway and expressways", "Primary and secondary roads", "Tertiary roads",
           "AtmoSud monitoring stations"], fontsize=7, loc="lower right", framealpha=0.95)
fig.tight_layout()
fig.savefig("figures/activity_map.pdf")
fig.savefig("figures/activity_map.png")
print("figure saved")
