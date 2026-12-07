"""Step 3: advection-diffusion PDE, inverse problem and optimisation of deliveries.

Cross-section perpendicular to the Promenade des Anglais, from the sea (x < 0) to the city (x > 0):
    dc/dt + u(t) dc/dx = K(t) d2c/dx2 - c/tau + q(t) 1_road(x) / (W h(t))
u: sea -> land wind (breeze), h: boundary-layer height (GFS), q: traffic emissions.
Implicit Euler scheme (centred diffusion, upwind advection): stable and positive whatever the
time step; periodic regime of an average day.
The equation is linear in q: we compute the response to one hour of unit emission (discrete
Green's function), then
  - inverse problem: hourly profile q >= 0 that reproduces the measured NO2 (smoothed
    non-negative least squares);
  - optimisation: linear programme that shifts deliveries between time slots to minimise the
    exposure of residents, under volume, capacity and opening-hour constraints.
"""
import json
import os

import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline
from scipy.linalg import solve_banded
from scipy.optimize import linprog, nnls

D, R = "data", "report/data"
res = {}


def dat(name, df, **kw):
    df.to_csv(os.path.join(R, name), sep=" ", na_rep="nan", float_format="%.6g", **kw)


# ---------- physical parameters ----------
dx, L = 5.0, 1000.0
x = np.arange(-L, 2 * L + dx / 2, dx)   # from 1 km out at sea to 2 km inland
N = len(x)
W = 40.0                        # width of the carriageway and pavements (m)
road = (x >= 0) & (x < W)
i_station = np.argmin(abs(x - 20))  # station at the kerbside
CONFIGS = {  # band where the exposed people live
    "promenade": (x >= W) & (x <= 500),                            # sea on one side, city on the other
    "street": ((x >= W) & (x <= W + 300)) | ((x < 0) & (x >= -300)),  # inner street lined on both sides
}
tau = 2 * 3600.0                # apparent lifetime (vertical exchange, chemistry)
K0, KMIN = 30.0, 10.0           # mean horizontal diffusivity and floor (m2/s)
dt = 10.0

cy = pd.read_csv(f"{D}/weather_gfs_cycle.csv")
cy["h_loc"] = (cy.hour_utc + 1) % 24          # winter local time (approximation)
mean = cy.groupby("h_loc")[["v", "hcl"]].mean()
res["gfs_cycle"] = {"n": int(len(cy)), **{f"v_{h:02d}h": float(mean.v[h]) for h in mean.index},
                    **{f"hcl_{h:02d}h": float(mean.hcl[h]) for h in mean.index}}
hh_ = np.r_[mean.index.values, mean.index.values[0] + 24]
sp_u = CubicSpline(hh_, np.r_[mean.v.values, mean.v.values[0]], bc_type="periodic")
sp_h = CubicSpline(hh_, np.r_[mean.hcl.values, mean.hcl.values[0]], bc_type="periodic")
HMEAN = mean.hcl.mean()


def forcing(t_h):
    t = (np.asarray(t_h) - hh_[0]) % 24 + hh_[0]
    u = sp_u(t)                                   # m/s, > 0: from the sea towards the city
    h = np.maximum(sp_h(t), 50.0)                 # m
    K = np.maximum(K0 * h / HMEAN, KMIN)
    return u, h, K


th = np.arange(24) + 0.5
U, Hc, Kc = forcing(th)
dat("forcing.dat", pd.DataFrame({"h": th, "u": U, "hcl": Hc, "K": Kc}), index=False)
res["forcing"] = {"u_min": float(U.min()), "u_max": float(U.max()), "h_min": float(Hc.min()), "h_max": float(Hc.max()),
                  "morning_switch_hour": float(th[np.argmax(U > 0)]), "evening_switch_hour": float(th[12 + np.argmax(U[12:] < 0)])}


def green(days=2):
    """Response to 24 unit hourly sources (1 mg/m/s), solved together (24 right-hand sides).
    Returns G[h, j] at the station (µg/m3) and the hourly mean field GX[j, h, x]."""
    c = np.zeros((N, 24))
    steps = int(3600 / dt)
    GX = np.zeros((24, 24, N))
    src = road[:, None] * 1e-3 * 1e6  # 1 mg/m/s; concentrations in µg/m3
    for j in range(days):
        for hh in range(24):
            for k in range(steps):
                u, h, K = forcing(hh + (k + 0.5) / steps)
                a, nu, r = K * dt / dx**2, u * dt / dx, dt / tau
                # implicit Euler, centred diffusion, upwind advection: M-matrix (positive)
                rhs = c.copy()
                rhs[:, hh] += dt * src[:, 0] / (W * h)
                ab = np.empty((3, N))
                ab[1] = 1 + 2 * a + r + abs(nu)
                ab[0] = -a - max(-nu, 0.0)   # coefficient of c[i+1]
                ab[2] = -a - max(nu, 0.0)    # coefficient of c[i-1]
                ab[1, 0] = ab[1, -1] = 1.0
                ab[0, 1] = ab[2, -2] = 0.0
                rhs[0] = rhs[-1] = 0.0  # Dirichlet: the background is added separately
                c = solve_banded((1, 1), ab, rhs)
                if j == days - 1:
                    GX[:, hh, :] += c.T / steps
    return GX[:, :, i_station].T, GX


res["scheme"] = {"dx_m": dx, "dt_s": dt, "peclet_max": float(abs(U).max() * dx / Kc.min()),
                 "courant_max": float(abs(U).max() * dt / dx), "diffusion_max": float(Kc.max() * dt / dx**2),
                 "numerical_diffusion_max": float(abs(U).max() * dx / 2)}
G, GX = green()
np.save("tables/green.npy", G)

# Check: analytical solution of a continuous source with no wind
# (steady state of pure diffusion with decay: c ~ exp(-|x|/sqrt(K tau)))
lk = np.sqrt(K0 * tau)
res["scheme"]["decay_length_m"] = float(lk)

# ---------- inverse problem ----------
prof = pd.read_csv(f"{R}/hourly_profile.dat", sep=" ", index_col=0)
obs = prof["week"].values  # mean weekday NO2 at the Promenade, by local hour
Dm = np.eye(24) - np.roll(np.eye(24), 1, axis=1)  # (cyclic) differences to smooth q


def invert(G, lam):
    Aug = np.vstack([np.hstack([G, np.ones((24, 1))]), np.hstack([lam * Dm * G.mean(), np.zeros((24, 1))])])
    sol, _ = nnls(Aug, np.concatenate([obs, np.zeros(24)]))
    return sol[:24], sol[24]


curve = []
for lam in (0.1, 0.3, 1, 3, 10, 30):
    qq, ff = invert(G, lam)
    f_ = G @ qq + ff
    curve.append({"lam": lam, "r2": float(1 - np.sum((f_ - obs) ** 2) / np.sum((obs - obs.mean()) ** 2)),
                  "roughness": float(np.sum((Dm @ qq) ** 2) / np.sum(qq ** 2))})
res["L_curve"] = curve
lam = 10.0  # elbow of the L-curve: a slight misfit in exchange for a smooth profile
q, background = invert(G, lam)
fit = G @ q + background
res["inverse"] = {"lambda": lam, "background": float(background), "rmse": float(np.sqrt(np.mean((fit - obs) ** 2))),
                  "r2": float(1 - np.sum((fit - obs) ** 2) / np.sum((obs - obs.mean()) ** 2)),
                  "traffic_share_station": float((G @ q).mean() / obs.mean()),
                  "q_mg_m_s": [float(v) for v in q], "q_peak_h": int(np.argmax(q)),
                  "q_day_over_night": float(q[7:20].mean() / np.r_[q[:5], q[22:]].mean())}
dat("inverse.dat", pd.DataFrame({"h": np.arange(24), "obs": obs, "fit": fit, "q": q / q.max()}), index=False)
field = np.einsum("j,jhx->hx", q, GX)
dat("cross_section.dat", pd.DataFrame({"x": x, "h04": field[4] + background, "h14": field[14] + background,
                                       "h19": field[19] + background})[::4], index=False)
with open(os.path.join(R, "map_hx.dat"), "w") as f:  # pgfplots "surf" format: blocks separated by a blank line
    sel = (x >= -400) & (x <= 800)
    for hh in range(25):
        for xx, cc in zip(x[sel][::4], field[hh % 24, sel][::4] + background):
            f.write(f"{hh} {xx:.0f} {cc:.3f}\n")
        f.write("\n")

# Exposure of people per unit of emission released at each hour (mean over the band and over 24 h)
EXPO = {k: GX[:, :, m].mean(axis=2).mean(axis=1) for k, m in CONFIGS.items()}
expo = EXPO["promenade"]
res["relative_exposure"] = {k: [float(v) for v in e / e.mean()] for k, e in EXPO.items()}
dat("unit_exposure.dat", pd.DataFrame({"h": np.arange(24), **{k: e / e.mean() for k, e in EXPO.items()}}), index=False)

# ---------- activities (Overture): volume of deliveries ----------
places = pd.read_csv(f"{D}/overture_places_nice.csv")
delivered = places[places.category.isin(["food_and_drink", "shopping", "lodging", "health_care", "beauty_and_spa",
                                         "services_and_business", "lifestyle_services"]) & (places.confidence >= 0.5)]
# approximate coastline: southernmost road point per longitude slice
roads = pd.read_csv(f"{D}/overture_roads_nice.csv")
pts = roads.wkt.str.extract(r"\(\(?([\d.]+) ([\d.]+)").astype(float)
pts.columns = ["lon", "lat"]
pts = pts[(pts.lon > 7.20) & (pts.lon < 7.32)]
pts["b"] = (pts.lon * 200).round()
coast = pts.groupby("b").lat.min()
lat_coast = (places.lon * 200).round().map(coast)
places["dist_sea_m"] = (places.lat - lat_coast) * 111_000
res["overture"] = {
    "places": int(len(places)), "delivered_places": int(len(delivered)),
    "by_category": places.category.value_counts().head(10).to_dict(),
    "share_delivered_within_500m_of_sea": float((places.loc[delivered.index, "dist_sea_m"].between(-100, 500)).mean()),
    "road_segments_by_class": (roads.assign(km=1).groupby("class").km.count()).to_dict(),
}
cat = places.category.value_counts().head(8)
dat("categories.dat", pd.DataFrame({"category": cat.index.str.replace("_", " "), "n": cat.values}), index=False)
hb = delivered.assign(bx=(delivered.lon - 7.18) // 0.004, by=(delivered.lat - 43.65) // 0.003).groupby(["bx", "by"]).size()
dat("density.dat", hb.reset_index().assign(lon=lambda d: 7.18 + 0.004 * (d.bx + .5), lat=lambda d: 43.65 + 0.003 * (d.by + .5))[["lon", "lat", 0]].rename(columns={0: "n"}), index=False)

# ---------- optimisation of delivery slots ----------
PHI = 0.30          # share of deliveries in local traffic NOx emissions (assumption, tested 0.2-0.4)
open_h = np.zeros(24, bool)
open_h[6:20] = True  # today: deliveries during opening hours
base_f = np.where(open_h, q, 0.0)
cap = q.max()        # capacity: no hour exceeds the current peak of total traffic
MAX_SHARE = 0.15     # at most 15% of deliveries in any single hour (loading bays)


def optimise(expo, hours, phi=PHI):
    """min sum_j expo_j y_j  s.t. sum y = Y, 0 <= y_j <= min(cap - p0_j, MAX_SHARE Y), y_j = 0 outside the slots."""
    Y = phi * q.sum()
    f0 = base_f / base_f.sum() * Y
    p0 = q - f0
    hi = np.where(hours, np.minimum(np.maximum(cap - p0, 0), MAX_SHARE * Y), 0.0)
    r = linprog(expo, A_eq=np.ones((1, 24)), b_eq=[Y], bounds=list(zip(np.zeros(24), hi)), method="highs")
    return r, f0, p0, Y


windows = {"day_6_20": (6, 20), "extended_5_22": (5, 22), "night_0_24": (0, 24)}
res["optimisation"] = {"phi": PHI, "max_share": MAX_SHARE}
for cfg, e in EXPO.items():
    scen = {}
    for name, (a_, z_) in windows.items():
        hrs = np.zeros(24, bool)
        hrs[a_:z_] = True
        r, f0, p0, Y = optimise(e, hrs)
        y = r.x
        tot = p0 + y
        st0, st1 = G @ q + background, G @ tot + background
        scen[name] = {"exposure_gain": float(1 - (e @ tot) / (e @ q)),
                      "station_mean_no2_gain": float(1 - st1.mean() / st0.mean()),
                      "hours": [int(h) for h in np.where(y > 1e-9)[0]],
                      "volume_shadow_price": float(r.eqlin.marginals[0])}
        dat(f"optim_{cfg}_{name}.dat", pd.DataFrame({"h": np.arange(24), "before": f0 / Y, "after": y / Y}), index=False)
    hrs = np.zeros(24, bool)
    hrs[5:22] = True
    scen["phi_sensitivity_extended"] = {}
    for p in (0.2, 0.3, 0.4):
        r, f0, p0, Y = optimise(e, hrs, p)
        scen["phi_sensitivity_extended"][str(p)] = float(1 - e @ (p0 + r.x) / (e @ q))
    res["optimisation"][cfg] = scen
# need for loading bays: deliveries per hour at the peak, with a 20-minute stop
deliveries_day = len(delivered) * 0.5  # assumption: one delivery every two days per establishment
res["infrastructure"] = {"deliveries_per_day": float(deliveries_day)}
res["infrastructure"]["current"] = float((base_f / base_f.sum()).max() * deliveries_day * 20 / 60)
for cfg in EXPO:
    d_ = pd.read_csv(f"{R}/optim_{cfg}_extended_5_22.dat", sep=" ")
    res["infrastructure"][f"{cfg}_extended"] = float(d_.after.max() * deliveries_day * 20 / 60)

# ---------- sensitivity to K0 and tau ----------
res["sensitivity"] = {}
for pname, (k0, ta) in {"K15": (15.0, 7200.0), "K60": (60.0, 7200.0), "tau1h": (30.0, 3600.0), "tau4h": (30.0, 14400.0)}.items():
    K0, tau = k0, ta
    Gk, GXk = green()
    qk, fk = invert(Gk, lam)
    ek = GXk[:, :, CONFIGS["promenade"]].mean(axis=2).mean(axis=1)
    hrs = np.zeros(24, bool)
    hrs[5:22] = True
    r, f0, p0, Y = optimise(ek, hrs)
    res["sensitivity"][pname] = {"traffic_share": float((Gk @ qk).mean() / obs.mean()),
                                 "exposure_gain_extended": float(1 - ek @ (p0 + r.x) / (ek @ (p0 + f0)))}
K0, tau = 30.0, 7200.0

everything = json.load(open("results.json")) if os.path.exists("results.json") else {}
everything["pde_optimisation"] = res
json.dump(everything, open("results.json", "w"), indent=1, ensure_ascii=False)
print(json.dumps({k: v for k, v in res.items() if k not in ("relative_exposure",)}, indent=1, ensure_ascii=False)[:6000])
