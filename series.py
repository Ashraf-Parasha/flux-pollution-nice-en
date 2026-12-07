"""Step 2: NO2 time series in Nice.

  1. daily, weekly and annual cycles (MSTL decomposition of the hourly measurements);
  2. weather adjustment: regression of the log of daily NO2 on ventilation, rain, temperature
     and the calendar; the remaining trend measures the change in emissions;
  3. the 2020 lockdowns: a natural experiment on the traffic -> pollution link;
  4. 2027-2030 forecast (monthly SARIMAX) and comparison with the thresholds.
Outputs: results.json (key "series"), tables/, report/data/*.dat.
"""
import json
import os
import warnings

import holidays
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.seasonal import MSTL
from statsmodels.tsa.statespace.sarimax import SARIMAX

warnings.filterwarnings("ignore")
D, R = "data", "report/data"
os.makedirs(R, exist_ok=True)
os.makedirs("tables", exist_ok=True)
HOLIDAYS = holidays.France(years=range(2019, 2031))
LOCKDOWNS = [("2020-03-17", "2020-05-10"), ("2020-10-30", "2020-12-14")]  # lockdowns 1 and 2
res = {}


def dat(name, df, **kw):
    df.to_csv(os.path.join(R, name), sep=" ", na_rep="nan", float_format="%.6g", **kw)


# ---------- hourly data (local time) ----------
def hourly(name):
    h = pd.read_csv(f"{D}/pollution_{name}.csv.gz", index_col=0, parse_dates=True)
    return h.tz_convert("Europe/Paris")


P, A = hourly("promenade"), hourly("arson")
H = pd.DataFrame({"no2_P": P.no2, "pm25_P": P.pm25, "no2_A": A.no2, "o3_A": A.o3, "pm25_A": A.pm25})
H = H[H.index < H.index.max().normalize()]  # drop the last, incomplete day
res["period"] = [str(H.index.min().date()), str(H.index.max().date())]
res["valid_hours"] = H.notna().sum().to_dict()

# daily means (at least 18 of 24 hours measured)
J = H.resample("D").mean().where(H.resample("D").count() >= 18)
J.index = J.index.tz_localize(None)

# ---------- 1. cycles ----------
r = H["2023":].copy()
r["type"] = np.where(r.index.dayofweek == 6, "sun", np.where(r.index.dayofweek == 5, "sat", "week"))
prof = r.groupby([r.index.hour, "type"]).no2_P.mean().unstack()
prof["background"] = r[r.type == "week"].groupby(r[r.type == "week"].index.hour).no2_A.mean()
dat("hourly_profile.dat", prof[["sun", "sat", "week", "background"]].rename_axis("h"))
weekly = r.groupby(r.index.dayofweek)[["no2_P", "no2_A"]].mean()
res["sunday_weekday_ratio"] = float(weekly.no2_P[6] / weekly.no2_P[:5].mean())
month = J["2021":].groupby(J["2021":].index.month)[["no2_P", "no2_A", "o3_A", "pm25_A"]].mean()
dat("monthly_profile.dat", month.rename_axis("m"))
res["cycles"] = {"evening_peak_h": int(prof["week"].idxmax()), "evening_peak": float(prof["week"].max()),
                 "night_low": float(prof["week"].min()), "summer_winter_no2": float(month["no2_P"][[6, 7, 8]].mean() / month["no2_P"][[12, 1, 2]].mean())}

# MSTL on a complete, well-measured year (missing hours interpolated)
x = H.no2_P["2025-12-01":"2026-11-22"]
x = x.tz_localize(None) if x.index.tz is None else x.tz_convert(None)
x = x.asfreq("h").interpolate(limit=6).dropna()
x = x[x.index >= x.index[0]].asfreq("h").interpolate()
m = MSTL(np.log1p(x), periods=(24, 168)).fit()
var = {k: float(np.var(v)) for k, v in
       {"day": m.seasonal["seasonal_24"], "week": m.seasonal["seasonal_168"], "trend": m.trend, "residual": m.resid}.items()}
tot = sum(var.values())
res["mstl_variance_share"] = {k: v / tot for k, v in var.items()}
week = pd.DataFrame({"h": np.arange(168), "s168": m.seasonal["seasonal_168"].iloc[:168].groupby(
    m.seasonal.index[:168].dayofweek * 24 + m.seasonal.index[:168].hour).mean().sort_index().values})
dat("mstl_week.dat", week, index=False)

# ---------- 2. weather adjustment ----------
st = pd.read_csv(f"{D}/weather_station_nice.csv", index_col=0, parse_dates=True)
gfs = pd.read_csv(f"{D}/weather_gfs_nice.csv", index_col=0, parse_dates=True).sort_index()
gfs["wind"] = (np.hypot(gfs.u_00, gfs.v_00) + np.hypot(gfs.u_12, gfs.v_12)) / 2
gfs["ventil"] = (np.hypot(gfs.u_00, gfs.v_00) * gfs.hcl_00 + np.hypot(gfs.u_12, gfs.v_12) * gfs.hcl_12) / 2
gfs["v_sea"] = (gfs.v_00 + gfs.v_12) / 2  # south-north component: > 0 when the wind blows from the sea
res["weather_gfs"] = {"start": str(gfs.index.min().date()), "end": str(gfs.index.max().date()), "days": len(gfs),
                      "hcl_00_mean": float(gfs.hcl_00.mean()), "hcl_12_mean": float(gfs.hcl_12.mean()),
                      "wind_00": float(np.hypot(gfs.u_00, gfs.v_00).mean()), "wind_12": float(np.hypot(gfs.u_12, gfs.v_12).mean()),
                      "v_00": float(gfs.v_00.mean()), "v_12": float(gfs.v_12.mean())}


def calendar(idx):
    X = pd.DataFrame(index=idx)
    for k in range(6):
        X[f"j{k}"] = (idx.dayofweek == k).astype(float)  # Sunday = reference
    X["holiday"] = [float(d in HOLIDAYS) for d in idx.date]
    X["august"] = ((idx.month == 8) & (idx.day >= 1) & (idx.day <= 20)).astype(float)
    doy = 2 * np.pi * idx.dayofyear / 365.25
    for k in (1, 2):
        X[f"c{k}"], X[f"s{k}"] = np.cos(k * doy), np.sin(k * doy)
    return X


def regression(y, weather, start, end, extra=None):
    d = pd.concat([np.log(y.rename("y")), weather], axis=1)[start:end].dropna()
    X = pd.concat([calendar(d.index), d.drop(columns="y")], axis=1)
    X["year"] = (d.index - pd.Timestamp("2023-01-01")).days / 365.25
    if extra is not None:
        X = pd.concat([X, extra.reindex(d.index).fillna(0)], axis=1)
    return sm.OLS(d.y, sm.add_constant(X)).fit(cov_type="HAC", cov_kwds={"maxlags": 7}), d, X


met = pd.DataFrame({"l_ventil": np.log(gfs.ventil), "rain": (st.PRCP > 1).astype(float), "tmax": st.TMAX})
fit, d, X = regression(J.no2_P, met, "2021-01-01", "2026-09-30")
b, se = fit.params, fit.bse
res["weather_adjustment"] = {
    "n": int(fit.nobs), "r2": float(fit.rsquared),
    "ventilation_elasticity": float(b.l_ventil), "ventilation_ci": [float(b.l_ventil - 1.96 * se.l_ventil), float(b.l_ventil + 1.96 * se.l_ventil)],
    "rain_effect": float(np.exp(b.rain) - 1), "tmax_effect_per_degree": float(np.exp(b.tmax) - 1),
    "trend_per_year": float(np.exp(b.year) - 1), "trend_ci": [float(np.exp(b.year - 1.96 * se.year) - 1), float(np.exp(b.year + 1.96 * se.year) - 1)],
    "holiday_effect": float(np.exp(b.holiday) - 1), "weekday_vs_sunday_effect": float(np.exp(b[["j0", "j1", "j2", "j3", "j4"]].mean()) - 1),
}
pd.DataFrame({"coef": b, "std_err": se, "p": fit.pvalues}).round(4).to_csv("tables/weather_regression.csv")
# "constant weather" series: the weather of the day is replaced by its mean
Xm = X.copy()
for c in ["l_ventil", "rain", "tmax"]:
    Xm[c] = X[c].mean()
dw = pd.DataFrame({"raw": np.exp(d.y), "adjusted": np.exp(fit.predict(sm.add_constant(Xm, has_constant="add")) + fit.resid)})
dwm = dw.resample("MS").mean()
dwm["month"] = (dwm.index.year + (dwm.index.month - 0.5) / 12).round(3)
dat("adjusted_monthly.dat", dwm.set_index("month"))
scatter = pd.DataFrame({"lv": d.l_ventil, "no2": np.exp(d.y)}).sample(900, random_state=1)
dat("ventilation_scatter.dat", scatter, index=False)

# ---------- 3. the 2020 lockdowns ----------
lock = pd.DataFrame(index=pd.date_range("2019-01-01", "2020-12-31"))
lock["lockdown1"] = 0.0
lock["lockdown2"] = 0.0
for k, (a, z) in enumerate(LOCKDOWNS):
    lock.loc[a:z, f"lockdown{k + 1}"] = 1.0
met19 = pd.DataFrame({"rain": (st.PRCP > 1).astype(float), "tmax": st.TMAX, "range": st.TMAX - st.TMIN})
res["lockdown"] = {}
for v in ["no2_P", "no2_A", "pm25_P", "pm25_A", "o3_A"]:
    f, dd, _ = regression(J[v].clip(lower=0.5), met19, "2019-01-01", "2020-12-31", extra=lock)
    c = f.params.lockdown1
    res["lockdown"][v] = {"effect": float(np.exp(c) - 1),
                          "ci": [float(np.exp(c - 1.96 * f.bse.lockdown1) - 1), float(np.exp(c + 1.96 * f.bse.lockdown1) - 1)],
                          "effect_lockdown2": float(np.exp(f.params.lockdown2) - 1)}
ser = J[["no2_P", "no2_A", "pm25_A", "o3_A"]]["2019-12-01":"2020-07-31"].rolling(7, min_periods=4).mean()
ref = J[["no2_P", "no2_A"]]["2019-01-01":"2019-12-31"]
ref.index = ref.index + pd.DateOffset(years=1)
ser["no2_P_2019"] = ref.no2_P.rolling(7, min_periods=4).mean().reindex(ser.index)
ser["day"] = (ser.index - pd.Timestamp("2020-01-01")).days
dat("lockdown.dat", ser.set_index("day"))

# ---------- 4. 2027-2030 forecast ----------
M = J.no2_P.resample("MS").mean().where(J.no2_P.resample("MS").count() >= 12)
M = M["2019-01":"2026-10"]
ex = pd.DataFrame(index=M.index)
ex["t"] = (M.index.year - 2023) + (M.index.month - 1) / 12
lockdown_days = pd.Series(0.0, index=pd.date_range("2019-01-01", "2026-12-31"))
for a, z in LOCKDOWNS:
    lockdown_days[a:z] = 1.0
ex["lock"] = lockdown_days.resample("MS").mean().reindex(M.index)
mod = SARIMAX(np.log(M), exog=ex, order=(1, 0, 0), seasonal_order=(1, 0, 0, 12), trend="c",
              missing="drop").fit(disp=False)
future = pd.date_range("2026-11-01", "2030-12-01", freq="MS")
exf = pd.DataFrame({"t": (future.year - 2023) + (future.month - 1) / 12, "lock": 0.0}, index=future)
pr = mod.get_forecast(len(future), exog=exf)
mean, ci = pr.predicted_mean, pr.conf_int(alpha=0.05)
# mean of a log-normal distribution: exp(mu + s^2/2)
s2 = pr.var_pred_mean
fc = pd.DataFrame({"mean": np.exp(mean + s2 / 2), "low": np.exp(ci.iloc[:, 0]), "high": np.exp(ci.iloc[:, 1])}, index=future)
obs = pd.DataFrame({"obs": M})
for t in (obs, fc):
    t["month"] = (t.index.year + (t.index.month - 0.5) / 12).round(3)
dat("forecast_obs.dat", obs.set_index("month"))
dat("forecast.dat", fc.set_index("month"))
annual = fc.resample("YE").mean()
res["forecast"] = {
    "slope_per_year": float(np.exp(mod.params["t"]) - 1), "phi": float(mod.params["ar.L1"]), "Phi": float(mod.params["ar.S.L12"]),
    "lockdown_effect": float(np.exp(mod.params["lock"]) - 1), "aic": float(mod.aic),
    "annual": {str(k.year): [float(v["mean"]), float(v.low), float(v.high)] for k, v in annual.iterrows()},
    "observed_annual": {str(k.year): float(v) for k, v in J.no2_P.resample("YE").mean().items()},
}
# out-of-sample validation: training until end 2024, test 2025-2026
train = M[:"2024-12"]
m2 = SARIMAX(np.log(train), exog=ex.loc[train.index], order=(1, 0, 0), seasonal_order=(1, 0, 0, 12), trend="c",
             missing="drop").fit(disp=False)
test = M["2025-01":].dropna()
p2 = m2.get_forecast(len(pd.date_range("2025-01-01", M.index[-1], freq="MS")),
                     exog=ex.loc["2025-01":]).predicted_mean
p2.index = pd.date_range("2025-01-01", M.index[-1], freq="MS")
err = np.exp(p2.reindex(test.index)) - test
naive = M.shift(12).reindex(test.index) - test  # "same as last year"
res["forecast"]["validation"] = {"test_months": int(len(test)), "mae_sarimax": float(err.abs().mean()),
                                 "mae_naive_12": float(naive.abs().mean()), "bias": float(err.mean())}

# days above the WHO daily guideline (25 µg/m3) per year
above = (J.no2_P > 25).groupby(J.index.year).sum() / J.no2_P.notna().groupby(J.index.year).sum()
res["share_days_above_who_25"] = {str(k): float(v) for k, v in above.items()}

everything = json.load(open("results.json")) if os.path.exists("results.json") else {}
everything["series"] = res
json.dump(everything, open("results.json", "w"), indent=1, ensure_ascii=False)
print(json.dumps(res, indent=1, ensure_ascii=False))
