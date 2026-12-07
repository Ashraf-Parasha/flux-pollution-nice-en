"""README header figure: NO2 at the Promenade des Anglais station, observed then forecast up to 2030,
and hourly profile by day of the week. Reads the files written by series.py in report/data/."""
import numpy as np
import matplotlib.pyplot as plt

BG, TEXT, GRID = "#0b1a33", "#e6ecf5", "#2a3b5c"
CYAN, PINK, ORANGE, GREEN = "#4fc3f7", "#e0559b", "#f0a33c", "#3cc49a"

obs = np.genfromtxt("report/data/forecast_obs.dat", names=True)
fc = np.genfromtxt("report/data/forecast.dat", names=True)
prof = np.genfromtxt("report/data/hourly_profile.dat", names=True)

plt.rcParams.update({"font.size": 11, "text.color": TEXT, "axes.labelcolor": TEXT,
                     "xtick.color": TEXT, "ytick.color": TEXT, "axes.edgecolor": GRID})
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [1.6, 1]})
fig.patch.set_facecolor(BG)
for a in (a1, a2):
    a.set_facecolor(BG)
    a.grid(color=GRID, lw=0.6)
    for s in ("top", "right"):
        a.spines[s].set_visible(False)

a1.plot(obs["month"], obs["obs"], color=CYAN, lw=1.8, label="observed monthly NO₂")
a1.fill_between(fc["month"], fc["low"], fc["high"], color=PINK, alpha=0.25, lw=0, label="95% interval")
a1.plot(fc["month"], fc["mean"], color=PINK, lw=2.2, label="SARIMAX forecast")
a1.axvspan(2020.21, 2020.37, color=ORANGE, alpha=0.25, lw=0)
a1.annotate("2020 lockdown:\n−57%", xy=(2020.29, 12), xytext=(2020.9, 6), color=ORANGE, fontsize=10,
            arrowprops=dict(arrowstyle="->", color=ORANGE))
a1.set_ylim(0, None)
a1.set_ylabel("NO₂ (µg/m³)")
a1.set_title("NO₂ on the Promenade des Anglais, 2019-2030", color=TEXT, loc="left")
a1.legend(frameon=False, loc="upper right")

for col, lab, colour in (("week", "weekday", CYAN), ("sat", "Saturday", ORANGE), ("sun", "Sunday", GREEN)):
    a2.plot(prof["h"], prof[col], color=colour, lw=2, label=lab)
a2.set_xticks(range(0, 25, 6))
a2.set_xlabel("hour")
a2.set_ylabel("mean NO₂ (µg/m³)")
a2.set_title("The rhythm of traffic in the air", color=TEXT, loc="left")
a2.legend(frameon=False, loc="upper left")

fig.tight_layout()
fig.savefig("figures/no2_promenade.png", dpi=150, facecolor=BG)
