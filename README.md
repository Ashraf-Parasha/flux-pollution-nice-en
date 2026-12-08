# Traffic, Logistics and Air Pollution in Nice

> **A follow-up to my internship** at the Mediterranean Institute for Risk, Environment and Sustainable
> Development (IMREDD) in Nice, from May to August 2025. The data, calculations and results presented here
> were produced after the internship, from open data.

**How can transport and logistics flows in Nice be optimised while reducing air pollution?**
Time series · advection-diffusion PDE · inverse problem · linear optimisation · Python, statsmodels, SciPy, Manim

![NO₂ on the Promenade des Anglais, observed and forecast, and hourly profile](figures/no2_promenade.png)

<sub>The gaps in the curve are interruptions of the monitoring station, left as they are.</sub>

📄 [PDF report (15 pages)](nice_traffic_pollution_report.pdf) · 🎬 [Explainer video (3 min 14)](video/nice_traffic_pollution_video.mp4) · 🇫🇷 [French version of this project](https://github.com/Ashraf-Parasha/flux-pollution-nice)

## Research question

The question of my internship at IMREDD (Nice, May to August 2025), revisited here with open data. Traffic on the A8 motorway is
rising, so are deliveries in the city, and the Promenade des Anglais runs along the sea with a breeze that changes
direction during the day. **Can we measure the share of traffic in pollution, forecast its trend, and reduce the
exposure of residents without taking vehicles off the road?**

## One-line answer

NO₂ on the Promenade has been **halved since 2019** (37.1 → 18.3 µg/m³), about −10% per year at equal weather,
despite rising traffic. The 2020 lockdown shows that traffic accounts for **at least 57%** of roadside NO₂. And
simply **shifting deliveries to the hours when the air disperses best** reduces residents' exposure by **37%** on
the Promenade, without removing a single vehicle.

## Data and sources (free, no registration)

- **Pollution**: hourly AtmoSud measurements at the Nice Promenade des Anglais (traffic) and Nice Arson (urban
  background) stations, 2019-2026, via the public [OpenAQ archive on AWS](https://registry.opendata.aws/openaq/).
- **Weather**: [NOAA GFS](https://registry.opendata.aws/noaa-gfs-bdp-pds/) model analyses (10 m wind,
  boundary-layer height) and the [NOAA GHCN-Daily](https://registry.opendata.aws/noaa-ghcn/) station at Nice airport.
- **Traffic**: TMJA (annual average daily traffic) on the national road network 2022-2024 (French Ministry of
  Transport), via the `Pat0beur/Dataset` mirror.
- **Activities and roads**: [Overture Maps](https://overturemaps.org) (open licence).

Since no hourly traffic count for Nice is openly published, traffic is read through NO₂.

## Method

1. **Time series** (`series.py`): MSTL decomposition (24 h and 168 h cycles), log-linear weather-adjustment
   regression (ventilation, rain, temperature, calendar, Newey-West errors), lockdown effects,
   SARIMAX(1,0,0)×(1,0,0)₁₂ forecast up to 2030.
2. **PDE** (`pde_optim.py`): 1D advection-diffusion across the Promenade, driven by the breeze and the boundary
   layer, implicit upwind Euler scheme (M-matrix, guaranteed positivity); discrete Green's function; **inverse
   problem** by regularised non-negative least squares to recover the hourly emission profile (R² 0.91).
3. **Optimisation** (`pde_optim.py`): linear programme (HiGHS) that distributes deliveries between hourly slots
   to minimise exposure, under volume, capacity and authorised-hours constraints.
4. **Scenarios** (`scenarios.py`): A8 flows, 2030 NO₂ depending on the levers, activity map.

## Results

| Indicator | Value |
|---|---|
| Annual NO₂, Promenade des Anglais station | 37.1 µg/m³ (2019) → **18.3 µg/m³** (2026) |
| Trend at constant weather | **−10.1% per year** (95% CI: −8.9 to −11.2%) |
| A8 traffic at Nice (TMJA 2024) | 83,427 vehicles/day, +1.9% in one year |
| Effect of the first 2020 lockdown | NO₂ −57%, PM2.5 not significant, ozone +16% |
| Traffic share of roadside NO₂ | at least 57% |
| SARIMAX forecast for 2030 | 11.9 µg/m³ (95% CI: 9.1 to 15.3); MAE 1.0 against 2.4 for the naive forecast |
| Deliveries at optimal hours (same volume) | exposure **−37%** (Promenade), −12% (inner street) |

![Activities and road network of Nice](figures/activity_map.png)

## Limitations

- Traffic is not measured directly but read through NO₂.
- The PDE is one-dimensional (cross-section of the Promenade).
- The share of deliveries in emissions (30%) is an assumption, tested between 20 and 40%.
- The forecast extends a trend that will eventually flatten.

Details in part 6 of the report.

## Reproduce

```bash
pip install -r requirements.txt
python download.py      # data -> data/ (re-running = update of the missing days)
python series.py        # time series -> results.json, tables/, report/data/
python pde_optim.py     # PDE, inverse problem, optimisation (about 1 min)
python scenarios.py     # 2030 scenarios, figures/activity_map.pdf
python figure_readme.py # figure of this README
cd report && pdflatex report.tex && pdflatex report.tex
```

Video (optional, Manim):

```bash
cd video
manim -r 1920,1080 --fps 30 -o nice_traffic_en scene_nice_traffic.py Video
python music.py 195     # soundtrack synthesised with NumPy, royalty-free -> music.wav
ffmpeg -i media/videos/scene_nice_traffic/1080p30/nice_traffic_en.mp4 -i music.wav \
       -c:v copy -c:a aac -shortest nice_traffic_pollution_video.mp4
```

## Repository structure

| File | Role |
|---|---|
| `download.py` | Download of OpenAQ measurements, GFS and GHCN weather, Overture Maps |
| `series.py` | MSTL, weather adjustment, lockdowns, SARIMAX |
| `pde_optim.py` | Advection-diffusion PDE, inverse problem, linear programme for deliveries |
| `scenarios.py` | 2030 scenarios and activity map |
| `figure_readme.py` | Header figure of this README |
| `data/` | Prepared data (pollution, weather, traffic, places and roads) |
| `tables/` | Weather regression coefficients and the discrete Green's function |
| `video/` | Explainer video, its scene and its soundtrack |
| `report/` | LaTeX source of the report and the data of its figures |
| `nice_traffic_pollution_report.pdf` | 15-page report |

---

Bilal Ashraf · Master's Degree in Mathematical Engineering, Université Côte d'Azur
