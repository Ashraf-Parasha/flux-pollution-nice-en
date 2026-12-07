"""Step 1: download the raw data, free of charge and without registration.

Running the script again only downloads the missing days: this is the daily update.

  - Pollution: OpenAQ public archive on Amazon S3 (AWS Open Data), which republishes the hourly
    measurements of the AtmoSud stations. Nice Promenade des Anglais (traffic station, id 4085)
    and Nice Arson (urban background, id 4087).
  - Weather: NOAA GHCN-Daily station at Nice airport (FRE00104120), temperatures and rainfall.
  - Weather: NOAA GFS model analyses on S3 (NOAA Open Data Dissemination), at the Nice grid
    point: 10 m wind and boundary-layer height at 00 and 12 UTC, since January 2021.
    (The ECMWF open data, planned at first, returned "SlowDown" on every request.)
  - Activities: Overture Maps (S3, open licence), places and roads within the Nice area.
  - Annual road counts TMJA 2022-2024 (French Ministry of Transport): GitHub mirror Pat0beur/Dataset.

Usage: python download.py [step ...], steps: openaq ghcn gfs gfs_cycle overture tmja.
"""
import concurrent.futures as cf
import datetime as dt
import io
import os
import re
import sys
import time
import urllib.parse
import urllib.request

import pandas as pd

D = "data"
OAQ = "https://openaq-data-archive.s3.amazonaws.com"
STATIONS = {4085: "promenade", 4087: "arson"}
GFS = "https://noaa-gfs-bdp-pds.s3.amazonaws.com"
NICE = (43.70, 7.25)  # nearest GFS grid point (0.25°)
BBOX = (7.18, 43.65, 7.33, 43.76)  # municipality of Nice: lon min, lat min, lon max, lat max


def fetch(url, attempts=6, headers=None):
    for k in range(attempts):
        try:
            req = urllib.request.Request(url, headers=headers or {})
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read()
        except Exception as e:  # S3 sometimes answers "SlowDown": wait and try again
            if getattr(e, "code", None) == 404:
                raise
            time.sleep(2 * (k + 1))
    raise RuntimeError(url)


def list_keys(bucket, prefix):
    keys, token = [], None
    while True:
        url = f"{bucket}/?list-type=2&prefix={prefix}" + (
            "&continuation-token=" + urllib.parse.quote(token) if token else "")
        x = fetch(url).decode()
        keys += re.findall(r"<Key>([^<]+)</Key>", x)
        m = re.search(r"<NextContinuationToken>([^<]+)", x)
        if not m:
            return keys
        token = m.group(1)


def openaq():
    for sid, name in STATIONS.items():
        folder = os.path.join(D, "openaq", name)
        os.makedirs(folder, exist_ok=True)
        keys = [c for year in range(2019, dt.date.today().year + 1)
                for c in list_keys(OAQ, f"records/csv.gz/locationid={sid}/year={year}/")]
        todo = [c for c in keys if not os.path.exists(os.path.join(folder, os.path.basename(c)))]
        print(f"OpenAQ {name}: {len(keys)} days, {len(todo)} to download")

        def one(c):
            open(os.path.join(folder, os.path.basename(c)), "wb").write(fetch(f"{OAQ}/{c}"))
        with cf.ThreadPoolExecutor(16) as ex:
            list(ex.map(one, todo))
        # a single hourly file per station
        parts = [pd.read_csv(os.path.join(folder, f)) for f in sorted(os.listdir(folder))]
        h = pd.concat(parts)[["datetime", "parameter", "value"]]
        h["datetime"] = pd.to_datetime(h["datetime"], utc=True)
        h = h.pivot_table(index="datetime", columns="parameter", values="value", aggfunc="mean")
        h.to_csv(os.path.join(D, f"pollution_{name}.csv.gz"))


def ghcn():
    url = "https://noaa-ghcn-pds.s3.amazonaws.com/csv/by_station/FRE00104120.csv"
    g = pd.read_csv(io.BytesIO(fetch(url)), header=None, usecols=[1, 2, 3], names=["date", "el", "v"],
                    dtype={"date": str})
    g = g[g.el.isin(["TMAX", "TMIN", "PRCP"]) & (g.date >= "20190101")]
    g = g.pivot_table(index="date", columns="el", values="v") / 10  # tenths of °C and of mm
    g.index = pd.to_datetime(g.index)
    g.to_csv(os.path.join(D, "weather_station_nice.csv"))
    print("GHCN Nice:", g.index.min().date(), "->", g.index.max().date())


def gfs():
    """10 m wind, boundary-layer height (00 and 12 UTC) and 2 m temperature (12 UTC), NOAA GFS
    model analyses at the Nice grid point, read through partial requests (HTTP Range)."""
    path = os.path.join(D, "weather_gfs_nice.csv")
    done = pd.read_csv(path, index_col=0, parse_dates=True) if os.path.exists(path) else None
    days = pd.date_range("2021-01-01", dt.date.today() - dt.timedelta(days=1))
    if done is not None:
        days = days[~days.isin(done.index)]
    print(f"GFS: {len(days)} days to read")
    wanted = {"UGRD:10 m above ground": "u", "VGRD:10 m above ground": "v",
              "HPBL:surface": "hcl", "TMP:2 m above ground": "t2m"}

    def one(day):
        val = {}
        for h in ("00", "12"):
            base = f"{GFS}/gfs.{day:%Y%m%d}/{h}/atmos/gfs.t{h}z.pgrb2.0p25.f000"
            try:
                idx = fetch(base + ".idx").decode().splitlines()
            except Exception:
                return None
            starts = [int(l.split(":")[1]) for l in idx]
            for i, l in enumerate(idx):
                key = ":".join(l.split(":")[3:5])
                if key in wanted and not (key.startswith("TMP") and h == "00"):
                    o, end = starts[i], starts[i + 1] - 1
                    g = fetch(base, headers={"Range": f"bytes={o}-{end}"})
                    val[f"{wanted[key]}_{h}"] = point(g)
        return (day, val) if len(val) == 7 else None

    rows = []
    with cf.ThreadPoolExecutor(16) as ex:
        for k, r in enumerate(ex.map(one, days)):
            if r:
                rows.append({"date": r[0], **r[1]})
            if k % 200 == 0:
                print("  ", k, "days")
    if rows:
        n = pd.DataFrame(rows).set_index("date")
        n["t2m_12"] -= 273.15
        done = n if done is None else pd.concat([done, n]).sort_index()
        done.to_csv(path)


def gfs_cycle():
    """Mean daily cycle: wind and boundary layer at the four analyses (00, 06, 12, 18 UTC)
    over the last full year, to describe the sea and land breeze."""
    days = pd.date_range("2025-12-01", "2026-11-30")
    wanted = {"UGRD:10 m above ground": "u", "VGRD:10 m above ground": "v", "HPBL:surface": "hcl"}

    def one(args):
        day, h = args
        base = f"{GFS}/gfs.{day:%Y%m%d}/{h}/atmos/gfs.t{h}z.pgrb2.0p25.f000"
        try:
            idx = fetch(base + ".idx").decode().splitlines()
        except Exception:
            return None
        starts = [int(l.split(":")[1]) for l in idx]
        val = {"date": day, "hour_utc": int(h)}
        for i, l in enumerate(idx):
            key = ":".join(l.split(":")[3:5])
            if key in wanted:
                g = fetch(base, headers={"Range": f"bytes={starts[i]}-{starts[i + 1] - 1}"})
                val[wanted[key]] = point(g)
        return val if len(val) == 5 else None

    with cf.ThreadPoolExecutor(16) as ex:
        rows = [r for r in ex.map(one, [(d, h) for d in days for h in ("00", "06", "12", "18")]) if r]
    pd.DataFrame(rows).to_csv(os.path.join(D, "weather_gfs_cycle.csv"), index=False)
    print("GFS daily cycle:", len(rows), "analyses")


def point(grib):
    import eccodes
    h = eccodes.codes_new_from_message(grib)
    try:
        return eccodes.codes_grib_find_nearest(h, NICE[0], NICE[1])[0]["value"]
    finally:
        eccodes.codes_release(h)


def overture():
    """Places (shops, restaurants, warehouses...) and roads within the Nice area.
    Filtered reading of the Parquet files: only the blocks that touch the area are read."""
    import pyarrow.compute as pc
    import pyarrow.dataset as ds
    import pyarrow.fs as pafs
    import shapely
    proxy = os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy")
    fs = pafs.S3FileSystem(anonymous=True, region="us-west-2", proxy_options=proxy)
    x = fetch("https://overturemaps-us-west-2.s3.us-west-2.amazonaws.com/?list-type=2&prefix=release/&delimiter=/").decode()
    rel = sorted(re.findall(r"<Prefix>release/([^<]+)/</Prefix>", x))[-1]
    bb = pc.field("bbox", "xmin") > BBOX[0]
    bb &= (pc.field("bbox", "xmax") < BBOX[2]) & (pc.field("bbox", "ymin") > BBOX[1])
    bb &= pc.field("bbox", "ymax") < BBOX[3]

    def read_theme(theme, columns):
        d = ds.dataset(f"overturemaps-us-west-2/release/{rel}/theme={theme}/", filesystem=fs, format="parquet")
        return d.to_table(columns=columns, filter=bb).to_pandas()

    p = read_theme("places/type=place", ["id", "names", "basic_category", "taxonomy", "confidence", "geometry"])
    g = shapely.from_wkb(p.pop("geometry"))
    p["name"] = p.pop("names").map(lambda n: n["primary"] if n else None)
    p["category"] = p.pop("taxonomy").map(lambda t: t["hierarchy"][0] if t and t["hierarchy"] is not None else None)
    p["lon"], p["lat"] = shapely.get_x(g), shapely.get_y(g)
    p.to_csv(os.path.join(D, "overture_places_nice.csv"), index=False)

    r = read_theme("transportation/type=segment", ["id", "subtype", "class", "geometry"])
    r = r[r.subtype == "road"].drop(columns="subtype")
    r["wkt"] = shapely.to_wkt(shapely.from_wkb(r.pop("geometry")), rounding_precision=5)
    r.to_csv(os.path.join(D, "overture_roads_nice.csv"), index=False)
    print(f"Overture {rel}: {len(p)} places, {len(r)} road segments")


def tmja():
    """Annual average daily traffic on the national network (A8 and A500 around Nice), 2022-2024."""
    parts = []
    for year in (2022, 2023, 2024):
        url = f"https://raw.githubusercontent.com/Pat0beur/Dataset/HEAD/traffic/donnees/TMJA_{year}.csv"
        t = pd.read_csv(io.BytesIO(fetch(url)), sep=";", decimal=",")
        t = t[t.depPrD.astype(str).isin(["6", "06"]) & t.xD.between(1030000, 1060000) & t.yD.between(6280000, 6305000)]
        parts.append(t.assign(file_year=year).rename(columns={"route": "road"})[
            ["file_year", "road", "prD", "xD", "yD", "anneeMesureTrafic", "TMJA", "ratio_PL"]])
    pd.concat(parts).to_csv(os.path.join(D, "tmja_nice.csv"), index=False)
    print("TMJA: A8 and A500 around Nice saved")


if __name__ == "__main__":
    os.makedirs(D, exist_ok=True)
    steps = sys.argv[1:] or ["openaq", "ghcn", "gfs", "gfs_cycle", "overture", "tmja"]
    for s in steps:
        globals()[s]()
