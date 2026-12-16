"""Meteostat open data: daily mean temperature in Riga (station 26422).

Shared by the app and the daily fetch script; no Streamlit imports here.
Meteostat serves one gzipped CSV per station and year; missing observations
are filled with model data.
"""
import csv
import gzip
import io
import time
from datetime import date

import requests

STATION = "26422"  # Riga (WMO 26422)
URL = "https://data.meteostat.net/daily/{year}/{station}.csv.gz"
TEMP_COLUMNS = ("temp", "tavg")  # daily mean °C: current name, older name


def _get(url):
    """GET with retries. Returns bytes, or None if the year has no file (404)."""
    err = "unknown error"
    for attempt in range(4):
        try:
            r = requests.get(url, timeout=60)
            if r.status_code == 200:
                return r.content
            if r.status_code == 404:
                return None
            err = f"HTTP {r.status_code}"
        except requests.RequestException as e:
            err = type(e).__name__
        time.sleep(4 * (attempt + 1))
    raise RuntimeError(err)


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def parse(content):
    """{day: deg C} from one yearly file (gzipped CSV)."""
    text = gzip.decompress(content).decode("utf-8")
    rows = list(csv.reader(io.StringIO(text)))
    if not rows:
        return {}
    head = [h.strip().lower() for h in rows[0]]
    temps = {}
    if head and head[0][:4].isdigit():
        # Older files without a header: date, tavg, tmin, tmax, ...
        for r in rows:
            if len(r) > 1 and _num(r[1]) is not None:
                temps[r[0][:10]] = _num(r[1])
        return temps
    t_col = next((head.index(c) for c in TEMP_COLUMNS if c in head), None)
    if t_col is None:
        raise RuntimeError(f"no temperature column in {head}")
    for r in rows[1:]:
        if len(r) <= t_col or _num(r[t_col]) is None:
            continue
        if "date" in head or "time" in head:
            day = r[head.index("date" if "date" in head else "time")][:10]
        else:
            y, m, d = (int(r[head.index(k)]) for k in ("year", "month", "day"))
            day = date(y, m, d).isoformat()
        temps[day] = _num(r[t_col])
    return temps


def fetch_temperature(start_str, end_str, station=STATION):
    """Daily mean temperature {day: deg C} for start..end. Raises on errors."""
    start = date.fromisoformat(start_str)
    end = date.fromisoformat(end_str)
    temps = {}
    for year in range(start.year, end.year + 1):
        content = _get(URL.format(year=year, station=station))
        if content is None:
            continue  # no file (yet) for this year
        temps.update(parse(content))
    return {d: t for d, t in temps.items() if start_str <= d <= end_str}
