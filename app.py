"""FinBalt Regional Gas Consumption: monthly and yearly consumption per country.

Data: ENTSOG Transparency Platform (gas), FMI open data (Helsinki-Vantaa
temperature) and Meteostat (Riga temperature). All are fetched every evening by GitHub Actions into data/ (fetch_data.py), so
the app normally reads them from the repository and calls the APIs only if the
files are missing or out of date.
Run with:  streamlit run app.py
"""
import math
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from entsog import HISTORY_START, SERIES
from fmi import fetch_temperature
from meteostat import fetch_temperature as fetch_riga_temperature
from store import STALE_DAYS, TOPUP_OVERLAP_DAYS, fetch_live, load_flows, source_text

st.set_page_config(page_title="FinBalt Gas Consumption", page_icon="📈", layout="wide")

DATA_DIR = Path(__file__).parent / "data"

GROUPS = ["EE_cons", "LV_cons", "FI_in", "FI_out",
          "LT_in", "LT_out_lv", "LT_gipl", "LT_kal"]

COUNTRY_COLS = ["Finland", "Estonia", "Latvia", "Lithuania"]
COLORS = {
    "Finland": "#1f77b4",
    "Estonia": "#2ca02c",
    "Latvia": "#ff7f0e",
    "Lithuania": "#9467bd",
}
TEMP_COLOR = "#d62728"
# Temperature places: (label, stored file, live fetch). Finland is shown with
# Helsinki-Vantaa, everything else with Riga, the middle of the Baltic region.
HELSINKI, RIGA = "Helsinki-Vantaa", "Riga"
TEMP_SOURCES = {
    HELSINKI: (DATA_DIR / "fmi_temperature.csv", fetch_temperature),
    RIGA: (DATA_DIR / "riga_temperature.csv", fetch_riga_temperature),
}


def temp_place(country):
    return HELSINKI if country == "Finland" else RIGA


def temp_col(place):
    return f"{place} temp (°C)"


# ---------------------------------------------------------------- data load
def load_gas(start, end, force_live=False):
    """Stored data (updated every evening), topped up live from ENTSOG if needed."""
    flows, failed_keys, dupes, info = load_flows(start, end, force_live)
    failed = [f"Stored file: {failed_keys[None]}"] if None in failed_keys else []
    frames = []
    for grp, op, pt, d, label in SERIES:
        if (op, pt, d) in failed_keys:
            failed.append(f"{label} [{op} {pt} {d}]: {failed_keys[(op, pt, d)]}")
        days = flows.get((op, pt, d), {})
        if days:
            frames.append(pd.DataFrame({
                "day": list(days.keys()),
                "TWh": [v / 1e9 for v in days.values()],  # kWh/d -> TWh
                "group": grp,
                "series": f"{grp}: {label}",
            }))
    if frames:
        raw = pd.concat(frames, ignore_index=True)
    else:
        raw = pd.DataFrame(columns=["day", "TWh", "group", "series"])
    return raw, failed, dupes, info


def build_monthly(raw):
    raw = raw.copy()
    raw["Month"] = raw["day"].str[:7]
    g = raw.pivot_table(index="Month", columns="group", values="TWh", aggfunc="sum")
    g = g.reindex(columns=GROUPS).fillna(0.0)

    out = pd.DataFrame(index=g.index)
    out["Finland"] = g["FI_in"] - g["FI_out"]
    out["Estonia"] = g["EE_cons"]
    out["Latvia"] = g["LV_cons"]
    out["Lithuania"] = (g["LT_in"] - g["LT_out_lv"] - g["LT_gipl"] - g["LT_kal"])
    return out.sort_index()


def build_daily_countries(raw):
    """Daily consumption per country (TWh/d), same formulas as build_monthly."""
    g = raw.pivot_table(index="day", columns="group", values="TWh", aggfunc="sum")
    g = g.reindex(columns=GROUPS).fillna(0.0)
    out = pd.DataFrame(index=g.index)
    out["Finland"] = g["FI_in"] - g["FI_out"]
    out["Estonia"] = g["EE_cons"]
    out["Latvia"] = g["LV_cons"]
    out["Lithuania"] = (g["LT_in"] - g["LT_out_lv"] - g["LT_gipl"] - g["LT_kal"])
    out["Total"] = out[COUNTRY_COLS].sum(axis=1)
    return out.sort_index()


# A month a year earlier smaller than this (TWh) gives no % change: Finland and
# Lithuania are balances, so a small or negative base would give absurd numbers.
YOY_MIN_BASE = 0.05


def yoy_by_month(daily_c, temps, months, last_day):
    """Each month against the same month a year earlier.

    The latest month is usually incomplete, so it is compared like-for-like:
    only days 1..last_day.day of the same month a year earlier are counted.
    Returns (current, previous, pct, temp_diff, cutoff) with months as index;
    previous is NaN where there is no data a year earlier."""
    cols = COUNTRY_COLS + ["Total"]
    day_month = daily_c.index.str[:7]
    day_of_month = daily_c.index.str[8:10].astype(int)
    # An empty index has no string accessor, so give it an empty string index.
    t = pd.Series(temps, dtype=float, index=pd.Index(list(temps), dtype=str))
    t_month, t_dom = t.index.str[:7], t.index.str[8:10].astype(int)
    cur, prev, tdiff = {}, {}, {}
    latest_month = last_day.strftime("%Y-%m")
    cutoff = None
    for m in months:
        cut = 31
        if m == latest_month and last_day < pd.Period(m, freq="M").end_time.date():
            cut = cutoff = last_day.day
        pm = str(pd.Period(m, freq="M") - 12)
        cm = (day_month == m) & (day_of_month <= cut)
        pmask = (day_month == pm) & (day_of_month <= cut)
        cur[m] = daily_c[cm][cols].sum()
        prev[m] = daily_c[pmask][cols].sum() if pmask.any() else pd.Series(float("nan"), index=cols)
        tc = t[(t_month == m) & (t_dom <= cut)]
        tp = t[(t_month == pm) & (t_dom <= cut)]
        tdiff[m] = tc.mean() - tp.mean() if len(tc) and len(tp) else float("nan")
    cur = pd.DataFrame(cur).T
    prev = pd.DataFrame(prev).T
    pct = ((cur - prev) / prev * 100).where(prev >= YOY_MIN_BASE)
    return cur, prev, pct, pd.Series(tdiff), cutoff


# ------------------------------------------------------------- temperatures
@st.cache_data(show_spinner=False)
def read_stored_temperature(path, mtime):
    """{day: deg C} from a stored file. The path and its modification time are
    the cache key: both are needed, because the files of a fresh checkout all
    have the same modification time."""
    t = pd.read_csv(path, dtype={"day": str})
    return dict(zip(t["day"], t["tday"]))


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def fetch_temperature_live(place, start_str, end_str):
    return TEMP_SOURCES[place][1](start_str, end_str)


def load_temperature(place, start, end, force_live=False):
    """Stored temperatures, topped up live if missing or out of date."""
    path = TEMP_SOURCES[place][0]
    temps = {}
    if path.exists():
        temps = read_stored_temperature(str(path), path.stat().st_mtime)
    last = date.fromisoformat(max(temps)) if temps else None
    if last is None or force_live or (end - last).days > STALE_DAYS:
        live_from = start if last is None else max(
            start, last - timedelta(days=TOPUP_OVERLAP_DAYS))
        temps = {**temps, **fetch_temperature_live(place, live_from.isoformat(),
                                                   end.isoformat())}
    return temps


def monthly_temperature(temps):
    if not temps:
        return pd.Series(dtype=float)
    df = pd.DataFrame({"day": list(temps.keys()), "t": list(temps.values())})
    df["Month"] = df["day"].str[:7]
    return df.groupby("Month")["t"].mean()


# ---------------------------------------------------------------------- UI
st.title("📈 FinBalt Regional Gas Consumption")
st.markdown(
    "Gas consumption per country in **Finland, Estonia, Latvia and Lithuania** "
    "(ENTSOG, daily Physical Flow), monthly with mean temperature (Riga, or "
    "Helsinki-Vantaa for Finland), "
    "and yearly totals."
)

if st.sidebar.button("Fetch latest from ENTSOG 🔄"):
    fetch_live.clear()
    fetch_temperature_live.clear()
    # Kept for the session, so the live data stays when other settings change.
    st.session_state["force_live"] = True
if st.sidebar.button("Clear cache"):
    st.cache_data.clear()
    st.rerun()
st.sidebar.caption(
    "Data is fetched from ENTSOG into the repository every evening, so the app "
    "opens without waiting for the API. ENTSOG publishes each gas day on the "
    "following day."
)
force_live = st.session_state.get("force_live", False)

today = date.today()
raw, failed, dupes, info = load_gas(HISTORY_START, today, force_live)

if failed:
    st.warning(
        "Some ENTSOG series could not be loaded, so the figures below may be "
        "incomplete. Press \"Fetch latest from ENTSOG\" to retry."
    )
    with st.expander("Failed series"):
        for f in failed:
            st.write(f)

if raw.empty:
    st.error("No flow data retrieved from ENTSOG.")
    st.stop()

monthly = build_monthly(raw)
daily_c = build_daily_countries(raw)

# Temperatures (optional: the app still works without them)
temps, temp_m = {}, {}
for place in TEMP_SOURCES:
    try:
        temps[place] = load_temperature(place, HISTORY_START, today, force_live)
    except Exception as e:
        temps[place] = {}
        st.warning(f"{place} temperature could not be loaded ({e}). "
                   "Charts are shown without it.")
    temp_m[place] = monthly_temperature(temps[place])

n_months = len(monthly)
max_m = max(n_months, 4)
months_to_show = st.sidebar.slider("Months in monthly chart:", 3, max_m,
                                   min(12, max_m), 1)
bar_mode = st.sidebar.radio("Monthly chart style:", ["Stacked", "Grouped"])

last_day = date.fromisoformat(raw["day"].max())
latest = monthly.index[-1]
month_end = pd.Period(latest, freq="M").end_time.date()
partial = last_day < month_end

df_m = monthly.tail(months_to_show).copy()
for place in TEMP_SOURCES:
    df_m[temp_col(place)] = temp_m[place].reindex(df_m.index)

# The series are published with different delays, so the last days are not yet
# complete for every country. YoY comparisons of incomplete periods stop at the
# last day that every series has (series silent for over 10 days are ignored).
series_last = raw.groupby("series")["day"].max().map(date.fromisoformat)
active = series_last[series_last >= last_day - timedelta(days=10)]
complete_day = min(active.min(), last_day)

# Year-on-year for the months in the monthly chart (latest month like-for-like)
# Temperature difference per place; each view uses the place of its country.
yoy_tdiff = {}
for place in TEMP_SOURCES:
    yoy_cur, yoy_prev, yoy_pct, yoy_tdiff[place], yoy_cutoff = yoy_by_month(
        daily_c, temps[place], list(df_m.index), complete_day)


def yoy_delta(month, col):
    """Text for st.metric's delta, or None if there is nothing to compare."""
    if month not in yoy_pct.index or pd.isna(yoy_pct.loc[month, col]):
        return None
    return f"{yoy_pct.loc[month, col]:+.0f} % YoY"


# --- KPI cards (the temperature card follows the chart's selection below)
label = f"{latest} (partial, data through {last_day})" if partial else latest
st.subheader(f"Latest month: {label}")
row = monthly.loc[latest]
k = st.columns(6)
kpi_temp = k[5].empty()
# delta_color "off": more or less gas is not good or bad as such.
k[0].metric("Total", f"{row[COUNTRY_COLS].sum():.1f} TWh",
            yoy_delta(latest, "Total"), delta_color="off")
for i, c in enumerate(COUNTRY_COLS, start=1):
    k[i].metric(c, f"{row[c]:.1f} TWh", yoy_delta(latest, c), delta_color="off")
if yoy_cutoff:
    st.caption(f"YoY for {latest} compares days 1–{yoy_cutoff} with the same days "
               f"a year earlier ({complete_day} is the last day with data for "
               "every country).")

st.markdown("---")

# --- Monthly chart with temperature on the secondary axis
show = st.radio("Show:", ["Total"] + COUNTRY_COLS, horizontal=True, key="chart_country",
                format_func=lambda c: {"Total": "Total (Riga temp)",
                                       "Finland": "Finland (Helsinki-Vantaa temp)"}.get(c, c))
place = temp_place(show)
tcol = temp_col(place)
countries = COUNTRY_COLS if show == "Total" else [show]
t_latest = temp_m[place].get(latest)
t_d = yoy_tdiff[place].get(latest)
kpi_temp.metric(f"Mean temp ({place})",
                f"{t_latest:.1f} °C" if pd.notna(t_latest) else "n/a",
                f"{t_d:+.1f} °C YoY" if pd.notna(t_d) else None, delta_color="off")

st.subheader(f"Monthly consumption per country (TWh) and {place} temperature (°C)"
             if show == "Total" else
             f"{show}: monthly consumption (TWh) and {place} temperature (°C)")
fig = make_subplots(specs=[[{"secondary_y": True}]])
for c in countries:
    fig.add_trace(
        go.Bar(x=df_m.index, y=df_m[c], name=c, marker_color=COLORS[c],
               hovertemplate="%{y:.1f} TWh"),
        secondary_y=False,
    )
if df_m[tcol].notna().any():
    fig.add_trace(
        go.Scatter(x=df_m.index, y=df_m[tcol], name=f"{place} mean temp",
                   mode="lines+markers", line=dict(color=TEMP_COLOR, width=2),
                   marker=dict(size=6), hovertemplate="%{y:.1f} °C"),
        secondary_y=True,
    )
fig.update_layout(
    barmode="stack" if bar_mode == "Stacked" else "group",
    template="plotly_white", height=540, hovermode="x unified",
    xaxis_tickangle=-45, legend_title_text="",
    legend=dict(orientation="h", y=1.08, x=0),
)
fig.update_yaxes(title_text="Consumption (TWh / month)", tickformat=".1f",
                 secondary_y=False)
# Temperature axis: ticks every 5 °C, range always includes 0 °C
temp_axis = dict(tick0=0, dtick=5)
if df_m[tcol].notna().any():
    t_lo = min(0, math.floor(df_m[tcol].min() / 5) * 5)
    t_hi = max(0, math.ceil(df_m[tcol].max() / 5) * 5)
    temp_axis["range"] = [t_lo, t_hi]
fig.update_yaxes(title_text="Mean temperature (°C)", tickformat=".0f",
                 showgrid=False, zeroline=False, secondary_y=True, **temp_axis)
st.plotly_chart(fig, use_container_width=True)

if any((df_m[c] < 0).any() for c in countries if c in ("Finland", "Lithuania")):
    st.caption(
        "Note: Finland and Lithuania are calculated as balances, so a single "
        "month can come out low or even negative because of linepack changes."
    )

st.subheader("Monthly table (TWh)")
table_m = df_m.copy()
table_m.insert(len(COUNTRY_COLS), "Total", table_m[COUNTRY_COLS].sum(axis=1))
st.dataframe(table_m.style.format("{:.1f}", na_rep="n/a"), use_container_width=True)
st.download_button(
    "Download monthly CSV 📥",
    table_m.round(1).to_csv().encode("utf-8"),
    file_name=f"finbalt_gas_consumption_monthly_{latest}.csv",
    mime="text/csv",
)

st.markdown("---")

# --- Year-on-year by month
st.subheader("Year-on-year change by month")
yoy_country = st.radio("Country:", ["Total"] + COUNTRY_COLS, horizontal=True,
                       key="yoy_country")
has_prev = yoy_prev[yoy_country].notna()
if not has_prev.any():
    st.info("No data a year earlier for the months shown.")
else:
    xs = [m + (" *" if m == latest and yoy_cutoff else "") for m in yoy_cur.index]
    color = COLORS.get(yoy_country, "#444444")
    pct = yoy_pct[yoy_country]
    fig_yoy = go.Figure()
    fig_yoy.add_trace(go.Bar(
        x=xs, y=yoy_prev[yoy_country], name="Year earlier", marker_color="#bdbdbd",
        customdata=[str(pd.Period(m, freq="M") - 12) for m in yoy_cur.index],
        hovertemplate="%{customdata}: %{y:.2f} TWh<extra></extra>"))
    fig_yoy.add_trace(go.Bar(
        x=xs, y=yoy_cur[yoy_country], name="This year", marker_color=color,
        text=[f"{v:+.0f} %" if pd.notna(v) else "" for v in pct],
        textposition="outside", cliponaxis=False,
        customdata=list(zip(yoy_cur.index, [f"{v:+.1f} %" if pd.notna(v) else "n/a"
                                            for v in pct])),
        hovertemplate="%{customdata[0]}: %{y:.2f} TWh (%{customdata[1]})<extra></extra>"))
    fig_yoy.update_layout(barmode="group", template="plotly_white", height=440,
                          hovermode="x unified", legend_title_text="",
                          legend=dict(orientation="h", y=1.1, x=0),
                          xaxis_tickangle=-45)
    fig_yoy.update_yaxes(title_text=f"{yoy_country}, TWh / month", tickformat=".1f")
    fig_yoy.update_xaxes(type="category")
    st.plotly_chart(fig_yoy, use_container_width=True)

    yoy_mode = st.radio("Table shows:", ["Change (%)", "Change (TWh)"],
                        horizontal=True, key="yoy_mode")
    cols = COUNTRY_COLS + ["Total"]
    if yoy_mode == "Change (%)":
        tab = yoy_pct[cols].copy()
        unit_fmt, scale = "{:+.0f} %", 25.0
    else:
        tab = (yoy_cur[cols] - yoy_prev[cols]).copy()
        unit_fmt, scale = "{:+.2f}", 0.5
    yoy_place = temp_place(yoy_country)
    tab["Temp Δ (°C)"] = yoy_tdiff[yoy_place]
    tab = tab[has_prev]
    tab.index = [m + (" *" if m == latest and yoy_cutoff else "") for m in tab.index]
    tab.index.name = "Month"

    def shade(v, scale):
        """Orange for more gas than a year earlier, blue for less."""
        if pd.isna(v):
            return ""
        a = min(abs(v) / scale, 1) * 0.55
        rgb = "235,104,52" if v > 0 else "42,120,214"
        return f"background-color: rgba({rgb},{a:.2f})"

    def shade_temp(v):
        """Blue when colder than a year earlier, orange when warmer."""
        if pd.isna(v):
            return ""
        a = min(abs(v) / 4, 1) * 0.55
        rgb = "42,120,214" if v < 0 else "235,104,52"
        return f"background-color: rgba({rgb},{a:.2f})"

    styler = tab.style
    style_map = getattr(styler, "map", None) or styler.applymap
    styled = (style_map(lambda v: shade(v, scale), subset=cols))
    styled = (getattr(styled, "map", None) or styled.applymap)(
        shade_temp, subset=["Temp Δ (°C)"])
    styled = styled.format(unit_fmt, subset=cols, na_rep="n/a").format(
        "{:+.1f}", subset=["Temp Δ (°C)"], na_rep="n/a")
    st.dataframe(styled, use_container_width=True)
    notes = ["Each month is compared with the same month a year earlier. "
             f"Temp Δ is the {yoy_place} mean temperature difference: a colder "
             "month usually explains part of a rise in consumption."]
    if yoy_cutoff:
        notes.append(f"* {latest} is incomplete: days 1–{yoy_cutoff} against the "
                     "same days a year earlier.")
    notes.append(f"% change is shown as n/a when the month a year earlier is below "
                 f"{YOY_MIN_BASE} TWh (Finland and Lithuania are balances, so a "
                 "small base gives misleading percentages).")
    st.caption(" ".join(notes))
    yoy_csv = pd.concat({"This year (TWh)": yoy_cur[cols], "Year earlier (TWh)": yoy_prev[cols],
                         "Change (%)": yoy_pct[cols]}, axis=1)[has_prev]
    yoy_csv[f"{yoy_place} temp Δ (°C)"] = yoy_tdiff[yoy_place]
    st.download_button(
        "Download YoY CSV 📥",
        yoy_csv.round(3).to_csv().encode("utf-8"),
        file_name=f"finbalt_gas_consumption_yoy_{latest}.csv",
        mime="text/csv",
    )

st.markdown("---")

# --- Yearly chart
st.subheader("Yearly consumption per country (TWh)")
yearly = monthly.copy()
yearly["Year"] = yearly.index.str[:4]
y = yearly.groupby("Year")[COUNTRY_COLS].sum()


def year_label(yr):
    ytd = int(yr) == last_day.year and last_day < date(last_day.year, 12, 31)
    return f"{yr} YTD" if ytd else yr


y.index = [year_label(i) for i in y.index]
y_total = y.sum(axis=1)

fig_y = go.Figure()
for c in COUNTRY_COLS:
    fig_y.add_trace(go.Bar(x=y.index, y=y[c], name=c, marker_color=COLORS[c],
                           texttemplate="%{y:.1f}", textposition="inside",
                           hovertemplate="%{y:.1f} TWh"))
fig_y.add_trace(go.Scatter(x=y.index, y=y_total, mode="text",
                           text=[f"{v:.1f}" for v in y_total],
                           textposition="top center", showlegend=False,
                           hoverinfo="skip"))
fig_y.update_layout(barmode="stack", template="plotly_white", height=460,
                    legend_title_text="", hovermode="x unified",
                    legend=dict(orientation="h", y=1.08, x=0))
fig_y.update_yaxes(title_text="Consumption (TWh / year)", tickformat=".1f")
fig_y.update_xaxes(type="category")
st.plotly_chart(fig_y, use_container_width=True)

if any("YTD" in str(i) for i in y.index):
    st.caption(f"YTD = from 1 January to {last_day} (latest ENTSOG data).")
    # Like-for-like: the same period (1 January to the same day) a year earlier.
    prev_end = (pd.Timestamp(complete_day) - pd.DateOffset(years=1)).date()
    ytd = daily_c[(daily_c.index >= f"{complete_day.year}-01-01")
                  & (daily_c.index <= complete_day.isoformat())]
    ytd_prev = daily_c[(daily_c.index >= f"{prev_end.year}-01-01")
                       & (daily_c.index <= prev_end.isoformat())]
    if not ytd_prev.empty:
        parts = []
        for c in ["Total"] + COUNTRY_COLS:
            a, b = ytd[c].sum(), ytd_prev[c].sum()
            if b >= YOY_MIN_BASE:
                parts.append(f"{c} {(a - b) / b * 100:+.1f} %")
        st.caption(f"{complete_day.year} YTD vs the same period of {prev_end.year} "
                   f"(1 January to {prev_end:%d %B}): " + ", ".join(parts) + ".")

table_y = y.copy()
table_y.insert(len(COUNTRY_COLS), "Total", y_total)
st.dataframe(table_y.style.format("{:.1f}"), use_container_width=True)
st.download_button(
    "Download yearly CSV 📥",
    table_y.round(1).to_csv().encode("utf-8"),
    file_name=f"finbalt_gas_consumption_yearly_{latest}.csv",
    mime="text/csv",
)

# --- Method and data quality
with st.expander("Method and caveats"):
    st.markdown(
        """
**Gas:** ENTSOG Transparency Platform, indicator *Physical Flow*, daily values
(kWh/d), summed per month and converted to TWh.

- **Estonia, Latvia:** ENTSOG aggregated *Final consumers* exit points
  (`FNC-00037`, `FNC-00205`). Read directly, no calculation.
- **Finland:** no consumption point is reported, so it is a balance:
  Balticconnector (EE→FI) + Hamina LNG + Inkoo LNG − Balticconnector (FI→EE).
  Imatra (Russia) is excluded because the border is closed.
- **Lithuania:** no consumption point is reported, so it is a balance:
  Klaipėda LNG + Kiemenai (LV→LT) + Santaka (PL→LT) + Kotlovka − Kiemenai (LT→LV)
  − Santaka (LT→PL) − Sakiai (LT→RU). Sakiai is Kaliningrad transit and is
  subtracted, not counted as Lithuanian consumption.
- Balances ignore linepack changes, losses and domestic biogas, so individual months
  are approximate.
- The latest month and the current year are incomplete.
- The whole period is re-fetched every evening, so ENTSOG's revisions to old
  days show up the next day.

**Temperature:** daily mean temperature, averaged per month, for one place
as an indicator of the weather, not the temperature of the whole region.
Finland is shown with Helsinki-Vantaa airport (Finnish Meteorological Institute
open data, fmisid 100968, `tday`); the total and the Baltic countries with Riga
(Meteostat, station 26422 in the city centre; gaps in the observations are filled
with model data by Meteostat).
        """
    )

with st.expander("Data quality"):
    st.write(f"Duplicate daily records dropped: {dupes}")
    st.write("Temperature days loaded: " + ", ".join(
        f"{p} {len(t)}" + (f" (through {max(t)})" if t else "") for p, t in temps.items()))
    st.write(source_text(info))
    sub = raw.copy()
    sub["Month"] = sub["day"].str[:7]
    sub = sub[sub["Month"].isin(monthly.tail(months_to_show).index)]
    st.markdown("**Days of data per month and series**")
    st.dataframe(sub.groupby(["Month", "series"]).size().unstack("series").fillna(0).astype(int),
                 use_container_width=True)
    st.markdown("**Monthly TWh per series**")
    st.dataframe(sub.pivot_table(index="Month", columns="series", values="TWh",
                                 aggfunc="sum").fillna(0).style.format("{:.3f}"),
                 use_container_width=True)
