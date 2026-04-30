"""
Exploratory data analysis for GlobalWeatherRepository.csv — plots for notebooks or Streamlit.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from data_pipeline import FEATURE_COLS, clean, load_raw

PROJECT_ROOT = Path(__file__).resolve().parent
FIG_DIR = PROJECT_ROOT / "figures" / "eda"

SAMPLE_COLS = [
    "temperature_celsius",
    "humidity",
    "pressure_mb",
    "wind_kph",
    "precip_mm",
    "cloud",
    "feels_like_celsius",
    "uv_index",
]


def load_clean_dataframe(csv_path: Path | None = None) -> pd.DataFrame:
    return clean(load_raw(csv_path))


def plot_temperature_distribution(df: pd.DataFrame, ax: plt.Axes | None = None):
    fig = ax.figure if ax is not None else plt.figure(figsize=(9, 5))
    if ax is None:
        ax = fig.add_subplot(1, 1, 1)
    sns.histplot(df["temperature_celsius"].dropna(), kde=True, bins=60, ax=ax, color="steelblue")
    ax.set_title("Distribution of temperature (°C)")
    ax.set_xlabel("temperature_celsius")
    ax.set_ylabel("count")
    return fig


def plot_correlation_heatmap(df: pd.DataFrame, ax: plt.Axes | None = None):
    cols = [c for c in SAMPLE_COLS if c in df.columns]
    corr = df[cols].corr()
    fig = ax.figure if ax is not None else plt.figure(figsize=(10, 8))
    if ax is None:
        ax = fig.add_subplot(1, 1, 1)
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
    ax.set_title("Correlation heatmap (numeric weather features)")
    return fig


def plot_city_temperature_timeseries(
    df: pd.DataFrame,
    city: str,
    ax: plt.Axes | None = None,
    max_points: int = 3000,
):
    sub = df.loc[df["location_name"] == city].sort_values("last_updated")
    if len(sub) > max_points:
        sub = sub.iloc[-max_points:]
    fig = ax.figure if ax is not None else plt.figure(figsize=(11, 4))
    if ax is None:
        ax = fig.add_subplot(1, 1, 1)
    ax.plot(sub["last_updated"], sub["temperature_celsius"], lw=0.8)
    ax.set_title(f"Temperature over time — {city}")
    ax.set_xlabel("last_updated")
    ax.set_ylabel("°C")
    ax.tick_params(axis="x", rotation=25)
    fig.tight_layout()
    return fig


def plot_top_countries_avg_temp(df: pd.DataFrame, top_n: int = 15, ax: plt.Axes | None = None):
    by_c = df.groupby("country")["temperature_celsius"].mean().sort_values(ascending=False).head(top_n)
    fig = ax.figure if ax is not None else plt.figure(figsize=(10, 6))
    if ax is None:
        ax = fig.add_subplot(1, 1, 1)
    sns.barplot(x=by_c.values, y=by_c.index, ax=ax, hue=by_c.index, palette="viridis", legend=False)
    ax.set_title(f"Mean temperature by country (top {top_n})")
    ax.set_xlabel("Mean °C")
    fig.tight_layout()
    return fig


def plot_humidity_vs_temperature(df: pd.DataFrame, sample: int = 8000, ax: plt.Axes | None = None):
    d = df
    if len(d) > sample:
        d = d.sample(sample, random_state=42)
    fig = ax.figure if ax is not None else plt.figure(figsize=(8, 6))
    if ax is None:
        ax = fig.add_subplot(1, 1, 1)
    sc = ax.scatter(
        d["temperature_celsius"],
        d["humidity"],
        c=d["cloud"],
        cmap="magma",
        alpha=0.35,
        s=8,
    )
    plt.colorbar(sc, ax=ax, label="cloud %")
    ax.set_title("Humidity vs temperature (colored by cloud cover)")
    ax.set_xlabel("temperature_celsius")
    ax.set_ylabel("humidity %")
    fig.tight_layout()
    return fig


def plot_condition_counts(df: pd.DataFrame, top_n: int = 15, ax: plt.Axes | None = None):
    vc = df["condition_text"].value_counts().head(top_n)
    fig = ax.figure if ax is not None else plt.figure(figsize=(10, 6))
    if ax is None:
        ax = fig.add_subplot(1, 1, 1)
    sns.barplot(x=vc.values, y=vc.index, ax=ax, hue=vc.index, palette="crest", legend=False)
    ax.set_title(f"Weather conditions (top {top_n} categories)")
    ax.set_xlabel("count")
    fig.tight_layout()
    return fig


def plot_latitude_vs_temperature(df: pd.DataFrame, sample: int = 12000, ax: plt.Axes | None = None):
    d = df
    if len(d) > sample:
        d = d.sample(sample, random_state=1)
    fig = ax.figure if ax is not None else plt.figure(figsize=(9, 5))
    if ax is None:
        ax = fig.add_subplot(1, 1, 1)
    hb = ax.hexbin(
        d["latitude"],
        d["temperature_celsius"],
        gridsize=45,
        cmap="YlOrRd",
        mincnt=1,
    )
    plt.colorbar(hb, ax=ax, label="count")
    ax.set_title("Latitude vs temperature (hexbin density)")
    ax.set_xlabel("latitude")
    ax.set_ylabel("temperature_celsius")
    fig.tight_layout()
    return fig


def plot_wind_distribution(df: pd.DataFrame, ax: plt.Axes | None = None):
    fig = ax.figure if ax is not None else plt.figure(figsize=(9, 4))
    if ax is None:
        ax = fig.add_subplot(1, 1, 1)
    sns.histplot(df["wind_kph"].dropna(), bins=50, kde=True, ax=ax, color="darkgreen")
    ax.set_title("Wind speed distribution (km/h)")
    ax.set_xlabel("wind_kph")
    fig.tight_layout()
    return fig


def run_all_plots_and_save(df: pd.DataFrame, out_dir: Path | None = None, city: str = "London"):
    out = out_dir or FIG_DIR
    out.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    plots = [
        ("01_temperature_distribution.png", lambda: plot_temperature_distribution(df)),
        ("02_correlation_heatmap.png", lambda: plot_correlation_heatmap(df)),
        ("03_city_timeseries.png", lambda: plot_city_temperature_timeseries(df, city)),
        ("04_country_mean_temp.png", lambda: plot_top_countries_avg_temp(df)),
        ("05_humidity_vs_temp.png", lambda: plot_humidity_vs_temperature(df)),
        ("06_condition_counts.png", lambda: plot_condition_counts(df)),
        ("07_latitude_vs_temp.png", lambda: plot_latitude_vs_temperature(df)),
        ("08_wind_distribution.png", lambda: plot_wind_distribution(df)),
    ]
    for fname, fn in plots:
        fig = fn()
        path = out / fname
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print("Saved", path)


def print_summary_stats(df: pd.DataFrame):
    print("Rows:", len(df))
    print("Locations:", df["location_name"].nunique())
    print("Date range:", df["last_updated"].min(), "->", df["last_updated"].max())
    print("\nNumeric summary (selected):")
    print(df[FEATURE_COLS].describe().T.to_string())


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=Path, default=None)
    ap.add_argument("--city", default="London", help="City for time-series plot")
    ap.add_argument("--out", type=Path, default=FIG_DIR)
    args = ap.parse_args()

    print("Loading and cleaning...")
    dfc = load_clean_dataframe(args.csv)
    print_summary_stats(dfc)
    run_all_plots_and_save(dfc, out_dir=args.out, city=args.city)
