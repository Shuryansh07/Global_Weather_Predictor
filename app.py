"""
Streamlit dashboard: EDA views and LSTM test-set forecasts for a selected city.
Run from project root:  streamlit run app.py
"""
from __future__ import annotations

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from data_pipeline import (
    ARTIFACTS_DIR,
    DEFAULT_LOOKBACK,
    MODELS_DIR,
    RAW_CSV,
    build_test_predictions_celsius,
    list_eligible_cities,
    operational_forecast,
    run_pipeline,
)
from eda import (
    load_clean_dataframe,
    plot_condition_counts,
    plot_correlation_heatmap,
    plot_humidity_vs_temperature,
    plot_latitude_vs_temperature,
    plot_city_temperature_timeseries,
    plot_temperature_distribution,
    plot_top_countries_avg_temp,
    plot_wind_distribution,
)

st.set_page_config(page_title="Weather LSTM", layout="wide")
st.title("Global weather: EDA + LSTM forecast (test set)")

@st.cache_data
def get_clean_df():
    if not RAW_CSV.exists():
        return None
    return load_clean_dataframe(RAW_CSV)


@st.cache_data
def eligible_cities_list():
    df = get_clean_df()
    if df is None:
        return []
    return list_eligible_cities(df, min_rows=DEFAULT_LOOKBACK + 50)


def main():
    df = get_clean_df()
    if df is None:
        st.error(f"Place **GlobalWeatherRepository.csv** next to the scripts (expected at `{RAW_CSV}`).")
        return

    eligible = eligible_cities_list()
    default_city = "London" if "London" in eligible else (eligible[0] if eligible else "London")

    with st.sidebar:
        st.header("Data")
        st.caption(f"{len(df):,} rows · {df['location_name'].nunique()} locations")
        city = st.selectbox("City (for model & time series)", options=eligible or [default_city], index=0)
        st.divider()
        st.header("LSTM training")
        epochs = st.slider("Epochs (new training)", 5, 80, 25, 5)
        lookback = st.number_input("Lookback steps", min_value=12, max_value=96, value=DEFAULT_LOOKBACK, step=4)
        train_btn = st.button("Train / retrain model for selected city", type="primary")

    if train_btn:
        with st.spinner("Training — this may take a few minutes..."):
            try:
                out = run_pipeline(city=city, lookback=int(lookback), epochs=int(epochs), csv_path=RAW_CSV)
                st.success(f"Saved model. Test MAE (scaled): {out['test_mae_scaled']:.5f}")
            except Exception as e:
                st.error(str(e))

    tab_eda, tab_model, tab_predictor = st.tabs(["EDA", "LSTM forecast", "Weather Predictor"])

    with tab_eda:
        st.subheader("Exploratory analysis")
        st.markdown(
            """
Eight views: temperature distribution, feature correlations, **city** temperature history,
mean temperature by country, humidity vs temperature, condition categories, latitude vs temperature,
and wind distribution.
"""
        )
        c1, c2 = st.columns(2)
        with c1:
            fig = plot_temperature_distribution(df)
            st.pyplot(fig)
            plt.close(fig)
        with c2:
            fig = plot_correlation_heatmap(df)
            st.pyplot(fig)
            plt.close(fig)

        c3, c4 = st.columns(2)
        with c3:
            fig = plot_city_temperature_timeseries(df, city)
            st.pyplot(fig)
            plt.close(fig)
        with c4:
            fig = plot_top_countries_avg_temp(df)
            st.pyplot(fig)
            plt.close(fig)

        c5, c6 = st.columns(2)
        with c5:
            fig = plot_humidity_vs_temperature(df)
            st.pyplot(fig)
            plt.close(fig)
        with c6:
            fig = plot_condition_counts(df)
            st.pyplot(fig)
            plt.close(fig)

        c7, c8 = st.columns(2)
        with c7:
            fig = plot_latitude_vs_temperature(df)
            st.pyplot(fig)
            plt.close(fig)
        with c8:
            fig = plot_wind_distribution(df)
            st.pyplot(fig)
            plt.close(fig)

    with tab_model:
        st.subheader("LSTM: next-step temperature on held-out tail")
        stem = city.replace(" ", "_").replace("/", "-")
        meta_path = ARTIFACTS_DIR / f"meta_{stem}.json"
        model_path = MODELS_DIR / f"lstm_{stem}.keras"
        if not meta_path.exists() or not model_path.exists():
            st.info("No trained model for this city yet. Use the sidebar to train.")
        else:
            res = build_test_predictions_celsius(city, csv_path=RAW_CSV)
            if res is None:
                st.warning("Could not build predictions (check city name and data).")
            else:
                y_true, y_pred, times, mae, meta = res
                st.metric("Test MAE (°C)", f"{mae:.3f}")
                st.caption(
                    f"Lookback={meta['lookback']} · sequences trained on past steps to predict the next reading."
                )
                fig, ax = plt.subplots(figsize=(12, 4))
                t = pd.to_datetime(times)
                ax.plot(t, y_true, label="Actual", lw=1.2)
                ax.plot(t, y_pred, label="LSTM (1-step)", lw=1.0, alpha=0.9)
                ax.set_title(f"Test period — {city}")
                ax.set_ylabel("°C")
                ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
                ax.legend()
                fig.autofmt_xdate()
                fig.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

    with tab_predictor:
        st.subheader("Weather Predictor - today's snapshot + forward outlook")
        st.markdown(
            """
Uses the **saved LSTM** for the selected city: the latest row in the CSV is treated as **current conditions**,
then the model forecasts the **next observation** and (optionally) further steps by rolling the window forward
(**autoregressive** — uncertainty grows with horizon). Times are spaced using the **median gap** between your
city’s historical rows (often ~1 hour), so “~24 h ahead” is about that many steps.
"""
        )
        stem = city.replace(" ", "_").replace("/", "-")
        meta_path = ARTIFACTS_DIR / f"meta_{stem}.json"
        model_path = MODELS_DIR / f"lstm_{stem}.keras"
        if not meta_path.exists() or not model_path.exists():
            st.info("Train a model for this city in the sidebar first, then return here.")
        else:
            horizon = st.slider(
                "Approximate forecast horizon (hours ahead)",
                min_value=1,
                max_value=72,
                value=24,
                help="Maps to a number of LSTM steps using the city’s typical spacing between readings.",
            )
            fc = operational_forecast(city, csv_path=RAW_CSV, horizon_hours=float(horizon))
            if fc is None:
                st.warning("Could not build a forecast (check that the CSV has enough rows for this city).")
            else:
                med = fc["median_step"]
                med_str = (
                    f"{med.total_seconds() / 60:.0f} min"
                    if med.total_seconds() < 3600
                    else f"{med.total_seconds() / 3600:.1f} h"
                )
                st.caption(
                    f"Typical spacing between rows for **{city}**: ~{med_str} · "
                    f"using **{fc['steps_used']}** step(s) for ~{horizon} h."
                )
                c_a, c_b, c_c = st.columns(3)
                with c_a:
                    st.metric(
                        "Latest in data (°C)",
                        f"{fc['last_temperature_c']:.1f}",
                        help="Most recent `temperature_celsius` for this city in the file.",
                    )
                with c_b:
                    st.metric(
                        "Next reading forecast (°C)",
                        f"{fc['next_reading']['temperature_c']:.1f}",
                    )
                with c_c:
                    st.metric(
                        "Next reading at (local)",
                        fc["next_reading"]["forecast_time"].strftime("%Y-%m-%d %H:%M"),
                    )
                if fc.get("last_condition"):
                    st.write(f"**Latest condition (from data):** {fc['last_condition']}")
                st.write(
                    f"**Latest observation time:** {fc['last_obs_time'].strftime('%Y-%m-%d %H:%M')}"
                )

                fts = [pd.Timestamp(x["forecast_time"]) for x in fc["forecasts"]]
                temps = [x["temperature_c"] for x in fc["forecasts"]]
                fig, ax = plt.subplots(figsize=(12, 4))
                ax.axvline(fc["last_obs_time"], color="gray", ls="--", lw=1, label="Last obs.")
                ax.scatter([fc["last_obs_time"]], [fc["last_temperature_c"]], c="green", s=60, zorder=5, label="Latest actual")
                ax.plot(fts, temps, "o-", lw=1.2, markersize=3, label="LSTM roll-forward")
                ax.set_ylabel("Temperature (°C)")
                ax.set_xlabel("Time (estimated)")
                ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M"))
                ax.set_title(f"Outlook — {city}")
                ax.legend(loc="best")
                fig.autofmt_xdate()
                fig.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

                with st.expander("Step-by-step values"):
                    st.dataframe(
                        pd.DataFrame(fc["forecasts"])[["forecast_time", "temperature_c"]],
                        use_container_width=True,
                    )

                st.caption(
                    "Not a meteorological service — a demo of learned patterns on this dataset. "
                    "Long horizons rely on repeated one-step predictions and will drift."
                )


if __name__ == "__main__":
    main()
