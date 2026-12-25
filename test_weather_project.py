from pathlib import Path

import pandas as pd
import pytest

from weather_project import (
    classify_weather,
    chronological_split,
    load_weather_data,
    temperature_features,
)


DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "seattle-weather.csv"


def test_dataset_is_complete_ordered_and_derived_features_are_correct():
    data = load_weather_data(DATA_PATH)

    assert len(data) == 1461
    assert data["date"].is_monotonic_increasing
    assert not data.isna().any().any()
    assert data["date"].is_unique
    assert set(data["weather"]) == {"drizzle", "fog", "rain", "snow", "sun"}
    assert (data["temp_range"] == data["temp_max"] - data["temp_min"]).all()
    assert data.loc[data["date"].dt.month.eq(1), "season"].eq("Winter").all()


def test_chronological_split_keeps_latest_dates_for_test():
    data = load_weather_data(DATA_PATH)

    train, test = chronological_split(data)

    assert train["date"].max() < test["date"].min()
    assert len(train) + len(test) == len(data)


def test_loader_rejects_duplicate_dates(tmp_path):
    path = tmp_path / "duplicate.csv"
    path.write_text(
        "date,precipitation,temp_max,temp_min,wind,weather\n"
        "2012-01-01,0,10,5,2,sun\n2012-01-01,1,9,4,3,rain\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="duplicate"):
        load_weather_data(path)


def test_temperature_features_use_only_prior_observations():
    data = pd.DataFrame({
        "date": pd.date_range("2020-01-01", periods=40),
        "temp_max": range(40),
    })

    features = temperature_features(data)

    assert features.iloc[0]["temp_max"] == 30
    assert features.iloc[0]["lag_1"] == 29
    assert features.iloc[0]["lag_7"] == 23
    assert features.iloc[0]["lag_30"] == 0
    assert features.iloc[0]["rolling_mean_7"] == 26


def test_weather_classifier_returns_expected_macro_metrics():
    data = load_weather_data(DATA_PATH)

    result = classify_weather(data)

    assert set(result["metrics"]) == {
        "Accuracy", "Precision (macro)", "Recall (macro)", "F1-score (macro)"
    }
    assert result["confusion_matrix"].shape == (5, 5)
    assert len(result["actual"]) == len(result["predicted"])
