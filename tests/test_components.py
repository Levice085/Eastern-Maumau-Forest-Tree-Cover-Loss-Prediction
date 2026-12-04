#Creating the test file
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.predictor import Predictor
from src.preprocessing import Preprocessor


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def predictor():
    return Predictor(ROOT / "models" / "mau_tree_loss_pipeline.joblib")


@pytest.fixture
def records():
    return json.loads(
        (ROOT / "tests" / "valid_records.json").read_text(encoding="utf-8")
    )


def test_valid_predictions(predictor, records):
    # Expected predictions come from your verified demonstration.
    result = predictor.predict(records)
    assert result == {"predictions": [0, 1, 0], "count": 3}


def test_missing_feature_rejected(predictor, records):
    record = records[0].copy()
    record.pop("NDVI_2024")

    with pytest.raises(ValueError, match="NDVI_2024"):
        predictor.predict([record])


@pytest.mark.parametrize(
    "bad_value", ["invalid", float("nan"), float("inf"), True]
)
def test_invalid_values_rejected(predictor, records, bad_value):
    record = records[0].copy()
    record["NDVI_2024"] = bad_value

    with pytest.raises(ValueError):
        predictor.predict([record])


def test_preprocessor_selects_features_in_order():
    # Small artificial data for testing code behaviour.
    data = pd.DataFrame({
        "loss_2025": [0, 1],
        "NDMI_2024": [0.1, 0.3],
        "NDVI_2024": [0.4, 0.8]
    })

    preprocessing = Preprocessor(
        ["NDVI_2024", "NDMI_2024"], scale=False
    ).build()

    result = preprocessing.fit_transform(data)

    # Target excluded; predictor order matches our configuration.
    np.testing.assert_allclose(
        result,
        [[0.4, 0.1], [0.8, 0.3]]
    )


def test_scaler_uses_training_statistics():
    training = pd.DataFrame({"NDVI_2024": [0.2, 0.6]})
    new_data = pd.DataFrame({"NDVI_2024": [0.8]})

    preprocessing = Preprocessor(
        ["NDVI_2024"], scale=True
    ).build()

    preprocessing.fit(training)
    result = preprocessing.transform(new_data)

    # Training mean = 0.4 and standard deviation = 0.2.
    # Therefore the new value becomes (0.8 - 0.4) / 0.2 = 2.
    np.testing.assert_allclose(result, [[2.0]])
