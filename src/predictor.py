import math
from numbers import Real

import joblib
import pandas as pd
class Predictor:
    def __init__(self, model_path):
        self._model = joblib.load(model_path)
        self._feature_columns = list(self._model.feature_names_in_)

    def _validate(self, records):
        """Check incoming observations and return a dataframe."""
        if not isinstance(records, list) or not records:
            raise ValueError("Provide a non-empty list of observations.")

        required = set(self._feature_columns)

        for row_number, record in enumerate(records, start=1):
            if not isinstance(record, dict):
                raise ValueError(
                    f"Observation {row_number} must be a dictionary."
                )

            missing = required - set(record)
            extra = set(record) - required

            if missing or extra:
                raise ValueError(
                    f"Observation {row_number}: "
                    f"missing features {sorted(missing)}; "
                    f"unexpected features {sorted(extra)}."
                )

            for feature, value in record.items():
                if isinstance(value, bool) or not isinstance(value, Real):
                    raise ValueError(
                        f"Observation {row_number}: {feature} must be numeric."
                    )

                if not math.isfinite(value):
                    raise ValueError(
                        f"Observation {row_number}: {feature} must be finite."
                    )

                if feature.startswith(("NDVI_", "NDMI_")):
                    if not -1 <= value <= 1:
                        raise ValueError(
                            f"{feature} must be between -1 and 1."
                        )

        # Match the feature order used during training.
        return pd.DataFrame(records, columns=self._feature_columns)

    def predict(self, records):
        """Validate observations and generate tree-loss predictions."""
        X = self._validate(records)
        predictions = self._model.predict(X)

        return {
            "predictions": predictions.astype(int).tolist(),
            "count": len(predictions)
        }
