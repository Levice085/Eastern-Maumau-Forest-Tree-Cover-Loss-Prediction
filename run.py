import argparse
import json
from pathlib import Path

from src.predictor import Predictor


ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "mau_tree_loss_pipeline.joblib"


def main():
    parser = argparse.ArgumentParser(
        description="Predict tree-cover loss using the saved Mau Forest model."
    )
    parser.add_argument(
        "input_file",
        type=Path,
        help="JSON file containing a list of observations."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results" / "predictions.json"
    )
    args = parser.parse_args()

    try:
        records = json.loads(
            args.input_file.read_text(encoding="utf-8")
        )
        predictor = Predictor(MODEL_PATH)
        result = predictor.predict(records)
    except (OSError, ValueError, OverflowError) as error:
        parser.error(str(error))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2) + "\n",
        encoding="utf-8"
    )

    print(json.dumps(result, indent=2))
    print(f"Saved predictions to: {args.output.resolve()}")


if __name__ == "__main__":
    main()
