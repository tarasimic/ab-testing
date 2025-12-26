from pathlib import Path
import json
import pandas as pd
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUTS_DIR = BASE_DIR / "outputs"
DATA_FILE = OUTPUTS_DIR / "ab_test_results.csv"


def validate_data(df: pd.DataFrame) -> None:
    allowed_groups = {"control", "variant"}
    if set(df["group"].unique()) != allowed_groups:
        raise ValueError("Unexpected groups found")

    if not set(df["day1_retention"].unique()).issubset({0, 1}):
        raise ValueError("day1_retention must be 0 or 1")

    if df.isna().any().any():
        raise ValueError("Dataset contains NaN values")


def compute_retention(df: pd.DataFrame):
    control = df.loc[df["group"] == "control", "day1_retention"].mean()
    variant = df.loc[df["group"] == "variant", "day1_retention"].mean()
    uplift = variant - control
    return control, variant, uplift


def bootstrap_once(control_values, variant_values) -> float:
    control_sample = np.random.choice(control_values, len(control_values), replace=True)
    variant_sample = np.random.choice(variant_values, len(variant_values), replace=True)
    return variant_sample.mean() - control_sample.mean()


def bootstrap_distribution(control_values, variant_values, n=5000):
    return np.array([
        bootstrap_once(control_values, variant_values)
        for _ in range(n)
    ])


if __name__ == "__main__":
    df = pd.read_csv(DATA_FILE)
    validate_data(df)

    control_ret, variant_ret, uplift = compute_retention(df)

    control_values = df.loc[df["group"] == "control", "day1_retention"].to_numpy()
    variant_values = df.loc[df["group"] == "variant", "day1_retention"].to_numpy()

    np.random.seed(42)
    diffs = bootstrap_distribution(control_values, variant_values, n=5000)

    ci_low, ci_high = np.percentile(diffs, [2.5, 97.5])
    decision = "SHIP" if ci_low > 0 else "DON'T SHIP YET"

    print(f"Control Day-1 retention: {control_ret:.2%}")
    print(f"Variant Day-1 retention: {variant_ret:.2%}")
    print(f"Uplift: {uplift:.2%}")
    print(f"95% CI: [{ci_low:.2%}, {ci_high:.2%}]")
    print(f"Decision: {decision}")

    results = {
        "metric": "day1_retention",
        "control_retention": float(control_ret),
        "variant_retention": float(variant_ret),
        "uplift": float(uplift),
        "confidence_interval_95": {
            "low": float(ci_low),
            "high": float(ci_high),
        },
        "decision": decision,
        "bootstrap_iterations": 5000,
        "random_seed": 42,
        "data_file": "outputs/ab_test_results.csv",
    }

    output_path = OUTPUTS_DIR / "analysis_results.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"Saved analysis results to {output_path}")
