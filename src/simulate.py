from pathlib import Path
import pandas as pd
import numpy as np

# =========================
# EXPERIMENT SETTINGS
# =========================
TOTAL_USERS = 20000
SPLIT_RATIO = 0.5
CONTROL_RETENTION = 0.32
VARIANT_RETENTION = 0.35
RANDOM_SEED = 42

OUTPUTS_DIR = Path("outputs")


def generate_retention(df: pd.DataFrame) -> None:
    control_mask = df["group"] == "control"
    variant_mask = df["group"] == "variant"

    df.loc[control_mask, "day1_retention"] = (
        np.random.uniform(0.0, 1.0, control_mask.sum()) < CONTROL_RETENTION
    ).astype(int)

    df.loc[variant_mask, "day1_retention"] = (
        np.random.uniform(0.0, 1.0, variant_mask.sum()) < VARIANT_RETENTION
    ).astype(int)


def generate_users() -> pd.DataFrame:
    user_ids = range(1, TOTAL_USERS + 1)

    groups = np.random.choice(
        ["control", "variant"],
        size=TOTAL_USERS,
        p=[SPLIT_RATIO, 1 - SPLIT_RATIO],
    )

    df = pd.DataFrame({
        "user_id": user_ids,
        "group": groups,
        "day1_retention": 0,
    })

    generate_retention(df)
    return df


def ensure_output_dir() -> None:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)


if __name__ == "__main__":
    np.random.seed(RANDOM_SEED)
    ensure_output_dir()

    df = generate_users()
    output_path = OUTPUTS_DIR / "ab_test_results.csv"
    df.to_csv(output_path, index=False)

    print(f"Saved simulated data to {output_path}")
