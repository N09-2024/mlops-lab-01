from pathlib import Path
from typing import Final


import numpy as np
import pandas as pd

ROOT: Final[Path] = Path(__file__).resolve().parents[1]
DATA_DIR: Final[Path] = ROOT / "data"
RAW_PATH: Final[Path] = DATA_DIR / "raw.csv"


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))



def generate_churn_dataset(n: int, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)


    tenure_months = rng.integers(low=1, high=60, size=n)
    num_complaints = rng.poisson(lam=1.2, size=n)
    avg_session_minutes = rng.normal(loc=35, scale=12, size=n)
    avg_session_minutes = np.clip(avg_session_minutes, 1, 120)


    plan_type = rng.choice(
        ["basic", "premium"],
        size=n,
        p=[0.72, 0.28],
    )
    region = rng.choice(
        ["NA", "EU", "AF", "AS"],
        size=n,
        p=[0.25, 0.30, 0.25, 0.20],
    )


    base_logit = (
        1.2
        + 0.55 * num_complaints
        - 0.03 * tenure_months
        - 0.02 * avg_session_minutes
        + np.where(plan_type == "premium", -0.35, 0.0)
    )


    base_logit += np.where(region == "EU", -0.05, 0.0)
    base_logit += np.where(region == "AF", 0.08, 0.0)


    churn_proba = sigmoid(base_logit)


    churn = rng.binomial(n=1, p=churn_proba, size=n)


    df = pd.DataFrame(
        {
            "tenure_months": tenure_months,
            "num_complaints": num_complaints,
            "avg_session_minutes": np.round(avg_session_minutes, 2),
            "plan_type": plan_type,
            "region": region,
            "churn": churn,
        }
    )


    return df



def main(n: int = 1200, seed: int = 42) -> None:

    DATA_DIR.mkdir(parents=True, exist_ok=True)


    df = generate_churn_dataset(n=n, seed=seed)
    df.to_csv(RAW_PATH, index=False)


    print(
        f"[OK] Dataset généré : {RAW_PATH} "
        f"(rows={len(df)}, seed={seed})"
    )



if __name__ == "__main__":
    main()