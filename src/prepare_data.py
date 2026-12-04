from __future__ import annotations
from pathlib import Path
from typing import Final


import json
import pandas as pd


ROOT: Final[Path] = Path(__file__).resolve().parents[1]
DATA_DIR: Final[Path] = ROOT / "data"
RAW_PATH: Final[Path] = DATA_DIR / "raw.csv"
PROCESSED_PATH: Final[Path] = DATA_DIR / "processed.csv"
TRAIN_STATS_PATH: Final[Path] = ROOT / "registry" / "train_stats.json"


def data_quality_checks(df: pd.DataFrame) -> None:
    expected = {
        "tenure_months",
        "num_complaints",
        "avg_session_minutes",
        "plan_type",
        "region",
        "churn",
    }


    missing = expected - set(df.columns)
    if missing:
        raise ValueError(f"Colonnes manquantes dans le dataset : {missing}")


    null_rate = df.isna().mean().to_dict()
    too_null = {name: rate for name, rate in null_rate.items() if rate > 0.05}
    if too_null:
        raise ValueError(
            "Trop de valeurs manquantes (> 5 %) pour les colonnes : "
            f"{too_null}"
        )


    if not pd.api.types.is_numeric_dtype(df["tenure_months"]):
        raise ValueError("La colonne 'tenure_months' doit être numérique.")


    if not pd.api.types.is_numeric_dtype(df["num_complaints"]):
        raise ValueError("La colonne 'num_complaints' doit être numérique.")


    if not pd.api.types.is_numeric_dtype(df["avg_session_minutes"]):
        raise ValueError("La colonne 'avg_session_minutes' doit être numérique.")



def clean_raw_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()


    df["avg_session_minutes"] = df["avg_session_minutes"].clip(lower=0.0)


    df["plan_type"] = (
        df["plan_type"]
        .astype(str)
        .str.lower()
        .str.strip()
    )


    df["region"] = (
        df["region"]
        .astype(str)
        .str.upper()
        .str.strip()
    )


    return df



def compute_numeric_stats(
    df: pd.DataFrame,
    numeric_cols: list[str],
) -> dict[str, dict[str, float]]:
    stats: dict[str, dict[str, float]] = {}


    for col in numeric_cols:
        mean_value = float(df[col].mean())
        std_value = float(df[col].std(ddof=1) or 1.0)


        stats[col] = {
            "mean": mean_value,
            "std": std_value,
        }


    return stats



def main() -> None:
    if not RAW_PATH.exists():
        raise FileNotFoundError(
            f"Fichier brut introuvable : {RAW_PATH}. "
            "Exécutez d'abord le script de génération."
        )

    print("[INFO] Préparation des données en cours")
    df_raw = pd.read_csv(
        RAW_PATH,
        keep_default_na=False,
        na_values=[""],
    )


    df_clean = clean_raw_data(df_raw)
    data_quality_checks(df_clean)


    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df_clean.to_csv(PROCESSED_PATH, index=False)


    print(f"[OK] Fichier prétraité généré : {PROCESSED_PATH}")
    




if __name__ == "__main__":
    main()