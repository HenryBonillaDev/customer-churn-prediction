from pathlib import Path

import numpy as np
import pandas as pd

TARGET = "churn"

LEAKAGE_RAW = [
    "Customer Status", "Churn Label", "Churn Score", "Churn Category",
    "Churn Reason", "Satisfaction Score", "CLTV",
]

LEAKAGE = [c.lower().replace(" ", "_") for c in LEAKAGE_RAW]

ADDON_SERVICES = [
    "online_security", "online_backup", "device_protection_plan",
    "premium_tech_support", "streaming_tv", "streaming_movies",
    "streaming_music", "unlimited_data",
]

NUMERIC = [
    "age", "number_of_dependents", "number_of_referrals", "tenure_in_months",
    "avg_monthly_long_distance_charges", "avg_monthly_gb_download",
    "monthly_charge", "total_charges", "total_refunds",
    "total_extra_data_charges", "total_long_distance_charges", "total_revenue",
    "latitude", "longitude", "population",
    "n_servicios_adicionales", "cargo_promedio_historico", "cargo_por_servicio",
    "riesgo_temprano", "log_population", "ingreso_mensual_promedio",
]

CATEGORICAL = [
    "gender", "married", "dependents", "referred_a_friend", "offer",
    "phone_service", "multiple_lines", "internet_service", "internet_type",
    *ADDON_SERVICES, "contract", "paperless_billing", "payment_method",
]

RAW_INPUTS = [c for c in NUMERIC + CATEGORICAL if c not in {
    "n_servicios_adicionales", "cargo_promedio_historico", "cargo_por_servicio",
    "riesgo_temprano", "log_population", "ingreso_mensual_promedio",
}]


def snake(col: str) -> str:
    return col.strip().lower().replace(" ", "_")


def load_and_integrate(raw_dir) -> pd.DataFrame:
    raw = Path(raw_dir)
    read = lambda name: pd.read_excel(raw / f"Telco_customer_churn_{name}.xlsx")

    services = read("services").drop(columns=["Count", "Quarter"])
    demographics = read("demographics").drop(columns=["Count", "Under 30", "Senior Citizen"])
    location = read("location").drop(columns=["Count", "Country", "State", "Lat Long"])
    population = read("population").drop(columns=["ID"])
    status = read("status")[["Customer ID", "Churn Value", *LEAKAGE_RAW]]

    df = (
        services
        .merge(demographics, on="Customer ID", how="inner", validate="1:1", suffixes=("", "_demo"))
        .merge(location, on="Customer ID", how="inner", validate="1:1")
        .merge(population, on="Zip Code", how="left", validate="m:1")
        .merge(status, on="Customer ID", how="inner", validate="1:1")
    )
    df = df.drop(columns=[c for c in df.columns if c.endswith("_demo")])
    df.columns = [snake(c) for c in df.columns]
    return df.rename(columns={"churn_value": TARGET})


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["offer"] = df["offer"].fillna("Sin oferta")
    df.loc[df["internet_service"] == "No", "internet_type"] = "Sin internet"
    df = df.drop_duplicates(subset="customer_id")
    return df


def add_features(X: pd.DataFrame) -> pd.DataFrame:
    X = X.copy()
    tenure = X["tenure_in_months"].clip(lower=1)
    X["n_servicios_adicionales"] = (X[ADDON_SERVICES] == "Yes").sum(axis=1)
    X["cargo_promedio_historico"] = X["total_charges"] / tenure
    X["cargo_por_servicio"] = X["monthly_charge"] / (1 + X["n_servicios_adicionales"])
    X["riesgo_temprano"] = ((X["contract"] == "Month-to-Month") & (X["tenure_in_months"] <= 12)).astype(int)
    X["log_population"] = np.log1p(X["population"])
    X["ingreso_mensual_promedio"] = X["total_revenue"] / tenure
    return X[NUMERIC + CATEGORICAL]
