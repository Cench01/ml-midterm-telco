"""Признаки и подготовка сырых столбцов Telco для итогового Pipeline."""
import numpy as np
import pandas as pd

ADDONS = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]
NUM_COLS = ["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen", "no_bill_yet",
            "n_addons", "avg_paid_per_month", "price_change", "has_family", "auto_pay",
            "new_customer", "is_monthly", "has_fiber"]
CAT_COLS = ["gender", "Partner", "Dependents", "PhoneService", "MultipleLines", "InternetService"] + ADDONS + \
           ["Contract", "PaperlessBilling", "PaymentMethod"]


def make_features(d):
    """Новые признаки из столбцов той же строки: ничего не учится на данных."""
    d = d.copy()
    d["n_addons"] = (d[ADDONS] == "Yes").sum(axis=1)
    d["avg_paid_per_month"] = d["TotalCharges"] / d["tenure"].clip(lower=1)
    d["price_change"] = d["MonthlyCharges"] - d["avg_paid_per_month"]
    d["has_family"] = ((d["Partner"] == "Yes") | (d["Dependents"] == "Yes")).astype(int)
    d["auto_pay"] = d["PaymentMethod"].str.contains("automatic").astype(int)
    d["new_customer"] = (d["tenure"] <= 6).astype(int)
    d["is_monthly"] = (d["Contract"] == "Month-to-month").astype(int)
    d["has_fiber"] = (d["InternetService"] == "Fiber optic").astype(int)
    return d


def prepare_raw(d):
    """Сырые столбцы клиента (без customerID и Churn) -> таблица признаков для модели.

    Правило очистки из раздела 1: пустая сумма у нового клиента (tenure = 0) означает «платежей не было»
    (0 и флаг no_bill_yet). Пустая сумма у остальных остаётся пропуском: его заполнит медиана внутри модели.
    """
    d = d.copy()
    d["TotalCharges"] = pd.to_numeric(d["TotalCharges"], errors="coerce")
    d["no_bill_yet"] = ((d["tenure"] == 0) & d["TotalCharges"].isna()).astype(int)
    d.loc[d["no_bill_yet"] == 1, "TotalCharges"] = 0.0
    return make_features(d)[NUM_COLS + CAT_COLS]
