"""Deterministic preprocessing that matches the training notebook 1:1.

Fitted at training time (`fit_preprocessing`), then re-applied at inference
(`transform_preprocessing`) using the exact same fitted objects — no leakage,
no drift, categories & column order pinned.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder

from .schema import (
    COMPANY_SIZE_MAP,
    EXPERIENCE_REPLACE,
    LAST_NEW_JOB_MAP,
    ONEHOT_CATEGORIES,
    ONEHOT_COLUMNS,
    ORDINAL_CATEGORIES,
    RAW_INPUT_COLUMNS,
)


@dataclass
class Preprocessor:
    """All the state we need to fit once and reuse at inference time."""
    company_size_imputer: SimpleImputer
    last_new_job_imputer: SimpleImputer
    enrolled_uni_imputer: SimpleImputer
    experience_imputer: SimpleImputer
    ordinal_encoders: Dict[str, OrdinalEncoder]
    onehot_encoder: OneHotEncoder
    final_columns: List[str]  # exact column order the model expects


def _base_clean(df: pd.DataFrame) -> pd.DataFrame:
    """The pre-imputation cleaning that both fit and transform need."""
    df = df.copy()

    # Drop columns the model doesn't use (may be missing at inference).
    for col in ("enrollee_id", "city"):
        if col in df.columns:
            df.drop(columns=col, inplace=True)

    # Object-column fillnas from the notebook.
    if "company_type" in df.columns:
        df["company_type"] = df["company_type"].fillna("Other")
    if "gender" in df.columns:
        df["gender"] = df["gender"].fillna("Other")
    if "major_discipline" in df.columns:
        df["major_discipline"] = df["major_discipline"].fillna("Other")
    if "education_level" in df.columns:
        df["education_level"] = df["education_level"].fillna("Other")

    # Rank maps.
    if "company_size" in df.columns:
        df["company_size"] = df["company_size"].map(COMPANY_SIZE_MAP)
    if "last_new_job" in df.columns:
        df["last_new_job"] = df["last_new_job"].map(LAST_NEW_JOB_MAP)

    # experience: replace <1 / >20 then to numeric.
    if "experience" in df.columns:
        df["experience"] = df["experience"].replace(EXPERIENCE_REPLACE)
        df["experience"] = pd.to_numeric(df["experience"], errors="coerce")

    return df


def fit_preprocessing(df_train: pd.DataFrame) -> tuple[pd.DataFrame, Preprocessor]:
    """Fit imputers + encoders on the training frame and return (X_encoded, state)."""
    df = _base_clean(df_train)

    # Numeric imputers (order & strategy identical to notebook).
    company_size_imputer = SimpleImputer(strategy="mean")
    df["company_size"] = company_size_imputer.fit_transform(df[["company_size"]]).ravel()

    last_new_job_imputer = SimpleImputer(strategy="median")
    df["last_new_job"] = last_new_job_imputer.fit_transform(df[["last_new_job"]]).ravel()

    enrolled_uni_imputer = SimpleImputer(strategy="most_frequent")
    df[["enrolled_university"]] = enrolled_uni_imputer.fit_transform(df[["enrolled_university"]])

    experience_imputer = SimpleImputer(strategy="median")
    df["experience"] = experience_imputer.fit_transform(df[["experience"]]).ravel()

    # Ordinal encoders.
    ordinal_encoders: Dict[str, OrdinalEncoder] = {}
    for col, categories in ORDINAL_CATEGORIES.items():
        enc = OrdinalEncoder(
            categories=[categories],
            handle_unknown="use_encoded_value",
            unknown_value=-1,
        )
        df[[col]] = enc.fit_transform(df[[col]])
        ordinal_encoders[col] = enc

    # One-hot encoder with fixed categories (deterministic across fit/transform).
    onehot_encoder = OneHotEncoder(
        categories=[ONEHOT_CATEGORIES[c] for c in ONEHOT_COLUMNS],
        handle_unknown="ignore",
        drop="first",
        sparse_output=False,
    )
    encoded = onehot_encoder.fit_transform(df[ONEHOT_COLUMNS])
    encoded_cols = onehot_encoder.get_feature_names_out(ONEHOT_COLUMNS)
    encoded_df = pd.DataFrame(encoded, columns=encoded_cols, index=df.index)
    df = pd.concat([df.drop(columns=ONEHOT_COLUMNS), encoded_df], axis=1)

    final_columns = df.columns.tolist()

    state = Preprocessor(
        company_size_imputer=company_size_imputer,
        last_new_job_imputer=last_new_job_imputer,
        enrolled_uni_imputer=enrolled_uni_imputer,
        experience_imputer=experience_imputer,
        ordinal_encoders=ordinal_encoders,
        onehot_encoder=onehot_encoder,
        final_columns=final_columns,
    )
    return df, state


def transform_preprocessing(df_raw: pd.DataFrame, state: Preprocessor) -> pd.DataFrame:
    """Apply the exact same steps at inference time."""
    # Ensure every expected raw column exists (fill missing with None → imputed).
    df = df_raw.copy()
    for col in RAW_INPUT_COLUMNS:
        if col not in df.columns:
            df[col] = None

    df = _base_clean(df)

    df["company_size"] = state.company_size_imputer.transform(df[["company_size"]]).ravel()
    df["last_new_job"] = state.last_new_job_imputer.transform(df[["last_new_job"]]).ravel()
    df[["enrolled_university"]] = state.enrolled_uni_imputer.transform(df[["enrolled_university"]])
    df["experience"] = state.experience_imputer.transform(df[["experience"]]).ravel()

    for col, enc in state.ordinal_encoders.items():
        df[[col]] = enc.transform(df[[col]])

    encoded = state.onehot_encoder.transform(df[ONEHOT_COLUMNS])
    encoded_cols = state.onehot_encoder.get_feature_names_out(ONEHOT_COLUMNS)
    encoded_df = pd.DataFrame(encoded, columns=encoded_cols, index=df.index)
    df = pd.concat([df.drop(columns=ONEHOT_COLUMNS), encoded_df], axis=1)

    # Pin the exact column order the model was trained on.
    for col in state.final_columns:
        if col not in df.columns:
            df[col] = 0.0
    df = df[state.final_columns]
    # Model expects float input.
    return df.astype(np.float64)
