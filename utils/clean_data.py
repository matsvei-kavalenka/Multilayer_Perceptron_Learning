import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import MinMaxScaler, StandardScaler


def _impute_missing(df: pd.DataFrame) -> pd.DataFrame:
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()

    for col in categorical_cols:
        if df[col].isna().any():
            mode_val = df[col].mode()
            if not mode_val.empty:
                df[col] = df[col].fillna(mode_val.iloc[0])


    for col in numeric_cols:
        if not df[col].isna().any():
            continue
        fill_value = df[col].median()
        df[col] = df[col].fillna(fill_value)

    return df


def clean_data(
    df: pd.DataFrame,
) -> pd.DataFrame:
    df = df.drop_duplicates()

    df = _impute_missing(df)

    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        outliers = ((df[col] < lower) | (df[col] > upper)).sum()
        if outliers > 0:
            df[col] = df[col].clip(lower=lower, upper=upper)

    categorical_cols = df.select_dtypes(include=["object", "category"]).columns
    for col in categorical_cols:
        df[col] = df[col].str.strip().str.lower()

    return df


def normalize(
    df: pd.DataFrame,
) -> pd.DataFrame:
    df = df.copy()
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

    if not numeric_cols:
        return df

    scaler = MinMaxScaler()
    df[numeric_cols] = pd.DataFrame(
        scaler.fit_transform(df[numeric_cols]),
        columns=numeric_cols,
        index=df.index,
    )
    return df


def apply_pca(
    df: pd.DataFrame,
) -> tuple[np.ndarray, PCA]:
    """Standardize numeric features with StandardScaler, then apply PCA.

    Returns the transformed array and the fitted PCA object.
    """
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if not numeric_cols:
        raise ValueError("No numeric columns found for PCA.")

    scaler = StandardScaler()
    scaled = scaler.fit_transform(df[numeric_cols])

    pca = PCA()
    transformed = pca.fit_transform(scaled)
    return transformed, pca
