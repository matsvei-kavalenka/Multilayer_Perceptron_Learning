import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, MinMaxScaler


def prepare_nn_data(
    df: pd.DataFrame,
    target_col: str = "Survived",
    drop_cols: list[str] | None = None,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    if drop_cols is None:
        drop_cols = ["Name", "Ticket", "Cabin", "PassengerId"]

    nn_df = df.copy()
    nn_df = nn_df.drop(columns=drop_cols, errors="ignore")

    # Encode categorical features
    for col in nn_df.select_dtypes(include=["object", "category"]).columns:
        le = LabelEncoder()
        nn_df[col] = le.fit_transform(nn_df[col].astype(str))

    # Separate features / target
    X = nn_df.drop(columns=[target_col])
    y = nn_df[target_col]

    # MinMax scaling
    scaler = MinMaxScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns, index=X.index)

    # Stratified train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=test_size, random_state=random_state, stratify=y,
    )
    return X_train, X_test, y_train, y_test
