from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import OneHotEncoder


def create_preprocessor(X):

    categorical_cols = X.select_dtypes(
        include="object"
    ).columns

    numerical_cols = X.select_dtypes(
        include=["int64", "float64"]
    ).columns

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                StandardScaler(),
                numerical_cols
            ),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_cols
            )
        ]
    )

    return preprocessor