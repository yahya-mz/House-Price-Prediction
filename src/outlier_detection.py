import pandas as pd
from sklearn.linear_model import LinearRegression


def detect_iqr_outliers(df, threshold=1.5):
    Q1 = df.quantile(0.25)
    Q3 = df.quantile(0.75)

    IQR = Q3 - Q1

    lower_bound = Q1 - threshold * IQR
    upper_bound = Q3 + threshold * IQR

    return (df < lower_bound) | (df > upper_bound)


def detect_zscore_outliers(df, threshold=3):
    mean = df.mean()
    std = df.std()

    z_scores = (df - mean) / std

    return z_scores.abs() > threshold


def detect_relationship_outliers(features, target, threshold=3):

    outliers = pd.DataFrame(
        pd.NA,
        index=features.index,
        columns=features.columns,
        dtype="boolean"
    )

    for column in features.columns:
        valid = features[column].notna() & target.notna()

        X = features.loc[valid, [column]]
        y = target.loc[valid]

        if len(y) < 3 or X[column].nunique() < 2:
            continue

        model = LinearRegression()
        model.fit(X, y)

        predictions = model.predict(X)
        residuals = y - predictions

        std = residuals.std()

        if std > 0:
            outliers.loc[valid, column] = (
                residuals.abs() > threshold * std
            )

    return outliers