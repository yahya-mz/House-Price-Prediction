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

def get_top_correlated_features(features, target, n=5):
    correlation = features.corrwith(target)

    top_features = correlation.abs().sort_values(
        ascending=False
    ).head(n).index

    return top_features, correlation