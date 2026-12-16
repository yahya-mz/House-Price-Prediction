import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import OneHotEncoder, StandardScaler


class HousePreprocessor(BaseEstimator, TransformerMixin):

    def fit(self, X, y=None):

        # Missing value parameters
        self.fill_values_ = {}

        for column in X.columns:
            if column in self.none_features:
                value = "None"
            elif column in self.zero_features:
                value = 0
            elif pd.api.types.is_numeric_dtype(X[column]):
                value = X[column].median()
            else:
                value = X[column].mode().iloc[0]

            self.fill_values_[column] = value

        X = self._clean(X)

        # Fit categorical encoder
        self.categorical_features_ = X.select_dtypes(
            include=["object", "string", "category"]
        ).columns.tolist()

        self.encoder_ = OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False
        )

        self.encoder_.fit(X[self.categorical_features_])

        # Select skewed numerical features
        numerical = X.select_dtypes(include="number").columns

        self.skewed_features_ = [
            column for column in numerical
            if column not in self.ordinal_features
            and X[column].nunique() > 20
            and X[column].skew() > 1
            and X[column].min() >= 0
        ]

        X = self._transform_features(X)

        # Fit scaler
        self.scaling_features_ = numerical.tolist()
        self.scaler_ = StandardScaler()
        self.scaler_.fit(X[self.scaling_features_])

        return self

    def transform(self, X):

        X = self._clean(X)
        X = self._transform_features(X)

        # Scale numerical features
        X[self.scaling_features_] = self.scaler_.transform(
            X[self.scaling_features_]
        )

        # Encode categorical features
        encoded = self.encoder_.transform(
            X[self.categorical_features_]
        )

        encoded = pd.DataFrame(
            encoded,
            columns=self.encoder_.get_feature_names_out(
                self.categorical_features_
            ),
            index=X.index
        )

        return pd.concat([
            X.drop(columns=self.categorical_features_),
            encoded
        ], axis=1)

    def _clean(self, X):

        X = X.copy().fillna(self.fill_values_)

        for column in self.ordinal_features:
            X[column] = X[column].map(self.quality_mapping)

        for column in ["MSSubClass", "MoSold"]:
            X[column] = X[column].astype(str)

        return X

    def _transform_features(self, X):

        X = X.copy()

        for column in self.skewed_features_:
            X[column] = np.log1p(X[column])

        return X

    def __init__(
        self,
        none_features,
        zero_features,
        ordinal_features,
        quality_mapping
    ):
        self.none_features = none_features
        self.zero_features = zero_features
        self.ordinal_features = ordinal_features
        self.quality_mapping = quality_mapping