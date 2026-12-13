"""XGBoost requires contiguous zero-based class indices."""

from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier


class LabelXGBClassifier(ClassifierMixin, BaseEstimator):
    def __init__(self, **params):
        self.params = params

    def get_params(self, deep=True):
        return self.params.copy()

    def set_params(self, **params):
        self.params.update(params)
        return self

    def fit(self, X, y, **fit_params):
        self.encoder_ = LabelEncoder()
        indices = self.encoder_.fit_transform(y)
        self.model_ = XGBClassifier(**self.params).fit(X, indices, **fit_params)
        self.classes_ = self.encoder_.classes_
        self.n_features_in_ = self.model_.n_features_in_
        return self

    def predict(self, X):
        return self.encoder_.inverse_transform(self.model_.predict(X).astype(int))

    def predict_proba(self, X):
        return self.model_.predict_proba(X)

    @property
    def feature_importances_(self):
        return self.model_.feature_importances_
