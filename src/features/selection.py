"""Feature scaling + selection helpers (S3)."""
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def build_svm_pipeline(k: int | str = "all", C: float = 1.0, gamma="scale", class_weight="balanced",
                       probability: bool = True) -> Pipeline:
    return Pipeline([("var", VarianceThreshold(1e-8)), ("scale", StandardScaler()),
                     ("select", SelectKBest(f_classif, k=k)),
                     ("svm", SVC(C=C, gamma=gamma, kernel="rbf", probability=probability, class_weight=class_weight,
                                    cache_size=1000, random_state=42))])
