"""Modellerin kurulumu ve doğrulama kümesinde ayarlanması.

Her model; eksik değer doldurma, gerekirse ölçekleme, isteğe bağlı SMOTE ve sınıflandırıcıdan
oluşan tek bir boru hattıdır. Hiperparametreler ve karar eşiği doğrulama kümesinde seçilir.
"""
import numpy as np
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline  # imblearn'ün Pipeline'ı SMOTE'u yalnızca fit sırasında uygular
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import ParameterGrid
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from config import SEED

CLASSIFIERS = {
    "LR": lambda s: LogisticRegression(max_iter=2000, random_state=s),
    "RF": lambda s: RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=s),
    "XGB": lambda s: XGBClassifier(n_estimators=300, learning_rate=0.05, n_jobs=-1,
                                   eval_metric="logloss", random_state=s),
}

# Hiperparametre ızgaraları bilerek küçük tutuldu. En iyi değer doğrulama kümesinde seçilir;
# test kümesi bu seçimde hiç kullanılmaz.
GRIDS = {
    "LR": {"m__C": [0.1, 1, 10]},
    "RF": {"m__max_depth": [None, 12], "m__min_samples_leaf": [1, 3, 10]},
    "XGB": {"m__max_depth": [3, 5], "m__min_child_weight": [1, 5]},
}


def make_pipeline(name, smote, seed=SEED):
    """Verilen model için boru hattını kurar.

    Sıra şöyledir: eksik değerler medyanla doldurulur, yalnızca Lojistik Regresyon için ölçekleme
    yapılır, istenirse SMOTE ile azınlık sınıfı çoğaltılır ve en sonda sınıflandırıcı çalışır.
    Bütün adımlar aynı boru hattında olduğu için doldurma ve ölçekleme değerleri yalnızca eğitim
    verisinden öğrenilir, SMOTE de yalnızca eğitim sırasında devreye girer.
    """
    steps = [("imp", SimpleImputer(strategy="median", keep_empty_features=True))]
    if name == "LR":
        steps.append(("scale", StandardScaler()))
    if smote:
        steps.append(("smote", SMOTE(random_state=seed)))
    steps.append(("m", CLASSIFIERS[name](seed)))
    return Pipeline(steps)


def best_threshold(y, proba):
    """Verilen kümede (doğrulama) F1 skorunu en yüksek yapan karar eşiğini döndürür."""
    grid = np.linspace(0.05, 0.95, 91)
    return float(grid[np.argmax([f1_score(y, proba >= t, zero_division=0) for t in grid])])


def fit_with_validation(name, smote, tr, va, features, fast=False):
    """Izgaradaki her ayarla modeli eğitir ve doğrulama AUC'si en yüksek olanı seçer.

    Seçilen modelin karar eşiği de aynı doğrulama tahminleri üzerinden, F1'e göre belirlenir.
    """
    grid = list(ParameterGrid(GRIDS[name]))
    if fast:
        grid = grid[:1]
    best = None
    for params in grid:
        pl = make_pipeline(name, smote).set_params(**params).fit(tr[features], tr.y)
        pv = pl.predict_proba(va[features])[:, 1]
        auc = roc_auc_score(va.y, pv)
        if best is None or auc > best[0]:
            best = (auc, pl, params, pv)
    _, pl, params, pv = best
    return pl, params, best_threshold(va.y, pv)
