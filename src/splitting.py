"""Veriyi eğitim, doğrulama ve test kümelerine ayırır.

Ana deneyde bölme zamana göre yapılır: model, geçmişten öğrenip gelecekteki build'leri tahmin
eder. Rastgele bölme yalnızca, bu kuralın çiğnenmesinin sonuçları ne kadar iyimser gösterdiğini
ölçmek için vardır.
"""
import numpy as np

from config import TRAIN_FRAC, VAL_FRAC


def chronological_split(df, train_frac=TRAIN_FRAC, val_frac=VAL_FRAC):
    """Build'leri zamana göre sıralar; ilk %70 eğitim, sonraki %15 doğrulama, son %15 test olur."""
    df = df.sort_values("ts", kind="stable").reset_index(drop=True)
    n = len(df)
    i1, i2 = int(n * train_frac), int(n * (train_frac + val_frac))
    tr, va, te = df.iloc[:i1], df.iloc[i1:i2], df.iloc[i2:]
    # Sızıntıya karşı son kontrol: eğitim dönemi doğrulamadan, doğrulama dönemi de testten önce bitmeli.
    assert tr.ts.max() <= va.ts.min() and va.ts.max() <= te.ts.min(), "time order violated"
    assert_no_overlap(tr, va, te)
    return tr, va, te


def random_split(df, seed, train_frac=TRAIN_FRAC, val_frac=VAL_FRAC):
    """Aynı oranlarla rastgele bölme yapar.

    Yalnızca karşılaştırma içindir: rastgele bölmede model gelecekteki build'leri de görür, bu
    yüzden elde edilen skor kronolojik bölmeye göre olduğundan iyi çıkar.
    """
    idx = np.random.default_rng(seed).permutation(len(df))
    n = len(df)
    i1, i2 = int(n * train_frac), int(n * (train_frac + val_frac))
    d = df.reset_index(drop=True)
    tr, va, te = d.iloc[idx[:i1]], d.iloc[idx[i1:i2]], d.iloc[idx[i2:]]
    assert_no_overlap(tr, va, te)
    return tr, va, te


def assert_no_overlap(*parts):
    """Aynı (depo, commit) çiftinin birden fazla kümede yer almadığını doğrular."""
    keys = [set(zip(p.repo, p.commit_sha)) for p in parts]
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            assert not (keys[i] & keys[j]), "commit shared between splits"
