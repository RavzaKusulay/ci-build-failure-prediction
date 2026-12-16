"""Veri sızıntısına karşı testler.

Geçmiş özelliklerinin yalnızca önceki build'leri kullandığını, bölmenin zaman sırasını
koruduğunu, SMOTE'un yalnızca eğitimde çalıştığını ve verinin doğru birleştirildiğini doğrular.
"""
import numpy as np
import pandas as pd
import pytest

from config import ALL_FEATURES
from src.data_loading import USECOLS, load_runs
from src.evaluate import threshold_for_recall
from src.features import add_history_features
from src.models import make_pipeline
from src.splitting import chronological_split, random_split


def toy(n=40, seed=0):
    """Testler için iki depo ve üç yazardan oluşan, saatlik aralıklı küçük bir build tablosu."""
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "repo": rng.choice(["a", "b"], n), "aid": rng.choice(["x", "y", "z"], n),
        "commit_sha": [f"s{i}" for i in range(n)], "y": rng.integers(0, 2, n).astype(float),
        "duration": rng.uniform(10, 500, n), "dur_first": rng.uniform(10, 500, n), "ts": pd.date_range("2025-01-01", periods=n, freq="h", tz="UTC"),
    })


def test_history_ignores_current_and_future_labels():
    base = add_history_features(toy().copy())
    changed = toy().copy()
    changed.loc[changed.index[-1], "y"] = 1 - changed.y.iloc[-1]  # yalnızca en son build'in sonucunu tersine çeviriyoruz
    alt = add_history_features(changed)
    cols = ["repo_fail", "auth_fail", "prev_res", "repo_r5", "prev_dur_log", "repo_n", "auth_n"]
    # Önceki satırlar son build'den sonra gelmediği için özellikleri hiç değişmemeli.
    pd.testing.assert_frame_equal(base.iloc[:-1][cols], alt.iloc[:-1][cols])


def test_first_build_of_repo_has_no_history():
    h = add_history_features(toy().copy())
    first = h.groupby("repo").head(1)
    assert first.repo_fail.isna().all() and first.prev_res.isna().all() and (first.repo_n == 0).all()


def test_previous_duration_uses_only_earlier_builds():
    c = pd.DataFrame({
        "repo": ["a", "a", "a"], "aid": ["x", "x", "x"],
        "commit_sha": ["s0", "s1", "s2"], "y": [0.0, 1.0, 0.0],
        "duration": [30.0, 300.0, 3000.0], "dur_first": [10.0, 100.0, 1000.0],
        "ts": pd.date_range("2025-01-01", periods=3, freq="h", tz="UTC"),
    })
    h = add_history_features(c)
    # Özellik, build'in kendi süresini ya da toplam süreyi değil, önceki commit'in ilk çalıştırma süresini taşımalı.
    assert np.isnan(h.prev_dur_log.iloc[0])
    np.testing.assert_allclose(h.prev_dur_log.iloc[1:], np.log1p([10.0, 100.0]))


def test_unknown_author_gets_no_author_history():
    c = toy(10)
    c["aid"] = [np.nan] * 5 + ["x"] * 5
    h = add_history_features(c)
    assert h.auth_fail.iloc[:5].isna().all() and h.auth_n.iloc[:5].isna().all()
    assert (h.auth_n.iloc[5:] == range(5)).all()


def test_duplicate_run_rows_are_merged(tmp_path):
    # Aynı çalıştırma önce status şemasıyla, sonra GHA şemasıyla geliyor. Birleştirme sonrası
    # tek satır kalmalı ve iki satırdaki bilgilerin hepsi korunmalı.
    row = dict.fromkeys(USECOLS)
    status = {**row, "run_id": 1, "repo": "r", "commit_sha": "s", "status": "failure",
              "timestamp": "2025-01-01T00:00:00Z", "author": "ali", "additions": 3}
    gha = {**row, "run_id": 1, "repo": "r", "commit_sha": "s", "conclusion": "failure",
           "status": "completed", "created_at": "2025-01-01T00:00:00Z", "event": "push",
           "head_branch": "main", "is_merge": False, "author_email": "a@x", "time_since_last_commit": 5}
    p = tmp_path / "d.csv"
    pd.DataFrame([status, gha], columns=USECOLS).to_csv(p, index=False)
    r = load_runs(p, "gha")
    assert len(r) == 1
    x = r.iloc[0]
    assert (x.src, x.event, x.head_branch, x.aid, x.y) == ("gha", "push", "main", "a@x", 1.0)
    assert x.additions == 3 and x.time_since_last_commit == 5


def test_model_features_exclude_post_build_raw_columns():
    forbidden = {"duration", "updated_at", "run_attempt", "run_number", "workflow_id", "n_runs", "dur_first"}
    assert forbidden.isdisjoint(ALL_FEATURES)


def test_repo_fail_equals_mean_of_earlier_builds():
    h = add_history_features(toy().copy())
    r = h[h.repo == "a"].reset_index(drop=True)
    for i in range(1, len(r)):
        assert r.repo_fail[i] == pytest.approx(r.y[:i].mean())


def test_chronological_split_is_ordered_and_disjoint():
    tr, va, te = chronological_split(toy(100))
    assert tr.ts.max() <= va.ts.min() and va.ts.max() <= te.ts.min()
    assert len(tr) + len(va) + len(te) == 100


def test_random_split_rejects_commit_overlap():
    duplicated = pd.DataFrame({
        "repo": ["a", "a"], "commit_sha": ["same", "same"],
    })
    with pytest.raises(AssertionError, match="commit shared"):
        random_split(duplicated, seed=0, train_frac=0.5, val_frac=0.0)


def test_threshold_for_recall_meets_target():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 500)
    p = rng.random(500)
    for t in (0.9, 0.95, 0.99):
        thr = threshold_for_recall(y, p, t)
        assert (p[y == 1] >= thr).mean() >= t
        assert (p[y == 1] > thr).mean() < t  # eşik biraz daha yüksek olsaydı hedef tutmazdı


def test_smote_not_applied_at_predict_time():
    # SMOTE yalnızca eğitimde yapay örnek üretmeli; tahmin sırasında satır sayısı değişmemeli.
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(200, 4)), columns=list("abcd"))
    y = (rng.random(200) < 0.15).astype(int)
    pl = make_pipeline("RF", smote=True).fit(X, y)
    assert len(pl.predict_proba(X.iloc[:37])) == 37
