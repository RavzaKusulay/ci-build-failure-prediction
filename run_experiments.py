"""Bütün deneyi baştan sona çalıştıran betik.

Ham veri okunur, build tablosu ve özellikler hazırlanır, veri zamana göre bölünür, modeller
eğitilip değerlendirilir; tablolar ve grafikler results/<kapsam>/ altına yazılır.

Kullanım:
    python run_experiments.py --data data/final_research_dataset_MASTER.csv --scope both
    python run_experiments.py --fast   # küçük ızgara ve az bootstrap ile birkaç dakikalık deneme
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score

from config import (ALL_FEATURES, COMMIT_FEATURES, DATA_PATH, HISTORY_FEATURES, RESULTS_DIR, SEED)
from src.data_loading import load_runs
from src.evaluate import (bootstrap_ci, compute_metrics, paired_bootstrap, saved_at_fail,
                          threshold_for_recall, tradeoff_curve)
from src.features import build_commit_table
from src.models import fit_with_validation
from src.plots import bar_figure, roc_pr_figure, split_comparison_figure, tradeoff_figure
from src.splitting import chronological_split, random_split

MODELS = ["LR", "RF", "XGB"]
TARGET_RECALLS = [0.90, 0.95, 0.99]  # eşik, doğrulamada bu duyarlılıkları sağlayacak şekilde seçilir
FAIL_RATES = [0.01, 0.02, 0.05, 0.10]  # kabul edilen atlanan başarısız build oranları
PAIRS = [("RF", "LR"), ("XGB", "LR"), ("RF", "XGB")]


def run_models(tr, va, te, out, fast, n_boot):
    """Üç modeli SMOTE'lu ve SMOTE'suz olarak eğitir, test metriklerini güven aralıklarıyla kaydeder."""
    rows, fitted = [], {}
    for name in MODELS:
        for smote in (True, False):
            pl, params, thr = fit_with_validation(name, smote, tr, va, ALL_FEATURES, fast)
            proba = pl.predict_proba(te[ALL_FEATURES])[:, 1]
            m = compute_metrics(te.y, proba, thr, te.duration)
            ci = bootstrap_ci(te.y, proba, thr, n_boot, SEED)
            rows.append({"model": name, "smote": smote, "threshold": thr, **m,
                         "f1_ci_lo": ci["f1_ci"][0], "f1_ci_hi": ci["f1_ci"][1],
                         "auc_ci_lo": ci["auc_ci"][0], "auc_ci_hi": ci["auc_ci"][1],
                         "params": json.dumps({k: v for k, v in params.items()})})
            fitted[(name, smote)] = (pl, params, thr, proba)
            print(f"  {name:3} smote={int(smote)} F1={m['f1']:.3f} AUC={m['auc']:.3f} "
                  f"P={m['precision']:.3f} R={m['recall']:.3f} skipped-fail={m['skipped_fail_rate']:.3f}")
    res = pd.DataFrame(rows)
    res.to_csv(out / "metrics.csv", index=False)
    # ROC/PR grafiğinde Part 1'de belirtilen ana yapılandırmayı (SMOTE açık) gösteriyoruz.
    roc_pr_figure(te.y.values, {n: fitted[(n, True)][3] for n in MODELS}, out / "roc_pr.png")
    return res, fitted


def run_cost_tradeoff(fitted, va, te, out):
    """Farklı karar eşiklerinde atlama maliyetini ölçer.

    Eşik doğrulama kümesinde iki yolla seçilir: F1'i en yüksek yapacak şekilde ve hedef
    duyarlılıkları sağlayacak şekilde. Her eşik için test kümesinde atlanan başarısız build oranı
    ve kazanılan süre raporlanır; bu sayılar literatürdeki [1] ve [2] ile karşılaştırılır.
    """
    rows, curves, points = [], {}, {}
    for (name, smote), (pl, _, thr_f1, proba) in fitted.items():
        pv = pl.predict_proba(va[ALL_FEATURES])[:, 1]
        thrs = {f"recall>={t:.2f}": threshold_for_recall(va.y, pv, t) for t in TARGET_RECALLS}
        for crit, thr in {"maks F1": thr_f1, **thrs}.items():
            m = compute_metrics(te.y, proba, thr, te.duration)
            rows.append({"model": name, "smote": smote, "kriter": crit, "threshold": thr,
                         **{k: m[k] for k in ("recall", "precision", "skipped_fail_rate", "skip_rate", "time_saved")}})
            if smote:
                points.setdefault(name, []).append((m["skipped_fail_rate"], m["time_saved"]))
        if smote:
            curves[name] = tradeoff_curve(te.y, proba, te.duration)
    pd.DataFrame(rows).to_csv(out / "cost_tradeoff.csv", index=False)
    tradeoff_figure(curves, points, out / "cost_tradeoff.png")


def run_paired_comparison(fitted, va, te, out, n_boot):
    """Modelleri (SMOTE açık) birbirleriyle istatistiksel olarak karşılaştırır.

    Üç dosya yazılır:
    paired_auc.csv: model çiftleri arasındaki AUC farkı, %95 güven aralığıyla.
    paired_saved_at5.csv: atlanan başarısız oranı %5 iken kazanılan süredeki fark (test taraması).
    saved_at_fixed_fail.csv: her model ve oran için kazanılan süre, iki ayrı yöntemle:
        "test taraması (üst sınır)" satırlarında eşik test kümesinde seçilir; ulaşılabilecek en
        iyi değeri gösterir ama gerçekte kullanılamaz.
        "doğrulamada seçilen eşik" satırlarında eşik doğrulamada seçilir ve testte gerçekleşen
        oran ölçülür; uygulamada beklenecek sonuç budur.
    """
    y, d = te.y.values, te.duration.values.astype(float)
    P = {n: fitted[(n, True)][3] for n in MODELS}
    auc = lambda yy, p, i: roc_auc_score(yy, p)
    pd.DataFrame([{"karsilastirma": f"{a} - {b}", "metrik": "AUC", **paired_bootstrap(y, P[a], P[b], auc, n_boot)}
                  for a, b in PAIRS]).to_csv(out / "paired_auc.csv", index=False)
    s5 = lambda yy, p, i: saved_at_fail(yy, p, d[i], [0.05])[0]
    pd.DataFrame([{"karsilastirma": f"{a} - {b}", "metrik": "kazanılan süre @ atlanan başarısız <= %5 (test taraması)",
                   **paired_bootstrap(y, P[a], P[b], s5, n_boot)} for a, b in PAIRS]).to_csv(out / "paired_saved_at5.csv", index=False)

    rng = np.random.default_rng(SEED)
    idx = [rng.integers(0, len(y), len(y)) for _ in range(n_boot)]
    rows = []
    for name in MODELS:
        p = P[name]
        # 1) Üst sınır: eşiği doğrudan test kümesine bakarak seçiyoruz.
        point = saved_at_fail(y, p, d, FAIL_RATES)
        boots = np.array([saved_at_fail(y[i], p[i], d[i], FAIL_RATES) for i in idx])
        for k, r in enumerate(FAIL_RATES):
            rows.append({"yontem": "test taraması (üst sınır)", "model": name, "hedef_atlanan_basarisiz": r,
                         "izin_verilen_basarisiz_build": int(r * y.sum()), "gerceklesen_atlanan_basarisiz": np.nan,
                         "kazanilan_sure": point[k], "sure_ga_lo": np.percentile(boots[:, k], 2.5),
                         "sure_ga_hi": np.percentile(boots[:, k], 97.5)})
        # 2) Uygulanabilir senaryo: eşiği doğrulamada duyarlılık en az 1 - r olacak şekilde seçip
        #    testte gerçekte ne kadar başarısız build atlandığını ölçüyoruz.
        pv = fitted[(name, True)][0].predict_proba(va[ALL_FEATURES])[:, 1]
        for r in FAIL_RATES:
            skip = p < threshold_for_recall(va.y, pv, 1 - r)
            f = lambda i: (skip[i][y[i] == 1].mean(), d[i][skip[i]].sum() / d[i].sum())
            fb, sb = np.array([f(i) for i in idx]).T
            rows.append({"yontem": "doğrulamada seçilen eşik", "model": name, "hedef_atlanan_basarisiz": r,
                         "izin_verilen_basarisiz_build": np.nan, "gerceklesen_atlanan_basarisiz": skip[y == 1].mean(),
                         "gerceklesen_ga_lo": np.percentile(fb, 2.5), "gerceklesen_ga_hi": np.percentile(fb, 97.5),
                         "kazanilan_sure": d[skip].sum() / d.sum(), "sure_ga_lo": np.percentile(sb, 2.5),
                         "sure_ga_hi": np.percentile(sb, 97.5)})
    pd.DataFrame(rows).to_csv(out / "saved_at_fixed_fail.csv", index=False)


def analyse_main_model(fitted, va, te, out):
    """Ana model (RF + SMOTE) için özellik önemini ve event ile depo bazında hata dağılımını çıkarır.

    Permütasyon önemi doğrulama kümesinde hesaplanır, hata analizi test kümesinde yapılır.
    """
    pl, _, thr, proba = fitted[("RF", True)]
    imp = permutation_importance(pl, va[ALL_FEATURES], va.y, scoring="roc_auc",
                                 n_repeats=5, random_state=SEED, n_jobs=-1)
    fi = pd.DataFrame({"feature": ALL_FEATURES, "perm_importance_auc": imp.importances_mean,
                       "impurity_importance": pl.named_steps["m"].feature_importances_})
    fi.sort_values("perm_importance_auc", ascending=False).to_csv(out / "feature_importance.csv", index=False)
    bar_figure(fi.feature, fi.perm_importance_auc, out / "feature_importance.png",
               "Özellik önemi (permütasyon, doğrulama AUC düşüşü)", "AUC düşüşü", top=15)

    t = te.assign(pred=(proba >= thr).astype(int), proba=proba)
    for col, fname in (("event_name", "errors_by_event.csv"), ("repo", "errors_by_repo.csv")):
        g = t.groupby(col).apply(lambda d: pd.Series({
            "n": len(d), "fail_rate": d.y.mean(),
            "recall": ((d.pred == 1) & (d.y == 1)).sum() / max((d.y == 1).sum(), 1),
            "false_alarm_rate": ((d.pred == 1) & (d.y == 0)).sum() / max((d.y == 0).sum(), 1)}),
            include_groups=False)
        g.sort_values("n", ascending=False).head(15 if col == "repo" else None).to_csv(out / fname)


def run_ablation_and_leakage(fitted, commits, tr, te, out, n_seeds):
    """İki ek analiz yapar (RF + SMOTE, aynı hiperparametrelerle).

    Ablasyon: model yalnızca commit, yalnızca geçmiş ve tüm özelliklerle ayrı ayrı eğitilir.
    Bölme karşılaştırması: aynı model rastgele bölmede eğitilir ve kronolojik bölmedeki skorla
    kıyaslanır; aradaki fark, rastgele bölmenin sonucu ne kadar şişirdiğini gösterir.
    """
    pl, params, _, _ = fitted[("RF", True)]
    sets = {"Yalnızca commit": COMMIT_FEATURES, "Yalnızca geçmiş": HISTORY_FEATURES, "Tüm özellikler": ALL_FEATURES}

    def auc_of(fs, a, b):
        m = clone(pl).fit(a[fs], a.y)
        return roc_auc_score(b.y, m.predict_proba(b[fs])[:, 1])

    abl = {k: auc_of(v, tr, te) for k, v in sets.items()}
    pd.Series(abl, name="test_auc").to_csv(out / "ablation_features.csv")
    bar_figure(list(abl), list(abl.values()), out / "ablation_features.png",
               "Özellik grubu ablasyonu (RF, kronolojik bölme)", "Test AUC")

    groups = {"Tüm özellikler": ALL_FEATURES, "Geçmişsiz (yalnızca commit)": COMMIT_FEATURES}
    chrono = [auc_of(fs, tr, te) for fs in groups.values()]
    rand = [[auc_of(fs, *random_split(commits, s)[::2]) for s in range(n_seeds)] for fs in groups.values()]
    pd.DataFrame({"kronolojik": chrono, "rastgele_ort": [np.mean(r) for r in rand],
                  "rastgele_std": [np.std(r) for r in rand]}, index=list(groups)).to_csv(out / "split_comparison.csv")
    split_comparison_figure(list(groups), chrono, [np.mean(r) for r in rand], [np.std(r) for r in rand],
                            out / "split_comparison.png")
    print("  ablation:", {k: round(v, 3) for k, v in abl.items()})
    print("  chronological vs random AUC:", [round(c, 3) for c in chrono], [round(float(np.mean(r)), 3) for r in rand])


def run_scope(path, scope, out_root, fast):
    """Bir veri kapsamı (gha ya da pooled) için bütün adımları çalıştırıp çıktıları kaydeder."""
    out = out_root / scope
    out.mkdir(parents=True, exist_ok=True)
    commits = build_commit_table(load_runs(path, scope))
    tr, va, te = chronological_split(commits)
    info = {"scope": scope, "builds": len(commits), "repos": int(commits.repo.nunique()),
            "fail_rate": float(commits.y.mean()),
            **{f"{n}_n": len(d) for n, d in (("train", tr), ("val", va), ("test", te))},
            **{f"{n}_fail": float(d.y.mean()) for n, d in (("train", tr), ("val", va), ("test", te))},
            "test_unseen_repo_share": float((~te.repo.isin(tr.repo)).mean())}
    (out / "dataset_info.json").write_text(json.dumps(info, indent=2))
    print(f"\n== {scope}: {info}")
    res, fitted = run_models(tr, va, te, out, fast, 50 if fast else 300)
    run_cost_tradeoff(fitted, va, te, out)
    run_paired_comparison(fitted, va, te, out, 100 if fast else 1000)
    analyse_main_model(fitted, va, te, out)
    run_ablation_and_leakage(fitted, commits, tr, te, out, 2 if fast else 5)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(DATA_PATH))
    ap.add_argument("--scope", choices=["gha", "pooled", "both"], default="both")
    ap.add_argument("--out", default=str(RESULTS_DIR))
    ap.add_argument("--fast", action="store_true", help="fast run with a small grid and few bootstrap samples")
    a = ap.parse_args()
    for s in (["gha", "pooled"] if a.scope == "both" else [a.scope]):
        run_scope(a.data, s, Path(a.out), a.fast)
