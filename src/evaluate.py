"""Değerlendirme metrikleri.

Klasik sınıflandırma metriklerinin yanında, build atlama kararının CI'daki maliyetini ölçen
metrikler ve bootstrap ile güven aralığı hesapları burada bulunur.
"""
import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_fscore_support, roc_auc_score


def compute_metrics(y, proba, thr, duration=None):
    """Verilen karar eşiğinde sınıflandırma ve maliyet metriklerini hesaplar.

    y gerçek etiketler (1 = başarısız), proba modelin başarısızlık olasılığı, thr karar eşiğidir.
    Olasılığı eşiğin altında kalan build "geçecek" sayılır ve atlanır.

    skipped_fail_rate: gerçekte başarısız olduğu halde atlanan build'lerin payı (1 - duyarlılık).
        Atlama stratejisinin asıl riski budur: bu build'lerdeki hatalar gözden kaçar.
    skip_rate: bütün build'ler içinde atlananların payı.
    time_saved: atlanan build'lerin süresinin toplam süreye oranı. Bir build atlandığında commit'in
        tetiklediği bütün çalıştırmalar atlanmış olur, bu yüzden build süresi bunların toplamıdır.
    """
    y = np.asarray(y)
    pred = np.asarray(proba) >= thr
    p, r, f1, _ = precision_recall_fscore_support(y, pred, average="binary", zero_division=0)
    out = {
        "precision": p, "recall": r, "f1": f1,
        "auc": roc_auc_score(y, proba), "pr_auc": average_precision_score(y, proba),
        "skipped_fail_rate": 1 - r, "skip_rate": float((~pred).mean()),
    }
    if duration is not None:
        d = np.asarray(duration, dtype=float)
        out["time_saved"] = float(d[~pred].sum() / d.sum()) if d.sum() > 0 else np.nan
    return out


def threshold_for_recall(y, proba, target):
    """Duyarlılığı en az target olan eşikler içinde en yükseğini döndürür.

    Eşik ne kadar yüksekse o kadar çok build atlanır; bu yüzden hedef duyarlılığı koruyan en
    yüksek eşik, o risk düzeyinde en çok tasarrufu sağlar. Doğrulama kümesinde çağrılır.
    """
    pos = np.sort(np.asarray(proba)[np.asarray(y) == 1])
    k = int(np.ceil(target * len(pos)))  # hedefe ulaşmak için yakalanması gereken başarısız build sayısı
    return float(pos[len(pos) - k]) if k > 0 else np.inf


def tradeoff_curve(y, proba, duration, n=201):
    """Farklı eşiklerde atlanan başarısız oranını ve kazanılan süreyi hesaplar.

    Yalnızca ödünleşim grafiğini çizmek içindir; buradan bir eşik seçilmez.
    """
    y, proba, d = np.asarray(y), np.asarray(proba), np.asarray(duration, dtype=float)
    thr = np.unique(np.quantile(proba, np.linspace(0, 1, n)))
    skip = proba[None, :] < thr[:, None]
    return (skip[:, y == 1].mean(1), (skip * d).sum(1) / d.sum())


def saved_at_fail(y, proba, duration, rates):
    """Her r için, atlanan başarısız oranı r'yi geçmeyen eşiklerde ulaşılabilecek en yüksek süre kazancı.

    Eşik doğrudan test kümesine bakılarak seçildiği için bu bir üst sınırdır (oracle); gerçek
    kullanımda bu kadar iyi bir eşiği önceden bilemeyiz. Uygulanabilir değer, eşiğin doğrulama
    kümesinde seçildiği senaryodur.
    """
    o = np.argsort(proba, kind="stable")
    y, d = np.asarray(y)[o], np.asarray(duration, dtype=float)[o]
    fail, saved = np.cumsum(y) / y.sum(), np.cumsum(d) / d.sum()  # en düşük olasılıklı build'ler önce atlanır
    return np.array([saved[fail <= r].max() if (fail <= r).any() else 0.0 for r in rates])


def paired_bootstrap(y, pa, pb, stat, n_boot=1000, seed=0):
    """İki modelin aynı metrikteki farkını eşleştirilmiş bootstrap ile sınar.

    Her turda test kümesinden aynı build'ler yeniden örneklenir ve iki modelin skor farkı
    hesaplanır; böylece iki model hep aynı veri üzerinde karşılaştırılır. Örnekleme build
    düzeyinde yapıldığından ve build'ler zamanda birbirine bağlı olduğundan, güven aralığı
    ve p değeri yaklaşıktır.
    """
    y, pa, pb = map(np.asarray, (y, pa, pb))
    rng = np.random.default_rng(seed)
    diff = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max():
            diff.append(stat(y[i], pa[i], i) - stat(y[i], pb[i], i))
    diff = np.array(diff)
    return {"fark": float(np.mean(diff)), "ga_lo": float(np.percentile(diff, 2.5)),
            "ga_hi": float(np.percentile(diff, 97.5)),
            "p_yaklasik": float(min(1.0, 2 * min((diff <= 0).mean(), (diff >= 0).mean())))}


def bootstrap_ci(y, proba, thr, n_boot=300, seed=0):
    """Test kümesini yeniden örnekleyerek F1 ve AUC için %95 güven aralığı hesaplar.

    Tek sınıf içeren örneklemlerde AUC tanımsız olduğu için bu turlar atlanır.
    """
    y, proba = np.asarray(y), np.asarray(proba)
    rng = np.random.default_rng(seed)
    f1s, aucs = [], []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        f1s.append(precision_recall_fscore_support(y[i], proba[i] >= thr, average="binary",
                                                   zero_division=0)[2])
        aucs.append(roc_auc_score(y[i], proba[i]))
    q = lambda a: (float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))) if a else (np.nan, np.nan)
    return {"f1_ci": q(f1s), "auc_ci": q(aucs)}
