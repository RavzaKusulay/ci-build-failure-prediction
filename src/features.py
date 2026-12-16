"""Çalıştırma tablosunu, her satırı bir build (commit) olan özellik tablosuna dönüştürür.

Bir commit genellikle birden çok workflow çalıştırır. Tahmin birimi commit olduğu için bu
çalıştırmalar tek satırda toplanır, ardından geçmişe dayalı özellikler eklenir.
"""
import numpy as np
import pandas as pd

from config import EVENTS, EVENT_NAMES, MAIN_BRANCHES

KEYS = ["repo", "commit_sha"]


def build_commit_table(runs):
    """Her commit'in çalıştırmalarını tek bir build satırında toplar.

    Commit'in çalıştırmalarından herhangi biri başarısızsa build başarısız sayılır. Özellikler
    commit'in en erken çalıştırmasından alınır; girdi tablosu zamana göre sıralı olduğu için bu,
    her commit'in ilk satırıdır. duration (bütün çalıştırmaların toplam süresi) ve n_runs yalnızca
    değerlendirme ve analiz içindir, modele girmez. dur_first (ilk çalıştırmanın süresi) ise
    yalnızca bir sonraki build'in prev_dur_log özelliğini hesaplamak için tutulur.
    """
    first = runs.drop_duplicates(KEYS, keep="first").set_index(KEYS)
    g = runs.groupby(KEYS, sort=False)
    # min_count=1 sayesinde süresi hiç bilinmeyen bir commit'in toplamı 0 değil NaN olur.
    c = pd.DataFrame({"y": g.y.max(), "n_runs": g.size(), "duration": g.duration.sum(min_count=1)})
    cols = ["ts", "src", "aid", "additions", "deletions", "files_modified", "msg_len",
            "is_merge", "event", "head_branch", "time_since_last_commit"]
    c = c.join(first[cols]).join(first.duration.rename("dur_first")).reset_index()

    # Ham sütunlardan basit özellikler türetiyoruz. Bazı alanlar belirli kaynaklarda hiç
    # bulunmadığı için, eksikliğin kendisini de "_na" ile biten ayrı göstergelerle veriyoruz.
    c["churn"] = c.additions + c.deletions
    c["files"] = c.files_modified
    c["hour"], c["wday"] = c.ts.dt.hour, c.ts.dt.dayofweek
    c["is_merge"] = c.is_merge.map({True: 1.0, False: 0.0})
    c["is_merge_na"] = c.is_merge.isna().astype(float)
    c["main_branch"] = c.head_branch.isin(MAIN_BRANCHES).astype(float)
    c["branch_na"] = c.head_branch.isna().astype(float)
    c["tsl"] = c.time_since_last_commit
    c["tsl_na"] = c.tsl.isna().astype(float)

    # Event türünü one-hot kodluyoruz. Kategori listesi config'te sabit olduğu için kodlama
    # eğitim verisine bakılarak öğrenilmez ve kümeler arasında bilgi taşımaz.
    ev = c.event.where(c.event.isin(EVENTS), "other").where(c.event.notna(), "unknown")
    c["event_name"] = ev
    for e in EVENT_NAMES:
        c[f"ev_{e}"] = (ev == e).astype(float)

    c = c.sort_values(["ts", "repo", "commit_sha"], kind="stable").reset_index(drop=True)
    return add_history_features(c)


def add_history_features(c):
    """Her build için, yalnızca ondan önce gelen build'lere bakarak geçmiş özelliklerini ekler.

    Tablonun zamana göre sıralı gelmesi gerekir. Kümülatif toplamdan satırın kendi etiketini
    çıkarmak ve shift(1) ile bir satır kaydırmak, build'in kendi sonucunun özelliğine karışmasını
    engeller. Bir sınırlılık var: önceki build'in sonucu aslında o build bitince öğrenilir; burada
    yalnızca sıraya bakıldığı için bu zamanlama yaklaşık olarak kabul edilir (raporda belirtilir).
    """
    # Depo ve yazar için kaçıncı build olduğu ve o ana kadarki başarısızlık oranı hesaplanır.
    # Yazarı bilinmeyen (NaN) satırlar hiçbir gruba girmez, bu özellikleri de boş kalır.
    for key, pref in (("repo", "repo"), ("aid", "auth")):
        g = c.groupby(key, sort=False)
        n = g.cumcount()
        c[f"{pref}_n"] = n.astype(float)
        c[f"{pref}_fail"] = (g.y.cumsum() - c.y) / n.where(n > 0)

    g = c.groupby("repo", sort=False)
    c["prev_res"] = g.y.shift(1)
    c["repo_r5"] = g.y.transform(lambda s: s.shift(1).rolling(5, min_periods=1).mean())
    # Önceki commit'in ilk çalıştırmasının süresini kullanıyoruz. Toplam süre, commit'in kaç
    # workflow tetiklediğini ve dolaylı olarak sonucunu da taşıyacağı için tercih edilmedi.
    c["prev_dur_log"] = np.log1p(g.dur_first.shift(1).clip(lower=0))
    return c
