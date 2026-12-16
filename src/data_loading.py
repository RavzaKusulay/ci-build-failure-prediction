"""Ham GADFPD veri dosyasını okuyup temiz bir çalıştırma tablosuna dönüştürür.

Dosyada üç farklı kaynaktan gelen kayıtlar bir arada durur: iki farklı şemadaki GitHub Actions
kayıtları ve 2016 tarihli Travis kayıtları. Bu modül hepsini aynı sütun düzenine getirir.
"""
import numpy as np
import pandas as pd

from config import FAIL_LABELS, PASS_LABELS

USECOLS = [
    "run_id", "repo", "commit_sha", "conclusion", "status", "duration",
    "created_at", "timestamp", "timestamp_raw", "event", "head_branch",
    "author_email", "author", "msg_len", "is_merge", "additions", "deletions",
    "files_modified", "time_since_last_commit",
]


def load_runs(path, scope="gha"):
    """Her satırı bir CI çalıştırması olan, zamana göre sıralı temiz tabloyu döndürür.

    scope="gha" yalnızca 2025-26 GitHub Actions kayıtlarını tutar; ana deney budur.
    scope="pooled" 2016 Travis kayıtlarını da ekler; alan kayması olduğu için ikincil deneydir.
    Sonucu belirsiz olan (skipped, cancelled vb.) ya da zamanı okunamayan çalıştırmalar atılır.
    """
    df = pd.read_csv(path, usecols=USECOLS, low_memory=False)

    # Aynı çalıştırma dosyada iki kez geçebiliyor: bir kez GHA şemasıyla, bir kez status şemasıyla.
    # İki satırın bilgileri birbirini tamamladığı için her sütunda ilk dolu değeri alarak onları
    # birleştiriyoruz. Satırlardan birini atsaydık event, dal ya da e-posta gibi alanlar kaybolurdu.
    df = df.groupby("run_id", sort=False).first().reset_index()

    # Kaynağı sütunların doluluğundan çıkarıyoruz: event doluysa GitHub Actions; event boş ama
    # created_at doluysa 2016 Travis; ikisi de boşsa status şemasındaki GitHub Actions kaydı.
    df["src"] = np.where(df.event.notna(), "gha", np.where(df.created_at.notna(), "travis", "gha"))

    # Zaman damgası her kaynakta farklı bir sütunda tutulduğu için hangisi doluysa onu alıyoruz.
    ts = df.created_at.fillna(df.timestamp).fillna(df.timestamp_raw)
    df["ts"] = pd.to_datetime(ts, utc=True, errors="coerce")

    # Sonuç bilgisi de kaynağa göre conclusion ya da status sütunundadır; eşleşmeyenler NaN kalır.
    label = df.conclusion.fillna(df.status)
    df["y"] = np.select([label.isin(FAIL_LABELS), label.isin(PASS_LABELS)], [1.0, 0.0], np.nan)

    # Etiketi ya da zamanı olmayan satırları atıyoruz. Yazar kimliği önce e-postadan, yoksa
    # kullanıcı adından alınır. Hiçbiri yoksa NaN bırakıyoruz; "unknown" yazsaydık bütün
    # bilinmeyen yazarlar tek bir sahte kişi gibi sayılır ve yazar geçmişi bozulurdu.
    df = df.dropna(subset=["y", "ts"])
    df["aid"] = df.author_email.fillna(df.author)

    if scope == "gha":
        df = df[df.src == "gha"]
    return df.sort_values("ts", kind="stable").reset_index(drop=True)
