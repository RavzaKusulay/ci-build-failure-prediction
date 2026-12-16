"""Projenin ortak ayarları.

Veri ve çıktı yolları, rastgelelik tohumu, bölme oranları, çalıştırma sonuçlarının
etikete nasıl çevrileceği ve modelin kullandığı özellik listeleri burada tanımlanır.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "final_research_dataset_MASTER.csv"
RESULTS_DIR = ROOT / "results"

SEED = 42
TRAIN_FRAC, VAL_FRAC = 0.70, 0.15  # zamana göre ilk %70 eğitim, sonraki %15 doğrulama; kalan %15 test

# Bir çalıştırmanın sonucunu ikili etikete çeviririz: başarısızsa 1, başarılıysa 0.
# skipped, cancelled ya da queued gibi sonuçlar build'in gerçekten geçip geçmediğini
# söylemediği için iki kümeye de girmez ve veriden çıkarılır.
FAIL_LABELS = {"failure", "failed", "errored", "startup_failure"}
PASS_LABELS = {"success", "passed"}

EVENTS = ["push", "pull_request", "schedule", "status", "issue_comment", "dynamic", "issues"]
EVENT_NAMES = EVENTS + ["other", "unknown"]
MAIN_BRANCHES = {"main", "master", "dev", "develop"}

# Commit özellikleri: build başlamadan önce zaten bilinen bilgiler. Hiçbiri build'in
# sonucundan ya da süresinden türetilmediği için modele sızıntı taşımaz.
EVENT_COLS = [f"ev_{e}" for e in EVENT_NAMES]
COMMIT_FEATURES = [
    "additions", "deletions", "churn", "files", "msg_len",
    "is_merge", "is_merge_na", "hour", "wday", "main_branch", "branch_na",
    "tsl", "tsl_na",
] + EVENT_COLS

# Geçmiş özellikleri: aynı depo ya da yazarın daha önceki build'lerinden hesaplanır
# (başarısızlık oranları, son sonuç, son beş build, önceki build'in süresi).
HISTORY_FEATURES = [
    "repo_fail", "repo_n", "auth_fail", "auth_n",
    "prev_res", "repo_r5", "prev_dur_log",
]
ALL_FEATURES = COMMIT_FEATURES + HISTORY_FEATURES

# Şu ham sütunlar bilerek modele verilmez, çünkü ancak build çalışırken ya da bittikten sonra
# oluşurlar: duration, updated_at, run_attempt, run_number, workflow_id ve n_runs (commit başına
# çalıştırma sayısı). Tek istisna önceki commit'in ilk çalıştırma süresidir (dur_first); bu değer
# prev_dur_log özelliğine dönüştürülür. Önceki build'in sonucu gibi bu süre de, o build bitmeden
# kesin olarak bilinemeyeceği için sıralamaya dayalı bir yaklaşıklıkla kullanılır.
