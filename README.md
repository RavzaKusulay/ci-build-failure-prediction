# CI Build Başarısızlık Tahmini

Bu proje, bir CI build'inin başarısız olup olmayacağını build daha çalışmadan tahmin etmeye çalışır. Model yalnızca build başlamadan önce bilinen bilgileri kullanır: commit'in büyüklüğü, dalı, tetikleyen olay ve aynı depo ile yazarın geçmiş build'leri. Problem ikili bir sınıflandırmadır; başarısız build 1, başarılı build 0 olarak etiketlenir. Veri GitHub Actions ve Travis CI kayıtlarından oluşur.

## Kurulum ve çalıştırma
```bash
pip install -r requirements.txt
# Veriyi indirip data/ klasörüne koyun (bkz. "Veri" bölümü), ardından:
python run_experiments.py --data data/final_research_dataset_MASTER.csv --scope both   # tam deney
python -m pytest -q                                                                   # sızıntı testleri
python run_experiments.py --fast --scope gha --out /tmp/fast                          # yaklaşık 2 dakikalık deneme
```
`--fast` seçeneği küçük bir hiperparametre ızgarası ve az sayıda bootstrap örneğiyle çalışır. Yalnızca kodun uçtan uca çalıştığını hızlıca görmek içindir; sonuçları raporda kullanılmamalıdır.

## Çıktılar
Her kapsamın (`gha`, `pooled`) çıktıları `results/<kapsam>/` klasörüne yazılır.

| Dosya | İçerik |
|---|---|
| `dataset_info.json` | Build ve depo sayıları, kümelerin büyüklüğü ve başarısızlık oranları |
| `metrics.csv` | Her model için, SMOTE'lu ve SMOTE'suz olarak test metrikleri ve %95 güven aralıkları |
| `roc_pr.png` | ROC ve kesinlik-duyarlılık eğrileri |
| `cost_tradeoff.{csv,png}` | Farklı eşiklerde atlanan başarısız build oranı ve kazanılan süre. Eşik doğrulama kümesinde, F1'e göre ya da %90, %95 ve %99 duyarlılığı sağlayacak şekilde seçilir |
| `paired_auc.csv` | Model çiftleri arasındaki AUC farkı (eşleştirilmiş bootstrap) |
| `paired_saved_at5.csv` | Atlanan başarısız oranı %5 iken kazanılan süredeki model farkları |
| `saved_at_fixed_fail.csv` | Belirli atlanan başarısız oranlarında kazanılan süre (aşağıdaki nota bakın) |
| `feature_importance.{csv,png}` | Ana modelde özelliklerin önemi (permütasyon yöntemi) |
| `ablation_features.{csv,png}` | Yalnızca commit, yalnızca geçmiş ve tüm özelliklerle elde edilen AUC |
| `split_comparison.{csv,png}` | Aynı modelin kronolojik ve rastgele bölmedeki AUC'si |
| `errors_by_event.csv`, `errors_by_repo.csv` | Hataların event türüne ve depoya göre dağılımı |

`saved_at_fixed_fail.csv` iki tür satır içerir ve bunlar ayrı okunmalıdır. "Test taraması (üst sınır)" satırlarında eşik doğrudan test kümesine bakılarak seçilir. Bu satırlar ulaşılabilecek en iyi değeri gösterir ama gerçek kullanımda bu eşik önceden bilinemez. "Doğrulamada seçilen eşik" satırlarında ise eşik doğrulama kümesinde belirlenir ve testte gerçekte ne olduğu ölçülür. Uygulamada beklenecek sonuç bu satırlardadır.

## Veri
Proje GADFPD veri setini kullanır: *A comprehensive GitHub Actions dataset for CI/CD pipeline failure prediction* (Mendeley Data, DOI 10.17632/mggwn7rj9f.1). Dosya 194 MB olduğu için repoya eklenmedi. İndirip `data/final_research_dataset_MASTER.csv` adıyla kaydetmeniz yeterlidir. Lisans koşulları için Mendeley sayfasına bakın ve veri setine atıf verin.

Dosyada üç kaynak bir aradadır: iki farklı şemada tutulmuş 2025-26 GitHub Actions kayıtları ve 2016 tarihli Travis kayıtları. Aynı çalıştırma bazen hem GHA şemasında hem status şemasında ayrı satırlar olarak yer alır. Bu satırların bilgileri birbirini tamamladığı için, her sütunda ilk dolu değer alınarak tek satırda birleştirilir.

Ana deney `--scope gha` ile yalnızca GitHub Actions kayıtlarını kullanır. `--scope pooled` Travis kayıtlarını da ekler. İki dönem arasında yıllar ve platform farkı olduğu için bu ikincil bir deneydir.

## Yöntem
| Adım | Uygulama |
|---|---|
| Etiket | `success` ve `passed` başarılı (0); `failure`, `failed`, `errored` ve `startup_failure` başarısız (1) sayılır. `skipped` ya da `cancelled` gibi sonucu belirsiz çalıştırmalar veriden çıkarılır. |
| Tahmin birimi | Commit, yani build. Bir commit'in çalıştırmalarından herhangi biri başarısızsa build başarısız sayılır. |
| Eksik değerler | Bazı alanlar belirli kaynaklarda hiç yoktur. Bu eksiklik `_na` ile biten ayrı göstergelerle modele verilir. Kalan boşluklar eğitim verisinin medyanıyla doldurulur. |
| Kodlama | Event türü sabit bir kategori listesiyle one-hot kodlanır; listede olmayanlar `other`, boş olanlar `unknown` olur. Dal adından "ana dal mı" göstergesi türetilir. |
| Ölçekleme | Yalnızca Lojistik Regresyon için `StandardScaler` kullanılır; ölçek eğitim verisinden öğrenilir. |
| Bölme | Build'ler zamana göre sıralanır: ilk %70 eğitim, sonraki %15 doğrulama, son %15 test kümesidir. |
| Sınıf dengesizliği | SMOTE yalnızca eğitim kümesine uygulanır. Etkisini görmek için her model SMOTE'suz olarak da eğitilir. |
| Modeller | Random Forest ana modeldir; Lojistik Regresyon ve XGBoost karşılaştırma modelleridir. Hiperparametreler ve karar eşiği doğrulama kümesinde seçilir. |
| Metrikler | Kesinlik, duyarlılık, F1, AUC ve PR-AUC'nin yanında CI'ya özgü üç metrik raporlanır: atlanan başarısız build oranı, atlanan build oranı ve kazanılan süre. Kazanılan süre, atlanan build'lerin süresinin toplam süreye oranıdır. Bir build atlandığında commit'in bütün çalıştırmaları atlanmış olur, bu yüzden build süresi bu çalıştırmaların toplamı olarak alınır. Güven aralıkları bootstrap ile hesaplanır. |
| Analizler | Permütasyon ile özellik önemi, özellik grubu ablasyonu, event ve depo bazında hata dağılımı, kronolojik ve rastgele bölmenin karşılaştırılması, modeller arası eşleştirilmiş bootstrap testi. |

## Sızıntı önlemleri
Modelin, gerçek kullanımda tahmin anında bilinemeyecek hiçbir bilgiyi görmemesi için şu kurallar uygulanır:

- Build çalışırken ya da bittikten sonra oluşan sütunlar modele verilmez: build'in kendi süresi (`duration`), `updated_at`, `run_attempt`, `run_number`, `workflow_id` ve commit başına çalıştırma sayısı. Tek istisna, önceki commit'in ilk çalıştırma süresidir; `prev_dur_log` özelliği bundan türetilir. Toplam süre yerine ilk çalıştırmanın süresinin kullanılmasının nedeni, toplam sürenin commit'in kaç workflow tetiklediğini dolaylı olarak taşımasıdır (`config.py`).
- Depo ve yazar başarısızlık oranı, önceki build'in sonucu ve süresi gibi geçmiş özellikleri yalnızca zamanda daha önce gelen build'lerden hesaplanır. `tests/test_leakage.py` bunu doğrular.
- Aynı commit iki farklı kümede yer alamaz. `chronological_split`, kümelerin zaman sırasını da ayrıca kontrol eder.
- Test kümesi hiperparametre ya da eşik seçiminde hiç kullanılmaz.

## Sınırlılıklar
- Önceki build'in sonucu ve süresi aslında o build bitince öğrenilir. `prev_res` ve `prev_dur_log` hesaplanırken yalnızca build'lerin sırasına bakıldığı için bu zamanlama yaklaşık kabul edilir.
- Bir commit ne kadar çok çalıştırma tetiklerse başarısız sayılma olasılığı o kadar artar, çünkü tek bir başarısız çalıştırma bütün build'i başarısız yapar. Bu eğilim etiketin içinde kalır.
- Veride build başına commit sayısı bulunmaz.
- SMOTE'suz modellerde sınıf ağırlığı gibi ek bir dengesizlik önlemi yoktur; dengesizlik yalnızca karar eşiği doğrulamada ayarlanarak ele alınır.
- Status şemasındaki kayıtlarda yazar e-posta yerine kullanıcı adıyla geçer. Bu yüzden aynı kişi iki ayrı yazar olarak sayılabilir.
- Bootstrap tek tek build'leri yeniden örnekler. Oysa yakın zamandaki build'ler birbirine benzediği için güven aralıkları yaklaşıktır.
- Sonuçlar tek bir zaman dilimine, son %15'lik test dönemine dayanır. Farklı dönemlere ve CI platformlarına ne kadar genellenebildiği ayrıca sınanmalıdır.
