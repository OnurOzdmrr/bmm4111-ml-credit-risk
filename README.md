# BMM4111 Makine Öğrenmesi Dönem Ödevi

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/OnurOzdmrr/bmm4111-ml-credit-risk/blob/main/BMM4111_Donem_Odevi_ML.ipynb)

**Balıkesir Üniversitesi, Bilgisayar Mühendisliği Bölümü**  
**Öğrenci:** Muhammet Onur Özdemir  
**Konu:** Bir Veri Kümesi, Üç Problem: Sınıflandırma, Regresyon ve Kümeleme

Bu depoda tek bir açık kaynak veri kümesi üzerinde uçtan uca **Sınıflandırma**, **Regresyon** ve **Kümeleme** uygulamaları yer almaktadır. Tüm veri bölme, çapraz doğrulama ve modelleme adımları veri sızıntısı önlenecek şekilde `sklearn.pipeline.Pipeline` yapısıyla kurulmuş ve sonuçların yeniden üretilebilmesi için `RANDOM_STATE = 42` olarak sabitlenmiştir.

---

## 1. Veri Kümesi ve Kaynak Bilgisi

- **Veri Kümesi:** Credit Risk Dataset
- **Açık Kaynak Bağlantısı:** [OpenML ID: 43454](https://www.openml.org/d/43454) (Orijinal kaynak: Kaggle `laotse/credit-risk-dataset`)
- **Ham Boyut:** `32.581` gözlem, `12` sütun
- **Temizlik Sonrası Boyut:** `32.409` gözlem (`165` birebir tekrar eden satır ve `7` fiziksel olarak imkânsız kayıt [`person_age > 100` veya `person_emp_length > 60`] bölme öncesinde çıkarılmıştır)
- **Ortak Özellikler (`X`, 10 adet):**
  - **Sayısal (6):** `person_age`, `person_income`, `person_emp_length`, `loan_amnt`, `loan_percent_income`, `cb_person_cred_hist_length`
  - **Kategorik (4):** `person_home_ownership`, `loan_intent`, `loan_grade`, `cb_person_default_on_file`
- **Üç Görevde Hedef Ayrımı:**
  1. **Sınıflandırma:** Hedef `loan_status` (`0`: Ödendi `%78,13`, `1`: Temerrüt `%21,87`). `loan_int_rate` özellik olarak kullanılmaz.
  2. **Regresyon:** Hedef `loan_int_rate` (faiz oranı `%5,42 - %23,22`; hedefi eksik `3.094` satır doldurulmadan çıkarılır, `n = 29.315`). `loan_status` özellik olarak kullanılmaz.
  3. **Kümeleme:** Gözetimsiz öğrenme; hem `loan_status` hem `loan_int_rate` tamamen çıkarılır.

---

## 2. Depo İçeriği

```text
.
├── BMM4111_Donem_Odevi_ML.ipynb   # Google Colab'da açılıp çalıştırılabilen ana Jupyter defteri
├── src/
│   └── ml_pipeline.py             # Tüm deneyleri, tabloları ve grafikleri üreten Python betiği
├── data/
│   └── credit_risk_dataset.csv    # OpenML ID 43454 yerel kopyası (yoksa otomatik indirilir)
├── figures/                       # EDA, ANN deneyi, karmaşıklık matrisi, regresyon ve kümeleme grafikleri
├── results/
│   ├── metrics_summary.json       # Tüm metriklerin JSON kaydı
│   └── summary_tables.md          # Özet karşılaştırma tabloları
├── requirements.txt               # Gerekli Python paketleri
└── README.md
```

---

## 3. Çalıştırma Adımları

### Google Colab Üzerinde Çalıştırma
1. [Google Colab](https://colab.research.google.com/) sayfasında **GitHub** sekmesinden bu deponun bağlantısını açıp `BMM4111_Donem_Odevi_ML.ipynb` dosyasını seçin.
2. Ek bir kurulum yapmanıza gerek yoktur; yerel CSV dosyası bulunmadığında defter veri kümesini OpenML (`ID=43454`) üzerinden otomatik indirir.
3. Üst menüden **Çalışma Zamanı -> Tümünü Çalıştır** seçeneği ile tüm hücreleri sırayla çalıştırabilirsiniz.

### Yerel Bilgisayarda Çalıştırma (Python 3.10+)
```bash
pip install -r requirements.txt
python src/ml_pipeline.py
```
Komut tamamlandığında tüm grafikler `figures/` klasörüne, metrik ve tablo çıktıları `results/` klasörüne kaydedilir.

---

## 4. Özet Deney Sonuçları

### 4.1 Sınıflandırma (`loan_status`, 5-Katlı Stratified CV, Test `n = 6.482`)

| Model | CV (F1) | Eğitim (F1) | Test (F1) | Test Macro-F1 | Test Accuracy | Precision | Recall |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline (En Sık Sınıf) | `0.0000` | `0.0000` | `0.0000` | `0.4386` | `0.7812` | `0.0000` | `0.0000` |
| Logistic Regression | `0.6472` | `0.6481` | `0.6439` | `0.7803` | `0.8650` | `0.7613` | `0.5578` |
| Random Forest (Kısıtsız) | `0.8213` | `1.0000` | `0.8327` | `0.8965` | `0.9358` | `0.9691` | `0.7299` |
| Random Forest (Düzenlileştirilmiş) | `0.8179` | `0.8447` | `0.8278` | `0.8938` | `0.9347` | `0.9788` | `0.7172` |
| ANN (MLP: 128-64, α=0.1, ES) | `0.7863` | `0.7993` | `0.7886` | `0.8696` | `0.9198` | `0.9309` | `0.6841` |

### 4.2 Regresyon (`loan_int_rate`, 5-Katlı CV, Test `n = 5.863`, Hücreler: Eğitim / Test)

| Model | CV (RMSE) | MAE | MSE | RMSE | R² | MAPE (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline (Ortalama) | `3.2420` | `2.695 / 2.690` | `10.511 / 10.497` | `3.242 / 3.240` | `0.0000 / -0.0001` | `28.09 / 28.15` |
| Ridge (α=0.1) | `0.9989` | `0.785 / 0.809` | `0.995 / 1.072` | `0.998 / 1.035` | `0.9053 / 0.8979` | `8.00 / 8.25` |
| Random Forest (Kısıtsız) | `0.9985` | `0.287 / 0.785` | `0.136 / 1.027` | `0.368 / 1.014` | `0.9871 / 0.9021` | `2.92 / 8.03` |
| Random Forest (Düzenlileştirilmiş) | `0.9900` | `0.725 / 0.794` | `0.846 / 1.036` | `0.920 / 1.018` | `0.9195 / 0.9013` | `7.36 / 8.11` |
| ANN (MLP: 64-32, α=1e-3, ES) | `1.0010` | `0.777 / 0.812` | `0.971 / 1.080` | `0.985 / 1.039` | `0.9076 / 0.8971` | `7.91 / 8.27` |

### 4.3 Kümeleme (K-Means, `k = 4`, `StandardScaler` Sonrası, Silhouette = `0.2707`)

- **Küme 0 (`%26,2`, `n=8.489`):** Genç yaşta olup yüksek kredi tutarı (`$15.729`) ve yüksek borç/gelir oranı (`0,30`) taşıyan başvurular.
- **Küme 1 (`%51,7`, `n=16.767`):** Genç, düşük kredi tutarlı (`$6.050`) ve çoğunlukla kiracı olan ana müşteri grubu.
- **Küme 2 (`%9,5`, `n=3.093`):** Ortalama `41,5` yaşında ve uzun kredi geçmişine (`14,7` yıl) sahip olgun başvuranlar.
- **Küme 3 (`%12,5`, `n=4.060`):** Yüksek gelirli (`$118.245`), uzun iş kıdemli (`11,2` yıl) ve çoğunlukla ipotekli ev sahibi (`%64,9`) profesyoneller.

---

## 5. Veri Sızıntısı ve Deney Tasarımı Notları

- Eksik değer doldurma, ölçekleme ve kategorik kodlama işlemleri `Pipeline` içinde yalnız eğitim katmanlarından öğrenilir.
- Ham verideki `165` tekrar eden satır eğitim/test bölmesinden önce temizlenerek veri çakışması engellenmiştir.
- Tüm model ve hiperparametre seçimleri yalnız eğitim kümesindeki 5-katlı çapraz doğrulama ile yapılmış, test kümesi yalnızca nihai değerlendirmede kullanılmıştır.
- Sonuçların tekrar edilebilir olması için `RANDOM_STATE = 42` sabitlenmiştir.
