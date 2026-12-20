# E-commerce Customer Churn Classification

Membandingkan empat model klasifikasi (KNN, Naive Bayes, Random Forest, SVM) untuk memprediksi pelanggan e-commerce yang akan berhenti menggunakan layanan (*churn*). Dikerjakan dengan R untuk mata kuliah Kecerdasan Buatan (KCB), Matematika FMIPA Universitas Negeri Yogyakarta (2026).

## Latar belakang masalah

Mendapatkan pelanggan baru jauh lebih mahal daripada mempertahankan pelanggan lama. Kalau perusahaan bisa tahu lebih awal pelanggan mana yang berisiko churn, mereka bisa mengambil tindakan sebelum pelanggan itu pergi.

Datanya punya dua masalah utama:
- **Class imbalance**: perbandingan pelanggan tidak churn dan churn kira-kira 2,6 : 1, sehingga model cenderung menebak kelas mayoritas.
- **Kualitas data**: 14 kolom punya missing value, dan beberapa variabel transaksi punya banyak outlier.

## Tujuan

1. Membangun model yang bisa memprediksi apakah seorang pelanggan akan churn.
2. Membandingkan KNN, Naive Bayes, Random Forest, dan SVM untuk menemukan model terbaik.
3. Mencari faktor yang paling berpengaruh terhadap churn dan menyusun rekomendasi bisnis dari hasil tersebut.

## Dataset

[`data/ecommerce_customer_churn_dataset.csv`](data/ecommerce_customer_churn_dataset.csv) adalah *E-commerce Customer Churn Dataset* dari Kaggle, berisi 50.000 baris dan 25 kolom.

| Kelompok | Variabel |
|---|---|
| Demografi | Age, Gender, Country, City |
| Perilaku pengguna | Login_Frequency, Session_Duration_Avg, Pages_Per_Session, Mobile_App_Usage |
| Transaksi | Total_Purchases, Average_Order_Value, Lifetime_Value, Days_Since_Last_Purchase |
| Engagement | Email_Open_Rate, Social_Media_Engagement_Score, Product_Reviews_Written |
| Kebiasaan belanja | Cart_Abandonment_Rate, Wishlist_Items, Discount_Usage_Rate, Returns_Rate |
| Layanan | Customer_Service_Calls |
| Target | `Churned` (0 = tidak churn, 1 = churn) |

## Metode

### 1. Exploratory Data Analysis
Analisis distribusi target, histogram variabel numerik, boxplot untuk melihat outlier, matriks korelasi, serta pengecekan missing value dan data duplikat. Tidak ada baris duplikat.

### 2. Preprocessing
- **Cleaning**: kolom `City` dihapus karena kategorinya terlalu banyak. Baris yang mengandung NA dihapus (listwise deletion).
- **Feature engineering**: fitur baru `Avg_Annual_Transactions = Total_Purchases / Membership_Years`.
- **Outlier**: winsorizing pada persentil 5%–95%.
- **Encoding**: one-hot encoding untuk variabel kategorik.
- **Scaling**: normalisasi min-max, wajib untuk model berbasis jarak seperti KNN dan SVM.
- **Split**: stratified 70% train dan 30% test (`set.seed(123)`).
- **Imbalance**: SMOTE (K = 5) yang **hanya diterapkan pada data train**, supaya data test tetap mencerminkan distribusi kelas yang asli.

### 3. Modelling dan tuning

| Model | Cara tuning | Parameter terpilih |
|---|---|---|
| KNN | Kurva error rate + 10-fold CV (metrik AUC) | K = 3 |
| Naive Bayes | Bayesian optimization untuk Laplace smoothing (`fL`) dan `adjust` | fL = 1, adjust ≈ 0,57 |
| Random Forest | Random search dengan 5-fold CV, ntree = 100 | `mtry` terbaik (CV accuracy 91,92%) |
| SVM (RBF) | Grid search σ × C dengan 5-fold CV (metrik AUC), fitur near-zero variance dibuang dulu | σ = 0,05, C = 5 |

### 4. Evaluasi
Confusion matrix, accuracy, precision, recall, F1-score, dan kurva ROC/AUC, semuanya dihitung pada data test.

## Hasil

| Model | Accuracy | Precision | Recall | F1-Score |
|---|---|---|---|---|
| KNN (K=3) | 69,63% | 83,38% | 72,64% | 77,70% |
| Naive Bayes | 63,47% | 69,55% | 63,78% | 66,50% |
| **Random Forest** | **92,17%** | **93,79%** | **87,74%** | **90,67%** |
| SVM (RBF) | 84,39% | 75,69% | 62,95% | 68,73% |

**Random Forest adalah model terbaik.** Nilainya paling tinggi di keempat metrik, dan recall-nya juga tinggi. Recall penting di kasus churn karena pelanggan churn yang tidak terdeteksi (false negative) paling merugikan perusahaan.

### Faktor paling berpengaruh (variable importance Random Forest)

1. Customer_Service_Calls
2. Lifetime_Value
3. Cart_Abandonment_Rate
4. Age
5. Discount_Usage_Rate

Artinya, churn paling dipengaruhi oleh pengalaman dengan layanan pelanggan, nilai kontribusi pelanggan, hambatan saat checkout, profil demografis, dan sensitivitas terhadap harga.

### Rekomendasi bisnis

- **Layanan pelanggan**: pelanggan yang sering menghubungi CS adalah sinyal ketidakpuasan. Percepat respons dan perbaiki cara penanganan keluhan.
- **Loyalitas**: pelanggan dengan Lifetime Value rendah lebih berisiko churn. Gunakan program reward atau membership untuk mendorong mereka bertransaksi lagi.
- **Checkout**: Cart Abandonment Rate yang tinggi menandakan ada hambatan. Sederhanakan proses checkout dan kirim pengingat untuk keranjang yang ditinggalkan.
- **Segmentasi**: sesuaikan strategi pemasaran dengan kelompok usia.
- **Promosi**: berikan diskon yang dipersonalisasi daripada diskon besar terus-menerus.

## Struktur repo

```
R/kcb_churn_knn_svm.R   EDA, preprocessing, model KNN dan SVM
data/                       dataset
```

## Menjalankan

Jadikan folder repo ini sebagai working directory di R/RStudio, lalu jalankan:

```r
install.packages(c("ggplot2", "dplyr", "tidyr", "corrplot", "caret",
                   "smotefamily", "class", "pROC", "kernlab"))
source("R/kcb_churn_knn_svm.R")
```

## Tim

Proyek kelompok: Siti Faltipah Hayani (Random Forest), **Aifa Maladina Ulya** (preprocessing, KNN, SVM), dan Alya Putri Medilasari (EDA, Naive Bayes).
