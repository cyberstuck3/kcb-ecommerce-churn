# ============================================================
# 1. LOAD LIBRARY
# ============================================================
library(ggplot2)
library(dplyr)
library(tidyr)
library(corrplot)
library(caret)
library(smotefamily)
library(class)      
library(pROC)       


# ============================================================
# 2. LOAD DATA
# ============================================================
data <- read.csv("data/ecommerce_customer_churn_dataset.csv", stringsAsFactors = FALSE)

# ============================================================
# 3. EKSPLORASI AWAL
# ============================================================
cat("=== STRUKTUR DATA ===\n")
str(data)

cat("\n=== SUMMARY ===\n")
summary(data)

cat("\n=== MISSING VALUES per KOLOM ===\n")
print(colSums(is.na(data)))

cat("\n=== PROPORSI MISSING (%) ===\n")
print(round(colSums(is.na(data)) / nrow(data) * 100, 2))


# ============================================================
# 4. KONVERSI TIPE DATA
# ============================================================
data <- data %>%
  mutate(
    Gender         = as.factor(Gender),
    Country        = as.factor(Country),
    City           = as.factor(City),
    Signup_Quarter = as.factor(Signup_Quarter),
    Churned        = factor(Churned,
                            levels = c(0, 1),
                            labels = c("No", "Yes"))
  )

# ============================================================
# 5. EXPLORATORY DATA ANALYSIS (EDA)
# ============================================================

# 5.1 Distribusi Target — cek imbalance sejak awal
cat("\n=== DISTRIBUSI CHURN (SEBELUM SMOTE) ===\n")
print(data %>% count(Churned) %>% mutate(pct = round(n / sum(n) * 100, 2)))

ggplot(data, aes(x = Churned, fill = Churned)) +
  geom_bar(color = "black") +
  geom_text(stat = "count", aes(label = after_stat(count)), vjust = -0.5) +
  scale_fill_manual(values = c("steelblue", "tomato")) +
  theme_minimal(base_size = 13) +
  labs(title = "Distribusi Kelas Target (Churned)",
       subtitle = "Sebelum SMOTE",
       x = "Status Churn", y = "Jumlah")

# 5.2 Histogram Variabel Numerik
num_cols <- c("Age", "Membership_Years", "Login_Frequency",
              "Session_Duration_Avg", "Pages_Per_Session",
              "Cart_Abandonment_Rate", "Wishlist_Items",
              "Total_Purchases", "Average_Order_Value",
              "Days_Since_Last_Purchase", "Discount_Usage_Rate",
              "Returns_Rate", "Email_Open_Rate",
              "Customer_Service_Calls", "Product_Reviews_Written",
              "Social_Media_Engagement_Score", "Mobile_App_Usage",
              "Payment_Method_Diversity", "Lifetime_Value",
              "Credit_Balance")

data_long <- data %>%
  dplyr::select(all_of(num_cols)) %>%
  pivot_longer(cols = everything())

ggplot(data_long, aes(x = value)) +
  geom_histogram(bins = 30, fill = "steelblue", color = "white", alpha = 0.8) +
  facet_wrap(~name, scales = "free") +
  theme_minimal(base_size = 10) +
  labs(title = "Distribusi Variabel Numerik")

# 5.3 Boxplot — cek outlier
ggplot(data_long, aes(x = name, y = value)) +
  geom_boxplot(fill = "orange", outlier.alpha = 0.3) +
  theme_minimal(base_size = 9) +
  theme(axis.text.x = element_text(angle = 45, hjust = 1)) +
  labs(title = "Boxplot Variabel Numerik", x = NULL, y = NULL)

# 5.4 Korelasi antar variabel numerik
cor_matrix <- cor(data[, num_cols], use = "pairwise.complete.obs")

corrplot(
  cor_matrix,
  method  = "circle",
  type    = "upper",
  order   = "hclust",
  tl.cex  = 0.75,
  cl.cex  = 0.9,
  title   = "Korelasi Variabel Numerik",
  mar     = c(0, 0, 1, 0)
)

# 6. DATA CLEANING
data_clean <- data %>%
  dplyr::select(-City) %>%
  na.omit()

cat("\n=== UKURAN DATASET SETELAH na.omit() ===\n")
cat("Baris  :", nrow(data_clean), "\n")
cat("Kolom  :", ncol(data_clean), "\n")

# 7. FEATURE ENGINEERING
data_clean <- data_clean %>%
  mutate(
    Avg_Annual_Transactions = ifelse(
      Membership_Years == 0, 0,
      Total_Purchases / Membership_Years
    )
  )

# 8. HANDLING OUTLIER (Winsorizing 5%-95%)
cap_outliers <- function(x) {
  if (is.numeric(x)) {
    caps <- quantile(x, c(0.05, 0.95), na.rm = TRUE)
    x    <- pmin(pmax(x, caps[1]), caps[2])
  }
  return(x)
}

data_ml <- data_clean %>%
  mutate(across(where(is.numeric), cap_outliers))

# ============================================================
# Visualisasi Perbandingan Sebelum vs Sesudah Winsorizing
# ============================================================

# 1. Pilih variabel numerik utama yang ingin divisualisasikan
vars_to_plot <- c("Total_Purchases", "Membership_Years", "Avg_Annual_Transactions")

# 2. Siapkan data sebelum Winsorizing (dari data_clean)
df_sebelum <- data_clean %>%
  dplyr::select(all_of(vars_to_plot)) %>%
  mutate(Kondisi = "Sebelum Winsorizing")

# 3. Siapkan data sesudah Winsorizing (dari data_ml)
df_sesudah <- data_ml %>%
  dplyr::select(all_of(vars_to_plot)) %>%
  mutate(Kondisi = "Sesudah Winsorizing")

# 4. Gabungkan kedua dataset
df_outlier_plot <- rbind(df_sebelum, df_sesudah)

# 5. Kunci urutan faktor agar "Sebelum" selalu di kiri pada grafik
df_outlier_plot$Kondisi <- factor(df_outlier_plot$Kondisi, 
                                  levels = c("Sebelum Winsorizing", "Sesudah Winsorizing"))

# 6. Ubah format data menjadi 'long' agar bisa dipisahkan panelnya oleh ggplot
df_long <- df_outlier_plot %>%
  pivot_longer(cols = all_of(vars_to_plot), names_to = "Variabel", values_to = "Nilai")

# 7. Membuat Boxplot Berdampingan
ggplot(df_long, aes(x = Kondisi, y = Nilai, fill = Kondisi)) +
  geom_boxplot(outlier.color = "red", outlier.alpha = 0.6) +
  facet_wrap(~ Variabel, scales = "free_y") +
  scale_fill_manual(values = c("Sebelum Winsorizing" = "#FAD7A1", 
                               "Sesudah Winsorizing" = "#AED6F1")) +
  theme_minimal(base_size = 13) +
  labs(
    title = "Efek Winsorizing (5% - 95%) pada Variabel Numerik",
    subtitle = "Perbandingan Distribusi Outlier Sebelum dan Sesudah Penanganan",
    x = NULL,
    y = "Nilai",
    fill = "Kondisi Data"
  ) +
  theme(
    axis.text.x = element_blank(), # Sembunyikan teks sumbu X agar rapi (sudah ada legend)
    legend.position = "bottom",
    strip.text = element_text(face = "bold", size = 12)
  )

# 9. ENCODING (ONE-HOT) — variabel kategorik
fitur <- data_ml %>% dplyr::select(-Churned) 

dummy_model  <- dummyVars(" ~ .", data = fitur, fullRank = TRUE)
data_encoded <- data.frame(predict(dummy_model, newdata = fitur))

# 10. SCALING (MIN-MAX) — wajib untuk KNN (distance-based)
preproc    <- preProcess(data_encoded, method = "range")
data_scaled <- predict(preproc, data_encoded)

# 11. SPLIT DATA — 70 % TRAIN : 30 % TEST
data_final <- cbind(data_scaled, Churned = data_ml$Churned)
set.seed(123)   

train_index <- createDataPartition(
  data_final$Churned,
  p    = 0.70,   # 70 % training
  list = FALSE
)

train_data <- data_final[ train_index, ]
test_data  <- data_final[-train_index, ]
print(table(train_data$Churned))
print(table(test_data$Churned))

# ============================================================
# 12. HANDLE IMBALANCE (SMOTE) — hanya pada TRAIN
# ============================================================

# PERBAIKAN: ganti data_ready → train_data
smote_result <- SMOTE(
  X      = train_data %>% dplyr::select(-Churned),
  target = train_data$Churned,
  K      = 5
)

train_ready <- smote_result$data %>%
  rename(Churned = class) %>%
  mutate(Churned = factor(Churned, levels = c("No", "Yes")))

cat("\n=== DISTRIBUSI KELAS TRAIN SETELAH SMOTE ===\n")
print(table(train_ready$Churned))

# Pisahkan fitur & label
X_train <- train_ready %>% dplyr::select(-Churned)
y_train <- train_ready$Churned

X_test  <- test_data %>% dplyr::select(-Churned)
y_test  <- test_data$Churned
# ============================================================
# Visualisasi Perbandingan Sebelum vs Sesudah SMOTE
# ============================================================

# 1. Menyiapkan data frekuensi sebelum SMOTE
dist_sebelum <- as.data.frame(table(data_ready$Churned))
dist_sebelum$Kondisi <- "Sebelum SMOTE"

# 2. Menyiapkan data frekuensi sesudah SMOTE
dist_sesudah <- as.data.frame(table(train_ready$Churned))
dist_sesudah$Kondisi <- "Sesudah SMOTE"

# 3. Menggabungkan kedua data
df_smote_plot <- rbind(dist_sebelum, dist_sesudah)
colnames(df_smote_plot)[1] <- "Churned" # Mengubah nama kolom pertama menjadi Churned

# 4. Mengunci urutan faktor agar "Sebelum SMOTE" selalu di kiri pada grafik
df_smote_plot$Kondisi <- factor(df_smote_plot$Kondisi, 
                                levels = c("Sebelum SMOTE", "Sesudah SMOTE"))

# 5. Membuat Bar Chart berdampingan
ggplot(df_smote_plot, aes(x = Kondisi, y = Freq, fill = Churned)) +
  geom_bar(stat = "identity", position = "dodge", color = "black", alpha = 0.8) +
  geom_text(aes(label = Freq), position = position_dodge(width = 0.9), 
            vjust = -0.5, size = 5, fontface = "bold") +
  scale_fill_manual(values = c("No" = "steelblue", "Yes" = "tomato")) +
  theme_minimal(base_size = 14) +
  labs(
    title = "Perbandingan Distribusi Kelas pada Data Train",
    subtitle = "Efek Penyeimbangan Data Menggunakan SMOTE",
    x = "Tahapan Data",
    y = "Jumlah Observasi",
    fill = "Status Churn"
  ) +
  theme(legend.position = "top")

# ============================================================
# 13. PENENTUAN K OPTIMAL
# ============================================================

# (a) Heuristik
k_awal <- round(sqrt(nrow(X_train)))
if (k_awal %% 2 == 0) k_awal <- k_awal + 1
cat(sprintf("\n>>> K heuristik (sqrt + ganjil) = %d <<<\n", k_awal))

# (b) Error Rate Plot
# Menggunakan SELURUH X_train (lebih akurat dari subset acak)
k_range    <- seq(1, 21, by = 2)
error_rate <- numeric(length(k_range))

cat("\n--- Error Rate Plot (menggunakan seluruh X_train) ---\n")
set.seed(123)
for (i in seq_along(k_range)) {
  k       <- k_range[i]
  pred_k  <- knn(
    train = X_train,
    test  = X_test,
    cl    = y_train,
    k     = k
  )
  error_rate[i] <- mean(pred_k != y_test)
  cat(sprintf("  K = %2d | Error Rate = %.4f\n", k, error_rate[i]))
}

k_best_err <- k_range[which.min(error_rate)]
cat(sprintf("\n>>> K terbaik dari Error Rate Plot = %d <<<\n", k_best_err))

df_err <- data.frame(K = k_range, Error_Rate = error_rate)

ggplot(df_err, aes(x = K, y = Error_Rate)) +
  geom_line(color = "steelblue", linewidth = 1.2) +
  geom_point(color = "red", size = 3) +
  geom_vline(xintercept = k_best_err, linetype = "dashed",
             color = "darkgreen", linewidth = 0.8) +
  annotate("text", x = k_best_err + 0.5, y = max(error_rate),
           label = paste("K =", k_best_err), color = "darkgreen", hjust = 0) +
  scale_x_continuous(breaks = k_range) +
  labs(
    title    = "Error Rate vs Nilai K (KNN)",
    subtitle = "Pilih K pada titik 'elbow' atau error minimum",
    x        = "Nilai K",
    y        = "Error Rate (Test Set)"
  ) +
  theme_minimal(base_size = 13)

# (c) 10-Fold Cross-Validation via caret
cat("\n--- 10-Fold Cross-Validation (metrik: ROC) ---\n")

# 1. Bersihkan sisa 'program' paralel di memori RStudio
unregister_dopar <- function() {
  env <- foreach:::.foreachGlobals
  rm(list=ls(name=env), pos=env)
}
tryCatch(unregister_dopar(), error = function(e) {})

# 2. Tambahkan allowParallel = FALSE agar prosesnya berurutan dan aman
ctrl_cv <- trainControl(
  method          = "cv",
  number          = 10,
  classProbs      = TRUE,
  summaryFunction = twoClassSummary,
  savePredictions = "final",
  allowParallel   = FALSE    
)

set.seed(123)
knn_cv <- train(
  x         = X_train,
  y         = y_train,
  method    = "knn",
  trControl = ctrl_cv,
  tuneGrid  = expand.grid(k = seq(1, 21, by = 2)),
  metric    = "ROC"
)

print(knn_cv)
plot(knn_cv,
     main = "10-Fold CV: AUC-ROC vs K",
     xlab = "Nilai K", ylab = "AUC-ROC (CV)")

k_optimal <- knn_cv$bestTune$k
cat(sprintf("\n>>> K OPTIMAL (10-Fold CV, ROC) = %d <<<\n", k_optimal))

# ============================================================
# 14. TRAINING MODEL KNN FINAL
# ============================================================
set.seed(123)
pred_knn <- knn(
  train = X_train,
  test  = X_test,
  cl    = y_train,
  k     = k_optimal,
  prob  = TRUE
)

cat(sprintf("\n=== MODEL KNN FINAL (K = %d) — PREDIKSI SELESAI ===\n",
            k_optimal))
cat("Distribusi prediksi:\n")
print(table(pred_knn))


# ============================================================
# 15. EVALUASI MODEL
# ============================================================

# 15.1 Confusion Matrix
cm <- confusionMatrix(
  data      = pred_knn,
  reference = y_test
)
print(cm)

# Ringkasan metrik
cat("\n========== METRIK EVALUASI KNN ==========\n")
cat(sprintf("Accuracy    : %.4f  (%.2f%%)\n",
            cm$overall["Accuracy"],
            cm$overall["Accuracy"] * 100))
cat(sprintf("Sensitivity : %.4f  (Recall — seberapa banyak churn terdeteksi)\n",
            cm$byClass["Sensitivity"]))
cat(sprintf("Specificity : %.4f  (seberapa banyak non-churn teridentifikasi)\n",
            cm$byClass["Specificity"]))
cat(sprintf("Precision   : %.4f  (Pos Pred Value — akurasi prediksi 'Churn')\n",
            cm$byClass["Pos Pred Value"]))
cat(sprintf("F1-Score    : %.4f  (harmonic mean Precision & Recall)\n",
            cm$byClass["F1"]))
cat(sprintf("Kappa       : %.4f  (akurasi berbobot; >0.6 = baik)\n",
            cm$overall["Kappa"]))
cat("==========================================\n")

# 15.2 Visualisasi Confusion Matrix
cm_df <- as.data.frame(cm$table)

ggplot(cm_df, aes(x = Reference, y = Prediction, fill = Freq)) +
  geom_tile(color = "white", linewidth = 0.8) +
  geom_text(aes(label = Freq), size = 8, fontface = "bold", color = "white") +
  scale_fill_gradient(low = "#AED6F1", high = "#1A5276") +
  labs(
    title    = paste0("Confusion Matrix — KNN (K = ", k_optimal, ")"),
    subtitle = "Prediksi Churn Pelanggan E-Commerce",
    x        = "Kelas Aktual",
    y        = "Kelas Prediksi",
    fill     = "Frekuensi"
  ) +
  theme_minimal(base_size = 14)

# 15.3 Kurva ROC menggunakan pROC (lebih proper dari twoClassSummary)
prob_raw    <- attr(pred_knn, "prob")

# prob dari knn() = prob kelas PEMENANG → koreksi agar selalu prob "Churn"
prob_churn  <- ifelse(pred_knn == "Churn", prob_raw, 1 - prob_raw)

roc_obj     <- roc(
  response  = y_test,
  predictor = prob_churn,
  levels    = c("No", "Yes"),
  direction = "<"
)

auc_val <- auc(roc_obj)
cat(sprintf("\nAUC-ROC : %.4f\n", auc_val))

plot(
  roc_obj,
  col       = "steelblue",
  lwd       = 2,
  main      = paste0("Kurva ROC — KNN (K = ", k_optimal,
                     ", AUC = ", round(auc_val, 4), ")"),
  print.auc = TRUE
)
abline(a = 0, b = 1, lty = 2, col = "gray60")   # garis random classifier


# ============================================================
# 16. INTERPRETASI & RINGKASAN AKHIR
# ============================================================
cat("\n")
cat("============================================================\n")
cat("  RINGKASAN HASIL — KNN PREDIKSI CHURN E-COMMERCE\n")
cat("============================================================\n")
cat(sprintf("  Dataset awal          : ~50.000 baris\n"))
cat(sprintf("  Setelah na.omit()     : %d baris\n", nrow(data_clean)))
cat(sprintf("  Split                 : 70%% train / 30%% test\n"))
cat(sprintf("  SMOTE                 : hanya pada train set\n"))
cat(sprintf("  Train (setelah SMOTE) : %d baris\n", nrow(train_ready)))
cat(sprintf("  Test (asli)           : %d baris\n", nrow(test_data)))
cat(sprintf("  Jumlah fitur          : %d\n", ncol(X_train)))
cat(sprintf("  K optimal (10-Fold CV): %d\n", k_optimal))
cat(sprintf("  Accuracy              : %.2f%%\n",
            cm$overall["Accuracy"] * 100))
cat(sprintf("  Recall (Sensitivity)  : %.4f\n",
            cm$byClass["Sensitivity"]))
cat(sprintf("  Precision             : %.4f\n",
            cm$byClass["Pos Pred Value"]))
cat(sprintf("  F1-Score (Churn)      : %.4f\n",
            cm$byClass["F1"]))
cat(sprintf("  AUC-ROC               : %.4f\n", auc_val))

# ============================================================
# 17. LOAD LIBRARY TAMBAHAN UNTUK SVM
# ============================================================
# install.packages("kernlab") # Jalankan jika belum punya
library(kernlab)

cat("\n============================================================\n")
cat("  MEMULAI TRAINING SUPPORT VECTOR MACHINE (SVM)\n")
cat("============================================================\n")

# ============================================================
# 18. TUNING PARAMETER & CROSS-VALIDATION (STABIL & SEQUENTIAL)
# ============================================================

# 1. Pastikan tidak ada cluster paralel yang menyangkut
unregister_dopar <- function() {
  env <- foreach:::.foreachGlobals
  rm(list=ls(name=env), pos=env)
}
tryCatch(unregister_dopar(), error = function(e) {})

# 2. Reset Graphics Device RStudio (Solusi untuk Graphics Error)
while (!is.null(dev.list()))  dev.off()

# 3. Handling Near-Zero Variance (Solusi untuk kernlab line search fail)
nzv_cols <- nearZeroVar(X_train)
if (length(nzv_cols) > 0) {
  cat("\n>>> Menemukan", length(nzv_cols), "fitur Near-Zero Variance. Menghapus fitur tersebut agar SVM stabil...\n")
  X_train <- X_train[, -nzv_cols]
  X_test  <- X_test[, -nzv_cols]
}

ctrl_svm <- trainControl(
  method          = "cv",
  number          = 5,             
  classProbs      = TRUE,
  summaryFunction = twoClassSummary,
  savePredictions = "final",
  allowParallel   = FALSE          
)

svm_grid <- expand.grid(
  sigma = c(0.01, 0.05),
  C     = c(1, 5)
)
set.seed(123)
svm_model <- train(
  x         = X_train,
  y         = y_train,
  method    = "svmRadial",
  trControl = ctrl_svm,
  tuneGrid  = svm_grid,
  metric    = "ROC"
)

print(svm_model)

# ============================================================
# 19. PREDIKSI & EVALUASI SVM PADA TEST SET
# ============================================================
pred_svm <- predict(svm_model, newdata = X_test)

# Confusion Matrix (Koreksi nama positive class ke "Yes")
cm_svm <- confusionMatrix(
  data      = pred_svm,
  reference = y_test,
  positive  = "Yes" 
)

print(cm_svm)

# Kurva ROC SVM
prob_svm     <- predict(svm_model, newdata = X_test, type = "prob")
# Pastikan mengakses probabilitas kelas "Yes"
roc_obj_svm  <- roc(response = y_test, predictor = prob_svm$Yes, levels = c("No", "Yes"), direction = "<")
auc_svm      <- auc(roc_obj_svm)

plot(roc_obj_svm, col = "darkred", lwd = 2, 
     main = paste0("Kurva ROC — SVM (AUC = ", round(auc_svm, 4), ")"), 
     print.auc = TRUE)
abline(a = 0, b = 1, lty = 2, col = "gray60")

# ============================================================
# 20. INTERPRETASI FITUR (VARIABLE IMPORTANCE)
# ============================================================
# Menghitung probabilitas prediktif setiap variabel secara independen
svm_imp <- varImp(svm_model, scale = TRUE)

plot(svm_imp, top = 10, main = "Top 10 Variabel Paling Berpengaruh (SVM)")
 