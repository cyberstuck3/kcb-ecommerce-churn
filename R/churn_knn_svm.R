# ============================================================
# 1. LOAD LIBRARIES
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
# 3. INITIAL EXPLORATION
# ============================================================
cat("=== DATA STRUCTURE ===\n")
str(data)

cat("\n=== SUMMARY ===\n")
summary(data)

cat("\n=== MISSING VALUES PER COLUMN ===\n")
print(colSums(is.na(data)))

cat("\n=== MISSING PROPORTION (%) ===\n")
print(round(colSums(is.na(data)) / nrow(data) * 100, 2))


# ============================================================
# 4. DATA TYPE CONVERSION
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

# 5.1 Target distribution: check class imbalance early
cat("\n=== CHURN DISTRIBUTION (BEFORE SMOTE) ===\n")
print(data %>% count(Churned) %>% mutate(pct = round(n / sum(n) * 100, 2)))

ggplot(data, aes(x = Churned, fill = Churned)) +
  geom_bar(color = "black") +
  geom_text(stat = "count", aes(label = after_stat(count)), vjust = -0.5) +
  scale_fill_manual(values = c("steelblue", "tomato")) +
  theme_minimal(base_size = 13) +
  labs(title = "Target Class Distribution (Churned)",
       subtitle = "Before SMOTE",
       x = "Churn Status", y = "Count")

# 5.2 Histograms of numeric variables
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
  labs(title = "Distribution of Numeric Variables")

# 5.3 Boxplots: check for outliers
ggplot(data_long, aes(x = name, y = value)) +
  geom_boxplot(fill = "orange", outlier.alpha = 0.3) +
  theme_minimal(base_size = 9) +
  theme(axis.text.x = element_text(angle = 45, hjust = 1)) +
  labs(title = "Boxplots of Numeric Variables", x = NULL, y = NULL)

# 5.4 Correlation between numeric variables
cor_matrix <- cor(data[, num_cols], use = "pairwise.complete.obs")

corrplot(
  cor_matrix,
  method  = "circle",
  type    = "upper",
  order   = "hclust",
  tl.cex  = 0.75,
  cl.cex  = 0.9,
  title   = "Correlation of Numeric Variables",
  mar     = c(0, 0, 1, 0)
)

# 6. DATA CLEANING
data_clean <- data %>%
  dplyr::select(-City) %>%
  na.omit()

cat("\n=== DATASET SIZE AFTER na.omit() ===\n")
cat("Rows    :", nrow(data_clean), "\n")
cat("Columns :", ncol(data_clean), "\n")

# 7. FEATURE ENGINEERING
data_clean <- data_clean %>%
  mutate(
    Avg_Annual_Transactions = ifelse(
      Membership_Years == 0, 0,
      Total_Purchases / Membership_Years
    )
  )

# 8. OUTLIER HANDLING (Winsorizing at 5%-95%)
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
# Before vs after winsorizing
# ============================================================

# 1. Main numeric variables to plot
vars_to_plot <- c("Total_Purchases", "Membership_Years", "Avg_Annual_Transactions")

# 2. Data before winsorizing (from data_clean)
df_before <- data_clean %>%
  dplyr::select(all_of(vars_to_plot)) %>%
  mutate(Stage = "Before Winsorizing")

# 3. Data after winsorizing (from data_ml)
df_after <- data_ml %>%
  dplyr::select(all_of(vars_to_plot)) %>%
  mutate(Stage = "After Winsorizing")

# 4. Combine both
df_outlier_plot <- rbind(df_before, df_after)

# 5. Fix factor order so "Before" is always on the left
df_outlier_plot$Stage <- factor(df_outlier_plot$Stage,
                                levels = c("Before Winsorizing", "After Winsorizing"))

# 6. Reshape to long format so ggplot can facet by variable
df_long <- df_outlier_plot %>%
  pivot_longer(cols = all_of(vars_to_plot), names_to = "Variable", values_to = "Value")

# 7. Side-by-side boxplots
ggplot(df_long, aes(x = Stage, y = Value, fill = Stage)) +
  geom_boxplot(outlier.color = "red", outlier.alpha = 0.6) +
  facet_wrap(~ Variable, scales = "free_y") +
  scale_fill_manual(values = c("Before Winsorizing" = "#FAD7A1",
                               "After Winsorizing"  = "#AED6F1")) +
  theme_minimal(base_size = 13) +
  labs(
    title = "Effect of Winsorizing (5% - 95%) on Numeric Variables",
    subtitle = "Outlier distribution before and after treatment",
    x = NULL,
    y = "Value",
    fill = "Data Stage"
  ) +
  theme(
    axis.text.x = element_blank(), # the legend already identifies each box
    legend.position = "bottom",
    strip.text = element_text(face = "bold", size = 12)
  )

# 9. ONE-HOT ENCODING of categorical variables
features <- data_ml %>% dplyr::select(-Churned)

dummy_model  <- dummyVars(" ~ .", data = features, fullRank = TRUE)
data_encoded <- data.frame(predict(dummy_model, newdata = features))

# 10. MIN-MAX SCALING (required for distance-based KNN)
preproc     <- preProcess(data_encoded, method = "range")
data_scaled <- predict(preproc, data_encoded)

# 11. TRAIN/TEST SPLIT: 70% TRAIN, 30% TEST
data_final <- cbind(data_scaled, Churned = data_ml$Churned)
set.seed(123)

train_index <- createDataPartition(
  data_final$Churned,
  p    = 0.70,   # 70% training
  list = FALSE
)

train_data <- data_final[ train_index, ]
test_data  <- data_final[-train_index, ]
print(table(train_data$Churned))
print(table(test_data$Churned))

# ============================================================
# 12. HANDLE CLASS IMBALANCE (SMOTE), TRAINING SET ONLY
# ============================================================

smote_result <- SMOTE(
  X      = train_data %>% dplyr::select(-Churned),
  target = train_data$Churned,
  K      = 5
)

train_ready <- smote_result$data %>%
  rename(Churned = class) %>%
  mutate(Churned = factor(Churned, levels = c("No", "Yes")))

cat("\n=== TRAINING CLASS DISTRIBUTION AFTER SMOTE ===\n")
print(table(train_ready$Churned))

# Separate features and labels
X_train <- train_ready %>% dplyr::select(-Churned)
y_train <- train_ready$Churned

X_test  <- test_data %>% dplyr::select(-Churned)
y_test  <- test_data$Churned
# ============================================================
# Before vs after SMOTE
# ============================================================

# 1. Class counts before SMOTE
dist_before <- as.data.frame(table(train_data$Churned))
dist_before$Stage <- "Before SMOTE"

# 2. Class counts after SMOTE
dist_after <- as.data.frame(table(train_ready$Churned))
dist_after$Stage <- "After SMOTE"

# 3. Combine both
df_smote_plot <- rbind(dist_before, dist_after)
colnames(df_smote_plot)[1] <- "Churned"

# 4. Fix factor order so "Before SMOTE" is always on the left
df_smote_plot$Stage <- factor(df_smote_plot$Stage,
                              levels = c("Before SMOTE", "After SMOTE"))

# 5. Side-by-side bar chart
ggplot(df_smote_plot, aes(x = Stage, y = Freq, fill = Churned)) +
  geom_bar(stat = "identity", position = "dodge", color = "black", alpha = 0.8) +
  geom_text(aes(label = Freq), position = position_dodge(width = 0.9),
            vjust = -0.5, size = 5, fontface = "bold") +
  scale_fill_manual(values = c("No" = "steelblue", "Yes" = "tomato")) +
  theme_minimal(base_size = 14) +
  labs(
    title = "Class Distribution in the Training Set",
    subtitle = "Effect of balancing with SMOTE",
    x = "Data Stage",
    y = "Number of Observations",
    fill = "Churn Status"
  ) +
  theme(legend.position = "top")

# ============================================================
# 13. CHOOSING THE OPTIMAL K
# ============================================================

# (a) Heuristic
k_initial <- round(sqrt(nrow(X_train)))
if (k_initial %% 2 == 0) k_initial <- k_initial + 1
cat(sprintf("\n>>> Heuristic K (sqrt, made odd) = %d <<<\n", k_initial))

# (b) Error rate plot
# Uses the FULL X_train (more reliable than a random subset)
k_range    <- seq(1, 21, by = 2)
error_rate <- numeric(length(k_range))

cat("\n--- Error rate plot (using the full X_train) ---\n")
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
cat(sprintf("\n>>> Best K from the error rate plot = %d <<<\n", k_best_err))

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
    title    = "Error Rate vs K (KNN)",
    subtitle = "Pick K at the elbow or at the minimum error",
    x        = "K",
    y        = "Error Rate (Test Set)"
  ) +
  theme_minimal(base_size = 13)

# (c) 10-fold cross-validation with caret
cat("\n--- 10-fold cross-validation (metric: ROC) ---\n")

# 1. Clear any leftover parallel backend in the R session
unregister_dopar <- function() {
  env <- foreach:::.foreachGlobals
  rm(list=ls(name=env), pos=env)
}
tryCatch(unregister_dopar(), error = function(e) {})

# 2. allowParallel = FALSE keeps training sequential and stable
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
     xlab = "K", ylab = "AUC-ROC (CV)")

k_optimal <- knn_cv$bestTune$k
cat(sprintf("\n>>> OPTIMAL K (10-fold CV, ROC) = %d <<<\n", k_optimal))

# ============================================================
# 14. FINAL KNN MODEL
# ============================================================
set.seed(123)
pred_knn <- knn(
  train = X_train,
  test  = X_test,
  cl    = y_train,
  k     = k_optimal,
  prob  = TRUE
)

cat(sprintf("\n=== FINAL KNN MODEL (K = %d): PREDICTION DONE ===\n",
            k_optimal))
cat("Prediction distribution:\n")
print(table(pred_knn))


# ============================================================
# 15. MODEL EVALUATION
# ============================================================

# 15.1 Confusion matrix
cm <- confusionMatrix(
  data      = pred_knn,
  reference = y_test
)
print(cm)

# Metric summary
cat("\n========== KNN EVALUATION METRICS ==========\n")
cat(sprintf("Accuracy    : %.4f  (%.2f%%)\n",
            cm$overall["Accuracy"],
            cm$overall["Accuracy"] * 100))
cat(sprintf("Sensitivity : %.4f  (recall: share of churners detected)\n",
            cm$byClass["Sensitivity"]))
cat(sprintf("Specificity : %.4f  (share of non-churners identified)\n",
            cm$byClass["Specificity"]))
cat(sprintf("Precision   : %.4f  (pos pred value: accuracy of 'churn' predictions)\n",
            cm$byClass["Pos Pred Value"]))
cat(sprintf("F1-Score    : %.4f  (harmonic mean of precision and recall)\n",
            cm$byClass["F1"]))
cat(sprintf("Kappa       : %.4f  (chance-corrected accuracy; >0.6 = good)\n",
            cm$overall["Kappa"]))
cat("============================================\n")

# 15.2 Confusion matrix plot
cm_df <- as.data.frame(cm$table)

ggplot(cm_df, aes(x = Reference, y = Prediction, fill = Freq)) +
  geom_tile(color = "white", linewidth = 0.8) +
  geom_text(aes(label = Freq), size = 8, fontface = "bold", color = "white") +
  scale_fill_gradient(low = "#AED6F1", high = "#1A5276") +
  labs(
    title    = paste0("Confusion Matrix: KNN (K = ", k_optimal, ")"),
    subtitle = "E-commerce Customer Churn Prediction",
    x        = "Actual Class",
    y        = "Predicted Class",
    fill     = "Frequency"
  ) +
  theme_minimal(base_size = 14)

# 15.3 ROC curve with pROC (more accurate than twoClassSummary)
prob_raw    <- attr(pred_knn, "prob")

# knn() returns the probability of the WINNING class; convert it to the churn probability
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
  main      = paste0("ROC Curve: KNN (K = ", k_optimal,
                     ", AUC = ", round(auc_val, 4), ")"),
  print.auc = TRUE
)
abline(a = 0, b = 1, lty = 2, col = "gray60")   # random classifier line


# ============================================================
# 16. FINAL SUMMARY
# ============================================================
cat("\n")
cat("============================================================\n")
cat("  RESULTS SUMMARY: KNN E-COMMERCE CHURN PREDICTION\n")
cat("============================================================\n")
cat(sprintf("  Original dataset      : ~50,000 rows\n"))
cat(sprintf("  After na.omit()       : %d rows\n", nrow(data_clean)))
cat(sprintf("  Split                 : 70%% train / 30%% test\n"))
cat(sprintf("  SMOTE                 : training set only\n"))
cat(sprintf("  Train (after SMOTE)   : %d rows\n", nrow(train_ready)))
cat(sprintf("  Test (original)       : %d rows\n", nrow(test_data)))
cat(sprintf("  Number of features    : %d\n", ncol(X_train)))
cat(sprintf("  Optimal K (10-fold CV): %d\n", k_optimal))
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
# 17. EXTRA LIBRARY FOR SVM
# ============================================================
# install.packages("kernlab") # run once if not installed
library(kernlab)

cat("\n============================================================\n")
cat("  TRAINING SUPPORT VECTOR MACHINE (SVM)\n")
cat("============================================================\n")

# ============================================================
# 18. HYPERPARAMETER TUNING & CROSS-VALIDATION (SEQUENTIAL)
# ============================================================

# 1. Make sure no parallel cluster is left over
unregister_dopar <- function() {
  env <- foreach:::.foreachGlobals
  rm(list=ls(name=env), pos=env)
}
tryCatch(unregister_dopar(), error = function(e) {})

# 2. Reset graphics devices (avoids RStudio graphics errors)
while (!is.null(dev.list()))  dev.off()

# 3. Drop near-zero-variance features (avoids kernlab line search failures)
nzv_cols <- nearZeroVar(X_train)
if (length(nzv_cols) > 0) {
  cat("\n>>> Found", length(nzv_cols), "near-zero-variance features. Removing them to keep SVM stable...\n")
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
# 19. SVM PREDICTION & EVALUATION ON THE TEST SET
# ============================================================
pred_svm <- predict(svm_model, newdata = X_test)

# Confusion matrix with "Yes" (churn) as the positive class
cm_svm <- confusionMatrix(
  data      = pred_svm,
  reference = y_test,
  positive  = "Yes"
)

print(cm_svm)

# SVM ROC curve
prob_svm     <- predict(svm_model, newdata = X_test, type = "prob")
# Use the probability of the "Yes" class
roc_obj_svm  <- roc(response = y_test, predictor = prob_svm$Yes, levels = c("No", "Yes"), direction = "<")
auc_svm      <- auc(roc_obj_svm)

plot(roc_obj_svm, col = "darkred", lwd = 2,
     main = paste0("ROC Curve: SVM (AUC = ", round(auc_svm, 4), ")"),
     print.auc = TRUE)
abline(a = 0, b = 1, lty = 2, col = "gray60")

# ============================================================
# 20. FEATURE INTERPRETATION (VARIABLE IMPORTANCE)
# ============================================================
# Model-free importance: each variable's predictive power evaluated independently
svm_imp <- varImp(svm_model, scale = TRUE)

plot(svm_imp, top = 10, main = "Top 10 Most Influential Variables (SVM)")
