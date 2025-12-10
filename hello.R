############################################################
## TIỀN XỬ LÝ
############################################################

# 1. Cài đặt và nạp thư viện ----
library(tidyverse)
library(naniar)
library(caret)
library(randomForest)
library(glmnet)
library(pROC)
library(ggplot2)

# 2. Đọc dữ liệu gốc ----
file_path <- "C:/Users/Zephyrus GA402/OneDrive/Tài liệu/Advertisement/R/add.csv"

ad_raw <- read.csv(file_path,
                   header = FALSE,
                   stringsAsFactors = FALSE)

# Đổi tên 3 thuộc tính liên tục và nhãn
colnames(ad_raw)[1:3] <- c("height", "width", "aspect_ratio")
colnames(ad_raw)[ncol(ad_raw)] <- "label"

# Label: nonad. / ad.
ad_raw$label <- factor(ad_raw$label, levels = c("nonad.", "ad."))

# 3. Chuyển 3 biến liên tục sang numeric ----
suppressWarnings({
  ad_raw$height       <- as.numeric(ad_raw$height)
  ad_raw$width        <- as.numeric(ad_raw$width)
  ad_raw$aspect_ratio <- as.numeric(ad_raw$aspect_ratio)
})

# 4. Làm sạch và chuyển các biến nhị phân sang numeric ----
binary_cols <- setdiff(colnames(ad_raw),
                       c("height","width","aspect_ratio","label"))

suppressWarnings({
  ad_raw[binary_cols] <- lapply(ad_raw[binary_cols], function(x) {
    # Thay các giá trị “kì lạ” thành NA
    x[x %in% c("", " ", "?", "na", "NA", "NaN")] <- NA
    as.numeric(x)
  })
})

# 5. Thống kê missing ban đầu ----
missing_before <- miss_var_summary(ad_raw)
print(missing_before)

# 6. Imputing dữ liệu khuyết ----
ad_clean <- ad_raw

## 6.1. Impute 3 biến liên tục bằng median
for (v in c("height","width","aspect_ratio")) {
  ad_clean[[v]][is.na(ad_clean[[v]])] <- median(ad_clean[[v]], na.rm = TRUE)
}

## 6.2. Hàm tính mode cho biến nhị phân
mode_value <- function(x) {
  ux <- unique(na.omit(x))
  ux[which.max(tabulate(match(x, ux)))]
}

## 6.3. Impute các biến nhị phân bằng mode
for (v in binary_cols) {
  ad_clean[[v]][is.na(ad_clean[[v]])] <- mode_value(ad_clean[[v]])
}

## 6.4. Xóa mọi dòng còn NA (nếu còn, thường là ở label)
ad_clean <- na.omit(ad_clean)

# 7. Kiểm tra lại missing sau khi xử lý ----
cat("Tổng số NA sau khi tiền xử lý:", sum(is.na(ad_clean)), "\n")

############################################################
## THỐNG KÊ MÔ TẢ
############################################################

# 1. Thống kê tóm tắt cho 3 biến liên tục ----
summary(ad_clean[, c("height","width","aspect_ratio")])

# 2. Phân phối nhãn (ad / nonad) ----
table(ad_clean$label)

ggplot(ad_clean, aes(x = label, fill = label)) +
  geom_bar() +
  geom_text(stat = "count", aes(label = ..count..), vjust = -0.5) +
  labs(title = "Tần suất nhãn quảng cáo",
       x = "Nhãn",
       y = "Số lượng quan sát") +
  scale_fill_manual(values = c("nonad." = "#F8766D", "ad." = "#00BFC4")) +
  theme_minimal()

# 3. Histogram cho các biến liên tục ----
ad_clean %>%
  pivot_longer(cols = c(height,width,aspect_ratio),
               names_to = "feature",
               values_to = "value") %>%
  ggplot(aes(x = value)) +
  geom_histogram(bins = 30, fill = "steelblue", color = "black") +
  facet_wrap(~ feature, scales = "free") +
  labs(title = "Histogram các thuộc tính liên tục",
       x = "Giá trị",
       y = "Tần suất") +
  theme_minimal()

# Lấy fitted probabilities từ train_data
logit_fitted <- predict(logit_model,
                        newdata = train_data,
                        type = "prob")[, "ad."]

# Residuals (Pearson residuals)
logit_residuals <- (as.numeric(train_data$label == "ad.") - logit_fitted) /
  sqrt(logit_fitted * (1 - logit_fitted))
# Residuals (Pearson residuals)
logit_residuals <- (as.numeric(train_data$label == "ad.") - logit_fitted) /
  sqrt(logit_fitted * (1 - logit_fitted))
par(mfrow = c(2, 2))   # chia layout 2x2

# 1. Residual vs Fitted
plot(logit_fitted, logit_residuals,
     xlab = "Fitted Values",
     ylab = "Pearson Residuals",
     main = "Residuals vs Fitted")
abline(h = 0, col = "red")

# 2. Histogram of Residuals
hist(logit_residuals,
     breaks = 30,
     main = "Histogram of Residuals",
     xlab = "Residuals",
     col = "steelblue",
     border = "black")

# 3. Q-Q Plot
qqnorm(logit_residuals,
       main = "Q-Q Plot of Residuals")
qqline(logit_residuals, col = "red")

# 4. Scale–Location Plot
plot(logit_fitted, sqrt(abs(logit_residuals)),
     xlab = "Fitted Values",
     ylab = "√|Residuals|",
     main = "Scale-Location Plot")
abline(h = 0, col = "red")

par(mfrow = c(1, 1))  # reset layout


############################################################
## THỐNG KÊ SUY DIỄN (MÔ HÌNH LOGISTIC)
############################################################

# 1. Chia train–test (80/20) ----
set.seed(123)
train_index <- createDataPartition(ad_clean$label, p = 0.8, list = FALSE)
train_data  <- ad_clean[train_index, ]
test_data   <- ad_clean[-train_index, ]

cat("Kích thước tập train:", nrow(train_data),
    "| test:", nrow(test_data), "\n")

# 2. Huấn luyện mô hình Logistic Regression (glmnet) ----
ctrl <- trainControl(method = "cv",
                     number = 5,
                     classProbs = TRUE)

logit_model <- train(
  label ~ .,
  data    = train_data,
  method  = "glmnet",
  family  = "binomial",
  trControl = ctrl
)

print(logit_model)

# 3. Dự đoán & đánh giá mô hình Logistic ----

## 3.1. Dự đoán xác suất lớp "ad."
logit_probs <- predict(logit_model, newdata = test_data, type = "prob")[, "ad."]

## 3.2. ROC & AUC
roc_logit <- roc(response = test_data$label,
                 predictor = logit_probs,
                 levels = c("nonad.","ad."))

plot(roc_logit, col = "blue", main = "ROC – Logistic Regression")
abline(a = 0, b = 1, lty = 2, col = "gray")
cat("AUC (Logistic):", auc(roc_logit), "\n")

## 3.3. Chọn ngưỡng tối ưu theo Youden
best_thresh <- coords(roc_logit, "best", ret = "threshold")[[1]]
cat("Ngưỡng tối ưu (Logistic):", best_thresh, "\n")

## 3.4. Chuyển sang nhãn dự đoán
logit_pred_class <- ifelse(logit_probs > best_thresh, "ad.", "nonad.")
logit_pred_class <- factor(logit_pred_class, levels = c("nonad.","ad."))

## 3.5. Ma trận nhầm lẫn
logit_cm <- confusionMatrix(logit_pred_class, test_data$label)
print(logit_cm)

############################################################
## MỞ RỘNG: RANDOM FOREST
############################################################

# 1. Huấn luyện mô hình Random Forest ----
set.seed(123)
rf_model <- randomForest(
  label ~ .,
  data = train_data,
  ntree = 300,
  mtry  = floor(sqrt(ncol(train_data) - 1))
)

print(rf_model)
varImpPlot(rf_model, main = "Độ quan trọng của biến – Random Forest")

# 2. Dự đoán & đánh giá Random Forest ----
rf_probs <- predict(rf_model, newdata = test_data, type = "prob")[, "ad."]

# Dùng cùng ngưỡng best_thresh (có thể tách riêng nếu muốn tối ưu riêng)
rf_pred_class <- ifelse(rf_probs > best_thresh, "ad.", "nonad.")
rf_pred_class <- factor(rf_pred_class, levels = c("nonad.","ad."))

rf_cm <- confusionMatrix(rf_pred_class, test_data$label)
print(rf_cm)

# AUC cho Random Forest
roc_rf <- roc(response = test_data$label,
              predictor = rf_probs,
              levels = c("nonad.","ad."))
cat("AUC (Random Forest):", auc(roc_rf), "\n")

############################################################
## LƯU KẾT QUẢ (NẾU CẦN)
############################################################

write.csv(logit_cm$table, "logistic_confusion_add.csv", row.names = FALSE)
write.csv(rf_cm$table,    "rf_confusion_add.csv",      row.names = FALSE)

