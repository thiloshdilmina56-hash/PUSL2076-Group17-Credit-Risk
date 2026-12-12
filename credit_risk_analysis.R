library(tidyverse)
library(janitor)
library(caret)
library(rpart)
library(rpart.plot)
library(pROC)
library(scales)

set.seed(42)

raw_data <- read.csv("credit_risk_dataset.csv", stringsAsFactors = FALSE) %>%
  clean_names() %>%
  distinct()

clean_data <- raw_data %>%
  filter(person_age <= 100, is.na(person_emp_length) | person_emp_length <= 60) %>%
  mutate(
    person_emp_length = if_else(is.na(person_emp_length), median(person_emp_length, na.rm = TRUE), person_emp_length),
    loan_int_rate = if_else(is.na(loan_int_rate), median(loan_int_rate, na.rm = TRUE), loan_int_rate),
    person_home_ownership = as.factor(person_home_ownership),
    loan_intent = as.factor(loan_intent),
    loan_grade = as.factor(loan_grade),
    cb_person_default_on_file = as.factor(cb_person_default_on_file),
    default_status = factor(if_else(loan_status == 1, "Yes", "No"), levels = c("No", "Yes")),
    loan_to_income_ratio = loan_amnt / pmax(person_income, 1)
  )

p1 <- ggplot(clean_data, aes(x = default_status, fill = default_status)) +
  geom_bar(aes(y = after_stat(count) / sum(after_stat(count)))) +
  geom_text(
    aes(y = after_stat(count) / sum(after_stat(count)),
        label = percent(after_stat(count) / sum(after_stat(count)), accuracy = 0.1)),
    stat = "count", vjust = -0.4
  ) +
  scale_y_continuous(labels = percent_format()) +
  labs(title = "Loan Default Distribution", x = "Default Status", y = "Percentage") +
  theme_minimal() +
  theme(legend.position = "none")
ggsave("eda_1_default_dist.png", p1, width = 6, height = 4)

p2 <- ggplot(clean_data, aes(x = loan_grade, fill = default_status)) +
  geom_bar(position = "fill") +
  scale_y_continuous(labels = percent_format()) +
  labs(title = "Default Proportion by Loan Grade", x = "Loan Grade", y = "Proportion", fill = "Default") +
  theme_minimal()
ggsave("eda_2_loan_grade.png", p2, width = 6, height = 4)

p3 <- ggplot(clean_data, aes(x = person_home_ownership, fill = default_status)) +
  geom_bar(position = "fill") +
  scale_y_continuous(labels = percent_format()) +
  labs(title = "Default Proportion by Home Ownership", x = "Home Ownership", y = "Proportion", fill = "Default") +
  theme_minimal()
ggsave("eda_3_home_ownership.png", p3, width = 6, height = 4)

p4 <- ggplot(clean_data, aes(x = loan_intent, fill = default_status)) +
  geom_bar(position = "fill") +
  scale_y_continuous(labels = percent_format()) +
  labs(title = "Default Proportion by Loan Intent", x = "Loan Intent", y = "Proportion", fill = "Default") +
  theme_minimal() +
  theme(axis.text.x = element_text(angle = 25, hjust = 1))
ggsave("eda_4_loan_intent.png", p4, width = 7, height = 4)

p5 <- ggplot(clean_data, aes(x = default_status, y = loan_int_rate, fill = default_status)) +
  geom_boxplot(outlier.alpha = 0.2) +
  labs(title = "Interest Rate by Default Status", x = "Default Status", y = "Interest Rate (%)") +
  theme_minimal() +
  theme(legend.position = "none")
ggsave("eda_5_int_rate.png", p5, width = 6, height = 4)

p6 <- ggplot(clean_data, aes(x = default_status, y = loan_percent_income, fill = default_status)) +
  geom_boxplot(outlier.alpha = 0.2) +
  labs(title = "Loan Percent of Income by Default Status", x = "Default Status", y = "Loan % of Income") +
  theme_minimal() +
  theme(legend.position = "none")
ggsave("eda_6_loan_pct_income.png", p6, width = 6, height = 4)

model_df <- clean_data %>%
  select(
    default_status, person_age, person_income, person_home_ownership,
    person_emp_length, loan_intent, loan_grade, loan_amnt, loan_int_rate,
    loan_percent_income, cb_person_default_on_file, cb_person_cred_hist_length,
    loan_to_income_ratio
  )

train_idx <- createDataPartition(model_df$default_status, p = 0.8, list = FALSE)
train_set <- model_df[train_idx, ]
test_set  <- model_df[-train_idx, ]

log_fit <- glm(default_status ~ ., data = train_set, family = binomial())
log_probs <- predict(log_fit, newdata = test_set, type = "response")
log_pred <- factor(if_else(log_probs >= 0.5, "Yes", "No"), levels = c("No", "Yes"))
log_cm <- confusionMatrix(log_pred, test_set$default_status, positive = "Yes")
log_roc <- roc(response = test_set$default_status, predictor = log_probs, levels = c("No", "Yes"), quiet = TRUE)

png("roc_logistic_regression.png", width = 600, height = 450)
plot(log_roc, main = paste0("ROC Curve - Logistic Regression (AUC = ", round(auc(log_roc), 4), ")"))
dev.off()

tree_fit <- rpart(default_status ~ ., data = train_set, method = "class")
tree_probs <- predict(tree_fit, newdata = test_set, type = "prob")[, "Yes"]
tree_pred <- factor(if_else(tree_probs >= 0.5, "Yes", "No"), levels = c("No", "Yes"))
tree_cm <- confusionMatrix(tree_pred, test_set$default_status, positive = "Yes")
tree_roc <- roc(response = test_set$default_status, predictor = tree_probs, levels = c("No", "Yes"), quiet = TRUE)

png("decision_tree_plot.png", width = 800, height = 500)
rpart.plot(tree_fit, main = "Decision Tree - Credit Risk Classification")
dev.off()

png("roc_decision_tree.png", width = 600, height = 450)
plot(tree_roc, main = paste0("ROC Curve - Decision Tree (AUC = ", round(auc(tree_roc), 4), ")"))
dev.off()

sink("model_outputs.txt")
cat("=== LOGISTIC REGRESSION ===\n")
print(summary(log_fit))
print(log_cm)
cat("Logistic AUC:", round(as.numeric(auc(log_roc)), 4), "\n\n")

cat("=== DECISION TREE ===\n")
print(tree_fit)
print(tree_cm)
cat("Decision Tree AUC:", round(as.numeric(auc(tree_roc)), 4), "\n")
sink()