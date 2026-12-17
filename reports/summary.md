# Results summary

Scores are on the test set unless stated otherwise. Thresholds are chosen on validation (best F1). PR-AUC of a random model equals the laundering rate (~0.001).

## 1. Feature sets (PR-AUC)

| model | transaction | transaction+time | transaction+time+graph |
|---|---|---|---|
| catboost | 0.069 | 0.337 | 0.376 |
| decision_tree | 0.042 | 0.235 | 0.215 |
| lightgbm | 0.075 | 0.381 | 0.342 |
| logistic_regression | 0.013 | 0.019 | 0.051 |
| xgboost | 0.073 | 0.371 | 0.395 |

Best: **xgboost** on **transaction+time+graph**, PR-AUC 0.395, precision 0.597, recall 0.334.

Full table:

| model | features | pr_auc | roc_auc | precision | recall | f1 | alerts |
|---|---|---|---|---|---|---|---|
| catboost | transaction | 0.069 | 0.914 | 0.144 | 0.162 | 0.153 | 1281 |
| catboost | transaction+time | 0.337 | 0.974 | 0.519 | 0.293 | 0.375 | 646 |
| catboost | transaction+time+graph | 0.376 | 0.975 | 0.691 | 0.293 | 0.412 | 485 |
| decision_tree | transaction | 0.042 | 0.914 | 0.064 | 0.207 | 0.098 | 3716 |
| decision_tree | transaction+time | 0.235 | 0.917 | 0.442 | 0.314 | 0.367 | 812 |
| decision_tree | transaction+time+graph | 0.215 | 0.934 | 0.387 | 0.335 | 0.359 | 990 |
| lightgbm | transaction | 0.075 | 0.923 | 0.164 | 0.137 | 0.150 | 955 |
| lightgbm | transaction+time | 0.381 | 0.974 | 0.595 | 0.323 | 0.419 | 620 |
| lightgbm | transaction+time+graph | 0.342 | 0.978 | 0.508 | 0.295 | 0.373 | 663 |
| logistic_regression | transaction | 0.013 | 0.892 | 0.052 | 0.039 | 0.045 | 868 |
| logistic_regression | transaction+time | 0.019 | 0.936 | 0.031 | 0.108 | 0.048 | 4041 |
| logistic_regression | transaction+time+graph | 0.051 | 0.942 | 0.098 | 0.137 | 0.115 | 1596 |
| xgboost | transaction | 0.073 | 0.923 | 0.144 | 0.148 | 0.146 | 1174 |
| xgboost | transaction+time | 0.371 | 0.978 | 0.604 | 0.302 | 0.403 | 571 |
| xgboost | transaction+time+graph | 0.395 | 0.980 | 0.597 | 0.334 | 0.428 | 640 |

## 2. Class imbalance (LightGBM, all features)

| strategy | train_rows | pr_auc | precision | recall | f1 | alerts |
|---|---|---|---|---|---|---|
| borderline_smote | 3348449 | 0.399 | 0.909 | 0.209 | 0.340 | 263 |
| adasyn | 3348916 | 0.393 | 0.947 | 0.173 | 0.293 | 209 |
| smote | 3348449 | 0.391 | 0.957 | 0.173 | 0.293 | 207 |
| none | 3046342 | 0.311 | 0.810 | 0.191 | 0.309 | 269 |
| random_undersample | 25267 | 0.238 | 0.451 | 0.291 | 0.354 | 738 |
| undersample+smote | 55128 | 0.229 | 0.423 | 0.152 | 0.224 | 411 |
| class_weight_sqrt | 3046342 | 0.103 | 0.283 | 0.174 | 0.215 | 704 |
| class_weight | 3046342 | 0.016 | 0.025 | 0.436 | 0.048 | 19768 |

## 3. Hyperparameter tuning (validation PR-AUC)

| model | method | trials | best_val_pr_auc | mean_seconds |
|---|---|---|---|---|
| lightgbm | grid | 12 | 0.482 | 63.026 |
| lightgbm | optuna | 30 | 0.499 | 133.728 |
| xgboost | optuna | 15 | 0.488 | 19.648 |

Best parameters:

```json
{
  "lightgbm_grid": {
    "val_pr_auc": 0.48239340485030807,
    "min_child_weight": 1,
    "reg_lambda": 1.0,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "num_leaves": 31,
    "learning_rate": 0.03,
    "min_child_samples": 20
  },
  "lightgbm_optuna": {
    "val_pr_auc": 0.4988134833464942,
    "learning_rate": 0.024723495748290508,
    "num_leaves": 188,
    "min_child_samples": 229,
    "min_child_weight": 9.567814720786409,
    "reg_lambda": 3.0050655195832245,
    "subsample": 0.7921879081647089,
    "colsample_bytree": 0.7986575094206371
  },
  "xgboost_optuna": {
    "val_pr_auc": 0.48840305772897247,
    "learning_rate": 0.014679804832424297,
    "max_depth": 9,
    "min_child_weight": 5.152726570552569,
    "reg_lambda": 2.2595979763235645,
    "subsample": 0.5024091131354919,
    "colsample_bytree": 0.7992110844667376
  }
}
```

## 4. Tuned models and ensembles

| model | pr_auc | roc_auc | precision | recall | f1 | alerts |
|---|---|---|---|---|---|---|
| stacking | 0.459 | 0.982 | 0.833 | 0.339 | 0.482 | 466 |
| soft_voting | 0.459 | 0.981 | 0.833 | 0.344 | 0.487 | 472 |
| lightgbm_tuned | 0.453 | 0.982 | 0.821 | 0.340 | 0.481 | 474 |
| xgboost_tuned | 0.437 | 0.982 | 0.750 | 0.339 | 0.467 | 517 |
| catboost | 0.376 | 0.975 | 0.691 | 0.293 | 0.412 | 485 |

## 5. Unsupervised anomaly detection

| model | fit_rows | pr_auc | roc_auc | precision | recall | f1 |
|---|---|---|---|---|---|---|
| isolation_forest | 3046342 | 0.002 | 0.693 | 0.002 | 0.656 | 0.004 |
| local_outlier_factor | 20000 | 0.006 | 0.810 | 0.007 | 0.405 | 0.015 |
| one_class_svm | 20000 | 0.003 | 0.725 | 0.005 | 0.172 | 0.010 |
| lightgbm | 3046342 | 0.311 | 0.977 | 0.810 | 0.191 | 0.309 |
| lightgbm+iforest_score | 3046342 | 0.317 | 0.977 | 0.579 | 0.242 | 0.342 |

## 6. Calibration (test)

| method | brier | log_loss | ece | mean_predicted | actual_rate |
|---|---|---|---|---|---|
| raw | 0.00082 | 0.00419 | 0.00016 | 0.00101 | 0.00113 |
| platt | 0.00080 | 0.00415 | 0.00017 | 0.00098 | 0.00113 |
| isotonic | 0.00076 | 0.00404 | 0.00011 | 0.00105 | 0.00113 |

## 7. Cost-based thresholds (cost of a false alert = 1)

| cost_ratio | rule | threshold | test_cost | missed | false_alerts | recall | precision |
|---|---|---|---|---|---|---|---|
| 10 | default_0.5 | 0.5000 | 9230 | 922 | 10 | 0.1934 | 0.9567 |
| 10 | best_f1_val | 0.1814 | 7625 | 754 | 85 | 0.3403 | 0.8207 |
| 10 | min_cost_val | 0.1051 | 7191 | 687 | 321 | 0.3990 | 0.5869 |
| 10 | bayes_raw | 0.0909 | 7054 | 661 | 444 | 0.4217 | 0.5205 |
| 10 | bayes_platt | 0.0909 | 7047 | 653 | 517 | 0.4287 | 0.4866 |
| 10 | bayes_isotonic | 0.0909 | 7192 | 687 | 322 | 0.3990 | 0.5861 |
| 100 | default_0.5 | 0.5000 | 92210 | 922 | 10 | 0.1934 | 0.9567 |
| 100 | best_f1_val | 0.1814 | 75485 | 754 | 85 | 0.3403 | 0.8207 |
| 100 | min_cost_val | 0.0156 | 43430 | 315 | 11930 | 0.7244 | 0.0649 |
| 100 | bayes_raw | 0.0099 | 43052 | 251 | 17952 | 0.7804 | 0.0473 |
| 100 | bayes_platt | 0.0099 | 42937 | 259 | 17037 | 0.7734 | 0.0493 |
| 100 | bayes_isotonic | 0.0099 | 43430 | 315 | 11930 | 0.7244 | 0.0649 |
| 1000 | default_0.5 | 0.5000 | 922010 | 922 | 10 | 0.1934 | 0.9567 |
| 1000 | best_f1_val | 0.1814 | 754085 | 754 | 85 | 0.3403 | 0.8207 |
| 1000 | min_cost_val | 0.0005 | 172773 | 14 | 158773 | 0.9878 | 0.0071 |
| 1000 | bayes_raw | 0.0010 | 172617 | 67 | 105617 | 0.9414 | 0.0101 |
| 1000 | bayes_platt | 0.0010 | 178393 | 92 | 86393 | 0.9195 | 0.0120 |
| 1000 | bayes_isotonic | 0.0010 | 172773 | 14 | 158773 | 0.9878 | 0.0071 |

## 8. SHAP: share of importance by feature group

| group | share | share_laundering |
|---|---|---|
| graph | 40.9% | 31.8% |
| time | 22.9% | 18.8% |
| transaction | 36.2% | 49.4% |

Top 10 features (mean |SHAP|, log-odds):

| feature | group | mean_abs_shap | mean_abs_shap_laundering |
|---|---|---|---|
| payment_format | transaction | 0.669 | 3.557 |
| src_hours_since_prev | time | 0.329 | 1.155 |
| src_out_tx_count | graph | 0.327 | 0.803 |
| amount_paid | transaction | 0.137 | 0.376 |
| self_transfer | transaction | 0.112 | 0.184 |
| src_out_degree | graph | 0.108 | 0.220 |
| src_sent_count_1D | time | 0.103 | 0.096 |
| dst_in_tx_count | graph | 0.102 | 0.423 |
| day_of_week | transaction | 0.100 | 0.228 |
| dst_in_degree | graph | 0.094 | 0.199 |

## 9. Performance over time (PR-AUC per test day)

| day | laundering | laundering_rate | static_pr_auc | expanding_pr_auc | sliding_pr_auc |
|---|---|---|---|---|---|
| 2022-09-04 | 407 | 0.0020 |  | 0.4668 | 0.4668 |
| 2022-09-05 | 471 | 0.0010 |  | 0.3504 | 0.3615 |
| 2022-09-06 | 531 | 0.0011 |  | 0.4072 | 0.4852 |
| 2022-09-07 | 497 | 0.0010 | 0.5057 | 0.5230 | 0.5212 |
| 2022-09-08 | 539 | 0.0011 | 0.3862 | 0.4367 | 0.5187 |
| 2022-09-09 | 514 | 0.0008 | 0.2658 | 0.3460 | 0.3304 |
| 2022-09-10 | 442 | 0.0021 | 0.5116 | 0.5210 | 0.5253 |

Largest feature drift after the training period (PSI; > 0.25 = large):

| feature | max_psi |
|---|---|
| dst_received_count_30D | 3.858 |
| dst_received_count_7D | 3.127 |
| src_sent_count_30D | 2.234 |
| src_sent_count_7D | 1.770 |
| payment_format | 1.195 |
| amount_vs_src_30d_mean | 0.380 |
| dst_received_sum_30D | 0.258 |
| src_sent_sum_30D | 0.240 |
| src_sent_sum_7D | 0.217 |
| src_sent_count_1D | 0.204 |

## 10. Shuffled vs time split, seed spread, feature-group ablation (tuned LightGBM)

| experiment | variant | runs | pr_auc | pr_auc_std | f1 |
|---|---|---|---|---|---|
| ablation | without graph | 1 | 0.414 |  | 0.444 |
| ablation | without time | 1 | 0.154 |  | 0.178 |
| ablation | without transaction | 1 | 0.207 |  | 0.277 |
| seeds | time | 5 | 0.434 | 0.005 | 0.460 |
| split | shuffled | 3 | 0.548 | 0.015 | 0.586 |
| split | time | 1 | 0.453 |  | 0.481 |

## 11. Effect of the days after 10 September (boosting, test PR-AUC)

| model | features | pr_auc_with_tail | pr_auc_without_tail |
|---|---|---|---|
| xgboost | transaction | 0.169 | 0.073 |
| lightgbm | transaction | 0.177 | 0.075 |
| catboost | transaction | 0.178 | 0.069 |
| xgboost | transaction+time | 0.551 | 0.371 |
| lightgbm | transaction+time | 0.544 | 0.381 |
| catboost | transaction+time | 0.513 | 0.337 |
| xgboost | transaction+time+graph | 0.505 | 0.395 |
| lightgbm | transaction+time+graph | 0.490 | 0.342 |
| catboost | transaction+time+graph | 0.516 | 0.376 |
