import os, csv, time, matplotlib, numpy as np
matplotlib.use("Agg")

from pathlib import Path

from pyspark import StorageLevel
from pyspark.sql import SparkSession, functions as F
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.regression import LinearRegression, DecisionTreeRegressor, RandomForestRegressor, GBTRegressor

from phase2_helpers import (
    add_fixed_features,
    assign_cv_folds,
    audit_duration_labels,
    binary_feat,
    cat_feat,
    check_regularized_fit,
    check_training_matrix,
    compare_slopes_with_ols,
    compute_regression_metrics,
    evaluate_tree_splits,
    infer_ols_coefficients,
    named_decision_tree_rules,
    perform_ols_ftest,
    plot_lasso_path,
    plot_regularization_cv,
    plot_training_duration_histogram,
    predict_duration,
    prepare_splits,
    save_final_density_plots,
    save_final_regression_plots,
    score_penalty_grid,
    score_tree_grid,
    temp_feat,
    weather_feat,
    write_regression_csv
)

#====================================================================
# SETUP AND PREPROCESSING
#====================================================================

spark = SparkSession.builder.appName("phase2").getOrCreate()
user = os.environ["USER"]

data_v4 = f"/scratch/{user}/cs5644_project/dataset/phase1_deduplicated/9107102/retained"

src_df = spark.read.parquet(data_v4)
cnt = src_df.count()
target = 7_584_511

if cnt != target:
    raise ValueError(f"Got {cnt} rows, expected {target}")

print("Phase II input dataset:", data_v4)
print("Retained rows for Phase II =", cnt)
src_df.printSchema()

processed = add_fixed_features(src_df).persist(StorageLevel.MEMORY_AND_DISK)
splits, model, audit = prepare_splits(processed)

trn = splits["train"]
val = splits["validation"]
tst = splits["test"]

#====================================================================
# MULTIPLE LINEAR REGRESSION: ORDINARY LEAST SQUARES
#====================================================================

#--------------------------------------------------------------------
# Target Validity & Training Distribution
#--------------------------------------------------------------------

root_path = "/scratch/" + os.environ["USER"] + "/cs5644_project"
job_id = os.environ.get("SLURM_JOB_ID")

out_dir = root_path + "/results/phase2_regression/" + job_id
os.makedirs(out_dir, exist_ok=True)

print("Regression Results Directory:", out_dir)

audit_data = audit_duration_labels(splits)

bad_labels = ["missing", "nonnumeric", "nan", "infinite", "negative"]
col_hdrs = ["rows", *bad_labels, "zero"]

audit_rows = [
    (split_name, *[counts[c] for c in col_hdrs])
    for split_name, counts in audit_data.items()
]

print("\nDURATION LABEL CHECKS BY SPLIT")
spark.createDataFrame(audit_rows, ["split", *col_hdrs]).show(truncate=False)

audit_path = out_dir + "/target_validiity.csv"
with open(audit_path, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["split", *col_hdrs])
    writer.writerows(audit_rows)

for split_name, counts in audit_data.items():
    for name in bad_labels:
        bad_label_count = counts[name]

        if bad_label_count > 0:
            raise ValueError(
                f"{split_name} has {bad_label_count:,} duration labels flagged as "
                f"{name}. Review {audit_path} before fitting."
            )

    if counts["zero"] > 0:
        print(f"{split_name}: Retained {counts['zero']:,} zero-minute durations for review.")

dur_train = trn.select("label").persist(StorageLevel.MEMORY_AND_DISK)

dur_stats = dur_train.agg(
    F.min("label").alias("min"),
    F.max("label").alias("max"),
    F.mean("label").alias("mean"),
    F.stddev_samp("label").alias("stddev")
).first().asDict()

quantiles = [0.0, 0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 1.0]
rel_err = 0.0001
quant_vals = dur_train.approxQuantile("label", quantiles, rel_err)

print("\nTRAINING DURATION STATISTICS")
for name, value in dur_stats.items():
    print(name + ": " + str(round(value, 4)))

print("\nTRAINING DURATION PERCENTILES")
for prob, value in zip(quantiles, quant_vals):
    pct = prob * 100
    print(str(round(pct, 2)) + "th percentile: " + str(round(value, 4)))

stats_path = out_dir + "/training_duration_summary.csv"
with open(stats_path, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["statistic", "minutes", "relative_rank_err"])

    for name, value in dur_stats.items():
        writer.writerow([name, value, ""])

    for prob, value in zip(quantiles, quant_vals):
        writer.writerow([str(100 * prob) + "%", value, rel_err])

plot_training_duration_histogram(dur_train, dur_stats["max"], out_dir)
dur_train.unpersist()

#--------------------------------------------------------------------
# Predictor Verification & Training Matrix Checks
#--------------------------------------------------------------------

feat_col = "Features"
categories = audit["categories"]

expected_cols = (
        [name + "_Imputed" for name in weather_feat]
        + binary_feat + temp_feat +
        [name + "_Encoded" for name in cat_feat if len(categories[name]["labels"]) > 1]
)

assembler = next(
    stage for stage in model.stages
    if isinstance(stage, VectorAssembler) and stage.getOutputCol() == feat_col
)

actual_cols = assembler.getInputCols()

if actual_cols != expected_cols:
    raise ValueError(
        "ValueError:\n"
        "• Unexpected assembler inputs for", feat_col, "\n"
        "• Expected order:", expected_cols, "\n"
        "• Actual order:",
        actual_cols
    )

print("\nVERIFIED ASSEMBLER INPUTS")
for name in actual_cols:
    print(name)

meta = trn.schema[feat_col].metadata["ml_attr"]
feat_attrs = sorted(
    [item for group in meta["attrs"].values() for item in group],
    key=lambda item: item["idx"]
)
feat_idxs = [item["idx"] for item in feat_attrs]
pred_cnt = meta["num_attrs"]

if feat_idxs != list(range(pred_cnt)):
    raise ValueError("Incomplete or duplicated vector positions are in", feat_col)

pred_names = [item["name"] for item in feat_attrs]

print("\nFEATURE VECTOR POSITIONS")
for pos, name in enumerate(pred_names):
    print(pos + 1, name)

print("\nREFERENCE CATEGORIES")
for name in cat_feat:
    print(name, "=", categories[name]["reference"])

mat_check = check_training_matrix(trn, feat_col, pred_names)

print("\nTRAINING MATRIX CHECKS")
print("Training rows =", mat_check["training_rows"])
print("Predictor columns =", mat_check["pred_count"])

const_preds = ", ".join(mat_check["constant_preds"])
print("Constant predictors:", const_preds or "None")
print("Design rank with intercept =", mat_check["design_rank"])
print("Expected design rank =", mat_check["exp_design_rank"])
print("Residual DOF =", mat_check["residual_df"])

if not mat_check["ready_for_ols"]:
    raise ValueError("OLS requires full design rank and positive residual DOF.")

#--------------------------------------------------------------------
# Training Mean Baseline & OLS Model Fitting
#--------------------------------------------------------------------

mean_dur = dur_stats["mean"]

base_train_preds = trn.withColumn("prediction", F.lit(mean_dur))
base_val_preds = val.withColumn("prediction", F.lit(mean_dur))

ols_estimator = LinearRegression(
    featuresCol=feat_col,
    labelCol="label",
    predictionCol="prediction",
    fitIntercept=True,
    regParam=0.0,
    elasticNetParam=0.0,
    solver="normal",
    standardization=True
)

ols_model_fit = ols_estimator.fit(trn.select("label", feat_col))
ols_train_out = ols_model_fit.transform(trn)
ols_val_out = ols_model_fit.transform(val)

ols_coefs = ols_model_fit.coefficients
ols_int = ols_model_fit.intercept
ols_summary = ols_model_fit.summary

if len(ols_coefs) != len(pred_names):
    raise ValueError("OLS returned", len(ols_coefs), "coefficients, "
                    "but the feature vector contains", len(pred_names), "predictor names.")

#-------------------------------------------------------------------------
# Training & Validation Performance
#-------------------------------------------------------------------------

pred_batches = [
    ("Training Mean", "train", base_train_preds, 0),
    ("OLS", "train", ols_train_out, pred_cnt),
    ("Training Mean", "validation", base_val_preds, 0),
    ("OLS", "validation", ols_val_out, pred_cnt)
]

metrics_results = []

for model, split, preds, feat_cnt in pred_batches:
    metrics = compute_regression_metrics(preds, feat_cnt, include_adjusted_r2=(split == "train"))

    metrics_results.append({
        "model": model,
        "split": split,
        **metrics
    })

for res in metrics_results:
    split = res["split"]
    expected_rows = audit_data[split]["rows"]

    if res["rows"] != expected_rows:
        raise ValueError(
            res["model"] + ", " + split + ": evaluated " + str(res["rows"]) + " rows, "
            "but counted " + str(expected_rows)
        )

print("\nTRAINING AND VALIDATION PERFORMANCE")
cols = ["model", "split", "rows", "predictors", "r2", "adjusted_r2", "mse", "rmse", "mae"]
metric_rows = []

for res in metrics_results:
    display_row = [res["model"], res["split"], f"{res["rows"]:,}", str(res["predictors"])]

    for metric in ["r2", "adjusted_r2", "mse", "rmse", "mae"]:
        value = res[metric]
        display_row.append("N/A" if value is None else str(round(value, 4)))
    metric_rows.append(display_row)

spark.createDataFrame(metric_rows, cols).show(truncate=False)

csv_path = out_dir + "/regression_train_val_metrics.csv"
with open(csv_path, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=cols)
    writer.writeheader()
    writer.writerows(metrics_results)

print("Metrics saved to", csv_path)

val_metrics = {}

for res in metrics_results:
    if res["split"] == "validation":
        val_metrics[res["model"]] = res

print("\nVALIDATION ERROR COMPARISON")
for metric, unit in [("mse", "squared minutes"), ("rmse", "minutes"), ("mae", "minutes")]:
    base_err = val_metrics["Training Mean"][metric]
    ols_err = val_metrics["OLS"][metric]
    diff = ols_err - base_err

    print(f"{metric.upper()}:\n"
          f"• OLS = {ols_err:.6f}\n"
          f"• Baseline = {base_err:.6f}\n"
          f"• Absolute difference = {abs(diff):.6f} {unit}"
    )

#-------------------------------------------------------------------------
# Coefficient Tests & Confidence Intervals
#-------------------------------------------------------------------------

alpha = 0.05

coeff_test_rows = infer_ols_coefficients(ols_model_fit, pred_names, alpha)

print("\nOLS TRAINING COEFFICIENT TESTS AND 95% CONFIDENCE INTERVALS")
headings = [
    "Term", "Coefficient", "Standard error", "t-statistic",
    "2-sided p-value", "95% CI lower", "95% CI upper", "p < 0.05"
]

num_fields = [
    "coefficient", "standard_error", "t_statistic", "p_value", "ci_lower", "ci_upper"
]

coeff_rows = []

for res in coeff_test_rows:
    row = [res["term"]]

    for field in num_fields:
        value = res[field]
        row.append("N/A" if value is None else f"{value:.6g}")

    sig = res["significant_at_alpha"]
    if sig is None:
        row.append("N/A")
    elif sig:
        row.append("Yes")
    else:
        row.append("No")

    coeff_rows.append(row)

coeff_table = spark.createDataFrame(coeff_rows, headings)
coeff_table.show(n=len(coeff_rows), truncate=False)

#--------------------------------------------------------------------
# Overall Model F-Test
#--------------------------------------------------------------------

model_metrics = {}
for res in metrics_results:
    if res["split"] == "train":
        model_metrics[res["model"]] = res

ols_train = model_metrics["OLS"]
baseline_train = model_metrics["Training Mean"]

f_test = perform_ols_ftest(
    training_metrics=ols_train,
    baseline_training_metrics=baseline_train,
    alpha=alpha
)

print("\nOVERALL OLS F-TEST ON TRAINING DATA")
print("Significance level =", alpha)
print("Numerator DOF =", f_test["df_numerator"])
print("Denominator DOF =", f_test["df_denominator"])

f_stat = f_test["f_statistic"]
pval = f_test["p_value"]

if pval is not None:
    print("F-statistic =", round(f_stat, 4))
    print("p-value =", round(pval, 4))
else:
    print("F-statistic and p-value are unavailable.")
    print("Reason:", f_test["status"])

#--------------------------------------------------------------------
# Review of OLS Results
#--------------------------------------------------------------------

ols_val = val_metrics["OLS"]
baseline_val = val_metrics["Training Mean"]

print("\nREVIEW OF OLS RESULTS")
print("• Training R2 =", ols_train["r2"])
print("• Training adjusted R2 =", ols_train["adjusted_r2"])

for split_name, metrics in [("• Training", ols_train), ("• Validation", ols_val)]:
    print(split_name, "MSE =", round(metrics["mse"], 4), "squared minutes")
    print(split_name, "RMSE =", round(metrics["rmse"], 4), "minutes")
    print(split_name, "MAE =", round(metrics["mae"], 4), "minutes")

ols_rmse = ols_val["rmse"]
baseline_rmse = baseline_val["rmse"]
rmse_diff = ols_rmse - baseline_rmse

print("\nVALIDATION RMSE COMPARISON")
print("• Training-mean baseline =", round(baseline_rmse, 4), "minutes")
print("• OLS =", round(ols_rmse, 4), "minutes")
print("• Difference =", round(rmse_diff, 4), "minutes")

slopes = []
for row in coeff_test_rows:
    if row["term"] != "Intercept":
        slopes.append(row)

intervals_above = intervals_below = intervals_include = undefined = 0

for row in slopes:
    lo = row["ci_lower"]
    hi = row["ci_upper"]

    if lo is None or hi is None:
        undefined += 1
    elif lo > 0:
        intervals_above += 1
    elif hi < 0:
        intervals_below += 1
    else:
        intervals_include += 1

print("\nOLS SLOPE ESTIMATES AND UNCERTAINTY")
print("• 95% intervals that are positive =", intervals_above)
print("• 95% intervals that are negative =", intervals_below)
print("• 95% intervals that include zero =", intervals_include)
print("• Undefined intervals =", undefined)

print("\nOVERALL TRAINING F-TEST")
if f_test["p_value"] is None:
    print("F-test is unavailable:", f_test["status"])
else:
    df_n = f_test["df_numerator"]
    df_d = f_test["df_denominator"]
    f_val = round(f_test["f_statistic"], 6)
    p_val = round(f_test["p_value"], 12)

    print("F(" + str(df_n) + ", " + str(df_d) + ") = " + str(f_val)
          + "; p = " + str(p_val))

review = {
    "model": "OLS",
    "predictors": ols_train["predictors"],
    "train_r2": ols_train["r2"],
    "train_adjusted_r2": ols_train["adjusted_r2"],
    "train_mse": ols_train["mse"],
    "train_rmse": ols_train["rmse"],
    "train_mae": ols_train["mae"],
    "val_r2": ols_val["r2"],
    "val_mse": ols_val["mse"],
    "val_rmse": ols_rmse,
    "val_mae": ols_val["mae"],
    "baseline_val_rmse": baseline_rmse,
    "val_rmse_difference": rmse_diff,
    "slope_intervals_above_zero": intervals_above,
    "slope_intervals_below_zero": intervals_below,
    "slope_intervals_include_zero": intervals_include,
    "undefined_slope_intervals": undefined,
    "overall_f": f_test["f_statistic"],
    "overall_p": f_test["p_value"]
}

review_path = out_dir + "/ols_review.csv"
with open(review_path, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list(review))
    writer.writeheader()
    writer.writerow(review)

print("OLS review saved to:", review_path)

#====================================================================
# MULTIPLE LINEAR REGRESSION: LASSO, RIDGE & ELASTIC NET
#====================================================================

#--------------------------------------------------------------------
# Regularization & Cross-Validation Settings
#--------------------------------------------------------------------

pen_vals = [0.001,
            0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09,
            0.091, 0.092, 0.093, 0.094, 0.095, 0.096, 0.097, 0.098, 0.099,
            0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0]

mix_map = {
    "Lasso": [1.0],
    "Ridge": [0.0],
    "Elastic Net": [0.25, 0.5, 0.75]
}

nfolds = 5
seed = 5644
cv_metric = "rmse"

input_cols = weather_feat + binary_feat + temp_feat + cat_feat
trn_input = trn.select("ID", "label", *input_cols)

folds_data, fold_counts = assign_cv_folds(
    train_data=trn_input,
    num_folds=nfolds,
    seed=seed
)

print("\nTRAINING RECORDS PER CROSS-VALIDATION FOLD")
for fold, count in sorted(fold_counts.items()):
    print("Fold " + str(fold) + ": " + str(count) + " training records")

#--------------------------------------------------------------------
# Training Hyperparameter Tuning
#--------------------------------------------------------------------

all_scores = []
pending = sorted(pen_vals)
max_rounds = 1

for round_num in range(max_rounds + 1):
    all_scores.extend(
        score_penalty_grid(
            train_data=folds_data,
            fold_info=fold_counts,
            penalties=pending,
            mix_grid=mix_map,
            metric=cv_metric
        ))

    best_models = {}

    for family in mix_map:
        family_scores = [
            r for r in all_scores
            if r["model"] == family
        ]

        best = min(
            family_scores,
            key=lambda r: (
                r["cv_mean_error"],
                r["regParam"],
                r["elasticNetParam"]
            )
        )
        best_models[family] = best

        for r in family_scores:
            r["selected"] = r is best

    lower = min(pen_vals)
    upper = max(pen_vals)
    new_penalties = set()

    for family, best in best_models.items():
        penalty = best["regParam"]
        best["regParam_at_grid_edge"] = penalty in (lower, upper)

        if penalty == lower:
            new_penalties.add(lower / 10.0)
        if penalty == upper:
            new_penalties.add(upper * 10.0)

    if not new_penalties:
        break

    if round_num == max_rounds:
        for family, best in best_models.items():
            if best["regParam_at_grid_edge"]:
                print(
                    f"{family}: selected penalty {best['regParam']:g} "
                    "is still at the grid boundary after expansion."
                )
        break

    pending = sorted(new_penalties)
    pen_vals = sorted(set(pen_vals) | new_penalties)
    print("Additional penalties to evaluate:", pending)

print("\nTRAINING CROSS-VALIDATION SCORES")
score_df = spark.createDataFrame(all_scores)
score_df.select("model",
                "regParam",
                "elasticNetParam",
                "cv_mean_error",
                "cv_std_error",
                "selected"
).orderBy("model", "regParam", "elasticNetParam").show(n=len(all_scores), truncate=False)

print("\nSELECTED SETTINGS BY MODEL")
for family, best in best_models.items():
    print(
        f"{family}"
        f"\n• regParam={best['regParam']:g}"
        f"\n• elasticNetParam={best['elasticNetParam']:g}"
        f"\n• Mean CV RMSE={best['cv_mean_error']:.6f} minutes"
        f"\n• Standard Deviation={best['cv_std_error']:.6f} minutes"
    )

print("\nRECORDS USED IN EACH CV SPLIT")
total_rows = sum(fold_counts.values())
for fold, held_out in sorted(fold_counts.items()):
    print(
        f"Fold {fold}: {total_rows - held_out:,} fitting records, "
        f"{held_out:,} held-out records"
    )
#--------------------------------------------------------------------
# Fitting the Selected Regularized Models
#--------------------------------------------------------------------

fit_trn = trn.select("ID", "label", feat_col)
fit_val = val.select("ID", "label", feat_col)

models = {}
coefs = []
fit_summs = {}
preds = {}

for family, settings in best_models.items():
    fitted = LinearRegression(
        featuresCol=feat_col,
        labelCol="label",
        predictionCol="prediction",
        regParam=settings["regParam"],
        elasticNetParam=settings["elasticNetParam"],
        fitIntercept=True,
        standardization=True,
        solver="auto",
        maxIter=500,
        tol=1e-6,
        loss="squaredError"
    ).fit(fit_trn)

    slopes, intercept, iterations = check_regularized_fit(fitted, family, pred_names)

    models[family] = fitted

    for name, slope in zip(pred_names, slopes):
        coefs.append({
            "model": family,
            "term": name,
            "coefficient": slope
        })

    coefs.append({
        "model": family,
        "term": "Intercept",
        "coefficient": intercept
    })

    nonzero = sum(slope != 0.0 for slope in slopes)
    fit_summs[family] = {
        "regParam": settings["regParam"],
        "elasticNetParam": settings["elasticNetParam"],
        "intercept": intercept,
        "iterations": iterations,
        "nonzero_slopes": nonzero
    }

    preds[family] = {}
    for split, data in [("train", fit_trn), ("validation", fit_val)]:
        preds[family][split] = (
            fitted.transform(data).select("ID", "label", "prediction")
        )

#--------------------------------------------------------------------
# Lasso Coefficient Path & Feature Retention
#--------------------------------------------------------------------

lambdas = sorted(set(pen_vals))
best_lam = best_models["Lasso"]["regParam"]
base_lasso = models["Lasso"]

lasso_template = LinearRegression(
    featuresCol=feat_col,
    labelCol="label",
    predictionCol="prediction",
    elasticNetParam=1.0,
    fitIntercept=base_lasso.getFitIntercept(),
    standardization=base_lasso.getStandardization(),
    solver=base_lasso.getSolver(),
    maxIter=base_lasso.getMaxIter(),
    tol=base_lasso.getTol(),
    loss=base_lasso.getLoss()
)

train_ds = fit_trn.select("label", feat_col).persist(StorageLevel.MEMORY_AND_DISK)

coef_slopes = []
coefs_by_lambda = []

for lam in lambdas:
    if lam == best_lam:
        model_at_lambda = base_lasso
    else:
        model_at_lambda = lasso_template.fit(
            train_ds, {lasso_template.regParam: lam}
        )

    slopes, _, _ = check_regularized_fit(
        model_at_lambda,
        f"Lasso at regParam={lam:g}",
        pred_names
    )
    coef_slopes.append(slopes)

    for idx, (name, slope) in enumerate(zip(pred_names, slopes)):
        coefs_by_lambda.append({
            "model": "Lasso",
            "regParam": lam,
            "feature_index": idx,
            "term": name,
            "coefficient": slope,
            "is_zero": slope == 0.0
        })

train_ds.unpersist()

coef_matrix = np.asarray(coef_slopes, dtype=float)

zero_holdings = []

for idx, name in enumerate(pred_names):
    path = coef_matrix[:, idx]
    zero_positions = np.flatnonzero(path == 0.0)

    first_zero_penalty = None
    nonzero_after_first_zero = False

    if zero_positions.size > 0:
        first_pos = int(zero_positions[0])
        first_zero_penalty = lambdas[first_pos]
        nonzero_after_first_zero = bool(np.any(path[first_pos + 1:] != 0.0))

    zero_holdings.append({
        "model": "Lasso",
        "feature_index": idx,
        "term": name,
        "first_tested_zero_lambda": first_zero_penalty,
        "nonzero_after_first_zero": nonzero_after_first_zero
    })

zero_holdings.sort(
    key=lambda r: (
        r["first_tested_zero_lambda"] is None,
        r["first_tested_zero_lambda"],
        r["feature_index"]
    )
)

kept_counts = np.count_nonzero(coef_matrix, axis=1).tolist()

print("\nLASSO PREDICTORS RETAINED BY PENALTY")
for lam, cnt in zip(lambdas, kept_counts):
    sel_lbl = " (CV-selected)" if lam == best_lam else ""
    print(f"Lambda {lam:g}: {cnt} of {len(pred_names)} predictors{sel_lbl}")

lasso_plot_path = plot_lasso_path(lambdas, coef_matrix, pred_names, kept_counts, best_lam, out_dir)
print("Lasso figure saved to:", lasso_plot_path)

path_csv = write_regression_csv("lasso_coefficient_path.csv", coefs_by_lambda, output_dir=out_dir)
zero_csv = write_regression_csv("lasso_zero_order.csv", zero_holdings, output_dir=out_dir)
print("Coefficient path saved to:", path_csv)
print("First-zero table saved to:", zero_csv)

#--------------------------------------------------------------------
# Training & Validation Performance
#--------------------------------------------------------------------

perf_mats = []

for family, split_preds in preds.items():
    predictor_count = models[family].numFeatures

    for split_name, predictions in split_preds.items():
        metrics = compute_regression_metrics(
            predictions,
            predictor_count=predictor_count,
            include_adjusted_r2=False
        )
        perf_mats.append({
            "model": family,
            "split": split_name,
            **metrics
        })

ref_ids = {
    "train": trn.select("ID", "label"),
    "validation": val.select("ID", "label")
}

pred_frames = {}
for model_name, split_name, predictions, _ in pred_batches:
    pred_frames[(model_name, split_name)] = predictions

for family, split_preds in preds.items():
    for split_name, predictions in split_preds.items():
        pred_frames[(family, split_name)] = predictions

for res in metrics_results + perf_mats:
    model_name = res["model"]
    split_name = res["split"]
    expected_rows = audit_data[split_name]["rows"]

    if res["rows"] != expected_rows:
        raise ValueError(
            f"{model_name} evaluated {res['rows']:,} {split_name} records. "
            f"The split contains {expected_rows:,}."
        )

    scored_records = pred_frames[(model_name, split_name)].select("ID", "label")
    missing_records = ref_ids[split_name].exceptAll(scored_records)

    if missing_records.take(1):
        raise ValueError(f"{model_name} used different accident IDs or labels on the {split_name} split.")

compare_mats = metrics_results + perf_mats

metric_cols = ["r2", "adjusted_r2", "mse", "rmse", "mae"]
tbl_cols = ["model", "split", "rows", "predictors", *metric_cols]
tbl_data = []

for res in compare_mats:
    row = [
        res["model"],
        res["split"],
        f"{res['rows']:,}",
        str(res["predictors"])
    ]
    for m in metric_cols:
        metric_value = res[m]
        row.append("N/A" if metric_value is None else f"{metric_value:.6f}")
    tbl_data.append(row)

print("\nTRAINING AND VALIDATION PERFORMANCE")
comparison_table = spark.createDataFrame(tbl_data, tbl_cols)
comparison_table.orderBy("split", "model").show(n=len(tbl_data), truncate=False)

cv_plot_path = plot_regularization_cv(all_scores, out_dir)
print("Regularization CV plot saved to:", cv_plot_path)

#--------------------------------------------------------------------
# Review of Regularized Model Results
#--------------------------------------------------------------------

print("\nSELECTED REGULARIZATION SETTINGS")
for family, summary in fit_summs.items():
    total = models[family].numFeatures
    print(
        f"{family}: regParam={summary['regParam']:g}, "
        f"elasticNetParam={summary['elasticNetParam']:g}, "
        f"retained predictors={summary['nonzero_slopes']}/{total}"
    )

by_split = {"train": {}, "validation": {}}
for row in compare_mats:
    by_split[row["split"]][row["model"]] = row

train_mats = by_split["train"]
val_mats = by_split["validation"]

print("\nTRAINING AND VALIDATION ERRORS (MINUTES)")
print(
    f"{'Model':<15} {'Train RMSE':>12} {'Val RMSE':>12} {'RMSE Difference':>12} "
    f"{'Train MAE':>12} {'Val MAE':>12}"
)
for mod, val_row in val_mats.items():
    train = train_mats[mod]
    rmse_gap = val_row["rmse"] - train["rmse"]
    print(
        f"{mod:<15} {train['rmse']:>12.4f} {val_row['rmse']:>12.4f} "
        f"{rmse_gap:>12.4f} {train['mae']:>12.4f} {val_row['mae']:>12.4f}"
    )

best_val = min(val_mats.values(), key=lambda r: r["rmse"])

print(
    f"\nProvisional leader on validation data: {best_val['model']}. "
    f"RMSE = {best_val['rmse']:.6f} minutes, "
    f"MAE = {best_val['mae']:.6f} minutes."
)

tied_leaders = [
    r["model"] for r in val_mats.values()
    if r["rmse"] == best_val["rmse"]
]
if len(tied_leaders) > 1:
    print("Exact tie for lowest validation RMSE:", ", ".join(tied_leaders))

shrink_vals = []

print("\nCOEFFICIENT CHANGES AND VALIDATION ERROR DIFFERENCES")
for family, model in models.items():
    changes = compare_slopes_with_ols(ols_model_fit, model)
    val_row = val_mats[family]

    review = {
        "model": family,
        **changes,
        "rmse_minus_ols": val_row["rmse"] - val_mats["OLS"]["rmse"],
        "rmse_minus_baseline": val_row["rmse"] - val_mats["Training Mean"]["rmse"],
        "mae_minus_ols": val_row["mae"] - val_mats["OLS"]["mae"],
        "mae_minus_baseline": val_row["mae"] - val_mats["Training Mean"]["mae"]
    }
    shrink_vals.append(review)

    print(
        f"{family}: {review['smaller_nonzero_slopes']} slopes smaller and non-zero, "
        f"{review['newly_zero_slopes']} OLS slopes set to zero.\n"
        f"  RMSE difference: {review['rmse_minus_ols']:+.6f} vs OLS, "
        f"{review['rmse_minus_baseline']:+.6f} vs baseline.\n"
        f"  MAE difference:  {review['mae_minus_ols']:+.6f} vs OLS, "
        f"{review['mae_minus_baseline']:+.6f} vs baseline."
    )

all_rows = []
for row in compare_mats:
    is_validation = row["split"] == "validation"
    all_rows.append({
        **row,
        "provisional_leader": (
            is_validation and row["model"] == best_val["model"]
        ),
        "lowest_validation_rmse": (
            is_validation and row["rmse"] == best_val["rmse"]
        )
    })

comparison_path = write_regression_csv(
    "regularization_metrics.csv",
    all_rows,
    output_dir=out_dir
)

model_review = {r["model"]: r for r in shrink_vals}
final_rows = []

for family, fit in fit_summs.items():
    selected = best_models[family]
    final_rows.append({
        **model_review[family],
        **fit,
        "total_predictors": models[family].numFeatures,
        "featuresCol": feat_col,
        "selection_metric": cv_metric,
        "cv_mean_error": selected["cv_mean_error"],
        "cv_std_error": selected["cv_std_error"],
        "regParam_at_grid_edge": selected["regParam_at_grid_edge"]
    })

settings_path = write_regression_csv(
    "regularization_selected_settings.csv",
    final_rows,
    output_dir=out_dir
)

cv_cols = ["model", "featuresCol", "regParam", "elasticNetParam", "cv_mean_error", "cv_std_error", "selected"]
cv_data = [
    {c: r[c] for c in cv_cols}
    for r in all_scores
]

cv_path = write_regression_csv(
    "all_scores.csv",
    cv_data,
    output_dir=out_dir
)

total_train_rows = sum(fold_counts.values())
fold_info = []

for fold, held_out in sorted(fold_counts.items()):
    fold_info.append({
        "fold": fold,
        "fitting_rows": total_train_rows - held_out,
        "held_out_rows": held_out,
        "num_folds": nfolds,
        "seed": seed,
        "fold_assignment": "pmod(xxhash64(ID, seed), num_folds)",
        "mean_dur_minutes": mean_dur
    })

folds_path = write_regression_csv(
    "regularization_cv_folds.csv",
    fold_info,
    output_dir=out_dir
)

print("\nREGULARIZATION RESULTS")
print("Training and validation comparison saved to:", comparison_path)
print("Selected settings and coefficient review saved to:", settings_path)
print("All tested settings and CV scores saved to:", cv_path)
print("Cross-validation fold details saved to:", folds_path)

final_models = {"OLS": ols_model_fit, **models}
regressor_comparison = compare_mats.copy()

#====================================================================
# OTHER REGRESSORS
#====================================================================

#--------------------------------------------------------------------
# Decision Tree Regressor
#--------------------------------------------------------------------

tree_grid = {
    "maxDepth": [3, 5, 8],
    "minInstancesPerNode": [100, 1000],
    "maxBins": [32, 64],
    "minInfoGain": [0.0]
}

model_nm = "Decision tree full"
est = DecisionTreeRegressor(
    featuresCol=feat_col,
    labelCol="label",
    predictionCol="prediction",
    impurity="variance",
    seed=seed
)

cv_start = time.time()
cv_out = score_tree_grid(
    folded_train=folds_data,
    fold_counts=fold_counts,
    estimator=est,
    search_grid=tree_grid,
    metric=cv_metric
)
cv_time = time.time() - cv_start

best_cfg = min(cv_out, key=lambda r: r["cv_mean_error"])
for r in cv_out:
    r["selected"] = r is best_cfg

sel_params = {k: best_cfg[k] for k in tree_grid}

print("\nDECISION TREE TRAINING CROSS-VALIDATION")
cv_cols = [*tree_grid, "cv_mean_error", "cv_std_error", "selected"]

spark.createDataFrame(cv_out).select(*cv_cols).orderBy(
    "cv_mean_error", "maxDepth", "minInstancesPerNode", "maxBins"
).show(n=len(cv_out), truncate=False)

print("Selected settings:", sel_params)
for name, vals in tree_grid.items():
    if len(vals) > 1:
        cur = sel_params[name]
        if cur == min(vals):
            print(f"{name}={cur} is at the lower grid boundary.")
        elif cur == max(vals):
            print(f"{name}={cur} is at the upper grid boundary.")

train_df = fit_trn.select("label", feat_col).persist(StorageLevel.MEMORY_AND_DISK)

if train_df.count() != audit_data["train"]["rows"]:
    raise ValueError("Decision tree training row count differs from the audit.")

fit_cfg = {
    est.getParam(k): v for k, v in sel_params.items()
}

fit_start = time.time()
model = est.fit(train_df, fit_cfg)
dt_fit_time = time.time() - fit_start

train_df.unpersist()

if model.numFeatures != len(pred_names):
    raise ValueError("The fitted tree and predictor-name list have different sizes.")

preds_by_split = {}
metrics_by_split = []

for split_nm, split_data in [("train", fit_trn), ("validation", fit_val)]:
    pred_df = model.transform(split_data).select("ID", "label", "prediction")
    m = compute_regression_metrics(
        pred_df,
        predictor_count=model.numFeatures,
        include_adjusted_r2=False
    )

    if m["rows"] != audit_data[split_nm]["rows"]:
        raise ValueError(f"Decision tree row count changed on {split_nm}.")

    scored = pred_df.select("ID", "label")
    if ref_ids[split_nm].exceptAll(scored).take(1):
        raise ValueError(f"Decision tree IDs or labels differ on {split_nm}.")

    preds_by_split[split_nm] = pred_df
    metrics_by_split.append({
        "model": model_nm,
        "split": split_nm,
        **m
    })

summary = {
    "model": model_nm,
    **sel_params,
    "actual_depth": model.depth,
    "num_nodes": model.numNodes,
    "predictors": model.numFeatures,
    "featuresCol": feat_col,
    "impurity": est.getImpurity(),
    "selection_metric": cv_metric,
    "num_folds": nfolds,
    "seed": seed,
    "cv_mean_error": best_cfg["cv_mean_error"],
    "cv_std_error": best_cfg["cv_std_error"],
    "cv_seconds": cv_time,
    "final_fit_seconds_excluding_preprocessing": dt_fit_time
}

print("\nFITTED DECISION TREE")
for k, v in summary.items():
    print(f"{k}: {v}")

rules = named_decision_tree_rules(model, pred_names)
print("\nDECISION TREE RULES (FIRST 12 LINES)")
print("\n".join(rules.splitlines()[:12]))

imps = [
    {"feature_index": i, "term": n, "importance": float(s)}
    for i, (n, s) in enumerate(zip(pred_names, model.featureImportances))
]
imps.sort(key=lambda r: (-r["importance"], r["feature_index"]))

print("\nDECISION TREE FEATURE IMPORTANCE")
for r in imps:
    print(f"{r['importance']:.6f}  {r['term']}")

all_metrics = compare_mats + metrics_by_split

val_rows = sorted(
    (r for r in all_metrics if r["split"] == "validation"),
    key=lambda r: r["rmse"]
)
best_val = val_rows[0]

print("\nVALIDATION PERFORMANCE INCLUDING THE DECISION TREE")
print(f"{'Model':<22} {'RMSE (minutes)':>16} {'MAE (minutes)':>16}")
for r in val_rows:
    print(f"{r['model']:<22} {r['rmse']:>16.6f} {r['mae']:>16.6f}")

print(
    f"Provisional leader: {best_val['model']}, "
    f"RMSE={best_val['rmse']:.6f} minutes, "
    f"MAE={best_val['mae']:.6f} minutes."
)

files_to_save = {
    "decision_tree_cv_scores.csv": cv_out,
    "decision_tree_summary.csv": [summary],
    "decision_tree_feature_importance.csv": imps,
    "decision_tree_regressor_comparison.csv": all_metrics,
}
for fn, rows in files_to_save.items():
    saved_path = write_regression_csv(fn, rows, output_dir=out_dir)
    print("Saved:", saved_path)

rules_file = Path(out_dir) / "decision_tree_rules.txt"
rules_file.write_text(rules + "\n", encoding="utf-8")
print("Decision tree rules saved to:", rules_file)

final_models[model_nm] = model

#--------------------------------------------------------------------
# Random Forest Regressor
#--------------------------------------------------------------------

grid_config = {
    "numTrees": [20, 50],
    "maxDepth": [5, 8],
    "minInstancesPerNode": [100, 1000],
    "featureSubsetStrategy": ["sqrt", "onethird"],
    "maxBins": [32],
    "subsamplingRate": [1.0],
    "minInfoGain": [0.0]
}

model_name = "Random Forest"
rf_estimator = RandomForestRegressor(
    featuresCol=feat_col,
    labelCol="label",
    predictionCol="prediction",
    impurity="variance",
    bootstrap=True,
    seed=seed
)

cv_start = time.time()
cv_results = score_tree_grid(
    folded_train=folds_data,
    fold_counts=fold_counts,
    estimator=rf_estimator,
    search_grid=grid_config,
    metric=cv_metric
)

cv_time = time.time() - cv_start

best_row = min(cv_results, key=lambda row: row["cv_mean_error"])
for row in cv_results:
    row["selected"] = row is best_row

best_params = {name: best_row[name] for name in grid_config}

print("\nRANDOM FOREST TRAINING CROSS-VALIDATION")
display_cols = [*grid_config, "cv_mean_error", "cv_std_error", "selected"]
spark.createDataFrame(cv_results).select(*display_cols).orderBy(
    "cv_mean_error", *grid_config
).show(n=len(cv_results), truncate=False)

print("Selected forest settings:", best_params)

for name in ["numTrees", "maxDepth", "minInstancesPerNode"]:
    values = grid_config[name]
    selected_value = best_row[name]
    lower = min(values)
    upper = max(values)

    if selected_value == lower:
        print(f"{name}={selected_value} is at the lower grid boundary.")
    elif selected_value == upper:
        print(f"{name}={selected_value} is at the upper grid boundary.")

train_data = fit_trn.select("label", feat_col).persist(StorageLevel.MEMORY_AND_DISK)

if train_data.count() != audit_data["train"]["rows"]:
    raise ValueError("Random forest training row count differs from the audit.")

fit_cfg = {
    rf_estimator.getParam(name): value
    for name, value in best_params.items()
}

fit_start = time.time()
rf_model = rf_estimator.fit(train_data, fit_cfg)
rf_fit_time = time.time() - fit_start

train_data.unpersist()

if rf_model.numFeatures != len(pred_names):
    raise ValueError("The fitted forest and predictor-name list have different sizes.")

preds, rf_metrics = evaluate_tree_splits(rf_model, model_name, fit_trn, fit_val, ref_ids, audit_data)

tree_depths = [tree.depth for tree in rf_model.trees]

summary_dict = {
    "model": model_name,
    **best_params,
    "bootstrap": rf_model.getBootstrap(),
    "featuresCol": feat_col,
    "impurity": rf_model.getImpurity(),
    "actual_tree_count": len(tree_depths),
    "total_nodes": rf_model.totalNumNodes,
    "min_tree_depth": min(tree_depths),
    "mean_tree_depth": sum(tree_depths) / len(tree_depths),
    "max_tree_depth": max(tree_depths),
    "predictors": rf_model.numFeatures,
    "selection_metric": cv_metric,
    "num_folds": nfolds,
    "seed": seed,
    "cv_mean_error": best_row["cv_mean_error"],
    "cv_std_error": best_row["cv_std_error"],
    "cv_seconds": cv_time,
    "final_fit_seconds_excluding_preprocessing": rf_fit_time
}

print("\nFITTED RANDOM FOREST")
for name, value in summary_dict.items():
    print(f"{name}: {value}")

feature_importance = [
    {"feature_index": index, "term": name, "importance": float(score)}
    for index, (name, score) in enumerate(zip(pred_names, rf_model.featureImportances))
]
feature_importance.sort(key=lambda row: (-row["importance"], row["feature_index"]))

print("\nRANDOM FOREST FEATURE IMPORTANCE")
for row in feature_importance:
    print(f"{row['importance']:.6f}  {row['term']}")

comparison_rows = []

for comparison_name, metric_rows, fit_seconds in [
    (model_nm, metrics_by_split, dt_fit_time),
    (model_name, rf_metrics, rf_fit_time)
]:
    by_split = {row["split"]: row for row in metric_rows}
    train = by_split["train"]
    val_row = by_split["validation"]

    comparison_rows.append({
        "model": comparison_name,
        "train_rmse": train["rmse"],
        "validation_rmse": val_row["rmse"],
        "validation_minus_train_rmse": val_row["rmse"] - train["rmse"],
        "train_mae": train["mae"],
        "validation_mae": val_row["mae"],
        "validation_minus_train_mae": val_row["mae"] - train["mae"],
        "final_fit_seconds_excluding_preprocessing": fit_seconds
    })

print("\nSINGLE TREE AND RANDOM FOREST")
for row in comparison_rows:
    print(
        f"{row['model']}: "
        f"validation RMSE={row['validation_rmse']:.4f} min, "
        f"RMSE gap={row['validation_minus_train_rmse']:+.4f} min, "
        f"validation MAE={row['validation_mae']:.4f} min, "
        f"MAE gap={row['validation_minus_train_mae']:+.4f} min, "
        f"final fit={row['final_fit_seconds_excluding_preprocessing']:.2f} seconds"
    )

all_metrics = compare_mats + metrics_by_split + rf_metrics
valid_rows = sorted(
    (row for row in all_metrics if row["split"] == "validation"),
    key=lambda row: row["rmse"]
)
best_model = valid_rows[0]

print("\nVALIDATION PERFORMANCE INCLUDING THE RANDOM FOREST")
print(f"{'Model':<22} {'RMSE (minutes)':>16} {'MAE (minutes)':>16}")
for row in valid_rows:
    print(f"{row['model']:<22} {row['rmse']:>16.6f} {row['mae']:>16.6f}")

print("Provisional validation RMSE leader:", best_model["model"])

output_files = {
    "random_forest_cv_scores.csv": cv_results,
    "random_forest_summary.csv": [summary_dict],
    "random_forest_feature_importance.csv": feature_importance,
    "decision_tree_random_forest_comparison.csv": comparison_rows,
    "random_forest_regressor_comparison.csv": all_metrics
}

for filename, rows in output_files.items():
    saved_path = write_regression_csv(filename, rows, output_dir=out_dir)
    print("Random forest regression results saved to:", saved_path)

final_models[model_name] = rf_model

#--------------------------------------------------------------------
# Gradient-Boosted Tree Regressor
#--------------------------------------------------------------------

boost_grid = {
    "maxIter": [20, 50],
    "stepSize": [0.05, 0.1],
    "maxDepth": [3, 5],
    "minInstancesPerNode": [100],
    "maxBins": [32],
    "subsamplingRate": [1.0],
    "minInfoGain": [0.0]
}

bst_name = "Gradient-Boosted Tree"
bst_model = GBTRegressor(
    featuresCol=feat_col,
    labelCol="label",
    predictionCol="prediction",
    lossType="squared",
    featureSubsetStrategy="all",
    seed=seed
)

cv_start = time.time()
cv_results = score_tree_grid(
    folded_train=folds_data,
    fold_counts=fold_counts,
    estimator=bst_model,
    search_grid=boost_grid,
    metric=cv_metric
)
cv_time = time.time() - cv_start

bst_sel = min(cv_results, key=lambda row: row["cv_mean_error"])
for row in cv_results:
    row["selected"] = row is bst_sel

bst_params = {name: bst_sel[name] for name in boost_grid}

print("\nGRADIENT-BOOSTED TREE TRAINING CROSS-VALIDATION")
cv_cols = [*boost_grid, "cv_mean_error", "cv_std_error", "selected"]
spark.createDataFrame(cv_results).select(*cv_cols).orderBy(
    "cv_mean_error", "maxIter", "stepSize", "maxDepth"
).show(n=len(cv_results), truncate=False)

print("Selected boosting settings:", bst_params)
for name in ["maxIter", "stepSize", "maxDepth"]:
    val = bst_sel[name]
    boundary = "lower" if val == min(boost_grid[name]) else "upper"
    print(f"{name}={val:g} is at the {boundary} boundary of the tested grid.")

bst_train = fit_trn.select("label", feat_col).persist(StorageLevel.MEMORY_AND_DISK)

if bst_train.count() != audit_data["train"]["rows"]:
    raise ValueError("Gradient boosting training row count differs from the audit.")

bst_fit_params = {
    bst_model.getParam(name): value
    for name, value in bst_params.items()
}

fit_start = time.time()
bst_model_final = bst_model.fit(bst_train, bst_fit_params)
bst_fit_time = time.time() - fit_start

bst_train.unpersist()

if bst_model_final.numFeatures != len(pred_names):
    raise ValueError("The fitted boosted model and predictor-name list have different sizes.")

bst_pred, bst_metrics = evaluate_tree_splits(bst_model_final, bst_name, fit_trn, fit_val, ref_ids, audit_data)

bst_trees = bst_model_final.trees
bst_weights = bst_model_final.treeWeights

if len(bst_trees) != len(bst_weights):
    raise ValueError("The fitted tree count differs from the number of boosting weights.")

bst_iter_rows = []
for iteration, (tree, weight) in enumerate(zip(bst_trees, bst_weights), start=1):
    bst_iter_rows.append({
        "iteration": iteration,
        "tree_weight": float(weight),
        "tree_depth": tree.depth,
        "node_count": tree.numNodes
    })

bst_depths = [row["tree_depth"] for row in bst_iter_rows]
bst_summary = {
    "model": bst_name,
    **bst_params,
    "featuresCol": feat_col,
    "lossType": bst_model_final.getLossType(),
    "featureSubsetStrategy": bst_model_final.getFeatureSubsetStrategy(),
    "early_stopping": False,
    "actual_boosting_iterations": len(bst_trees),
    "total_nodes": bst_model_final.totalNumNodes,
    "min_tree_depth": min(bst_depths),
    "mean_tree_depth": sum(bst_depths) / len(bst_depths),
    "max_tree_depth": max(bst_depths),
    "predictors": bst_model_final.numFeatures,
    "selection_metric": cv_metric,
    "num_folds": nfolds,
    "seed": seed,
    "cv_mean_error": bst_sel["cv_mean_error"],
    "cv_std_error": bst_sel["cv_std_error"],
    "cv_seconds": cv_time,
    "final_fit_seconds_excluding_preprocessing": bst_fit_time
}

print("\nFITTED GRADIENT-BOOSTED TREE MODEL")
for name, value in bst_summary.items():
    print(f"{name}: {value}")

bst_imp = [
    {"feature_index": index, "term": name, "importance": float(score)}
    for index, (name, score) in enumerate(zip(pred_names, bst_model_final.featureImportances))
]
bst_imp.sort(key=lambda row: (-row["importance"], row["feature_index"]))

print("\nGRADIENT-BOOSTED TREE FEATURE IMPORTANCE")
for row in bst_imp:
    print(f"{row['importance']:.6f}  {row['term']}")

bst_split_map = {row["split"]: row for row in bst_metrics}
bst_train_m = bst_split_map["train"]
bst_val_m = bst_split_map["validation"]

bst_comp_row = {
    "model": bst_name,
    "train_rmse": bst_train_m["rmse"],
    "validation_rmse": bst_val_m["rmse"],
    "validation_minus_train_rmse": bst_val_m["rmse"] - bst_train_m["rmse"],
    "train_mae": bst_train_m["mae"],
    "validation_mae": bst_val_m["mae"],
    "validation_minus_train_mae": bst_val_m["mae"] - bst_train_m["mae"],
    "final_fit_seconds_excluding_preprocessing": bst_fit_time
}
tree_method_res = comparison_rows + [bst_comp_row]

print("\nTHREE TREE METHODS: VALIDATION ERRORS, ERROR GAPS, AND FIT TIME")
spark.createDataFrame(tree_method_res).select(
    "model",
    "validation_rmse",
    "validation_minus_train_rmse",
    "validation_mae",
    "validation_minus_train_mae",
    "final_fit_seconds_excluding_preprocessing"
).orderBy("validation_rmse").show(truncate=False)

all_reg_res = compare_mats + metrics_by_split + rf_metrics + bst_metrics
val_rows = sorted(
    (row for row in all_reg_res if row["split"] == "validation"),
    key=lambda row: row["rmse"]
)
best_val = val_rows[0]

print("\n2021 VALIDATION PERFORMANCE FOR ALL REGRESSORS")
print(f"{'Model':<28} {'RMSE (minutes)':>16} {'MAE (minutes)':>16}")
for row in val_rows:
    print(f"{row['model']:<28} {row['rmse']:>16.6f} {row['mae']:>16.6f}")

print(
    f"Provisional leader: {best_val['model']}, "
    f"RMSE={best_val['rmse']:.6f} minutes, "
    f"MAE={best_val['mae']:.6f} minutes."
)

bst_files = {
    "gbt_cv_scores.csv": cv_results,
    "gbt_summary.csv": [bst_summary],
    "gbt_tree_weights_and_depths.csv": bst_iter_rows,
    "gbt_feature_importance.csv": bst_imp,
    "tree_method_comparison.csv": tree_method_res,
    "gbt_regressor_comparison.csv": all_reg_res
}

for filename, rows in bst_files.items():
    saved_path = write_regression_csv(filename, rows, output_dir=out_dir)
    print("Gradient-boosted tree regression results saved to:", saved_path)

final_models[bst_name] = bst_model_final

#====================================================================
# REGRESSOR EVALUATION
#====================================================================

#--------------------------------------------------------------------
# Final Model Selection
#--------------------------------------------------------------------

baseline = "Training Mean"
expected_models = set(final_models)
expected_models.add(baseline)

val_entries = [row["model"] for row in val_rows]

if len(val_entries) != len(expected_models) or set(val_entries) != expected_models:
    raise ValueError("Expected one validation result per fitted model and one for Training Mean.")

print("\nFINAL MODEL SELECTION ON VALIDATION RECORDS")
print(f"{'Model':<28} {'RMSE (minutes)':>16} {'MAE (minutes)':>16}")

for row in val_rows:
    print(f"{row['model']:<28} {row['rmse']:>16.6f} {row['mae']:>16.6f}")

best_metrics = dict(val_rows[0])
best_model = best_metrics["model"]

ties = [row["model"] for row in val_rows if row["rmse"] == best_metrics["rmse"]]
if len(ties) > 1:
    print("Exact tie for lowest validation RMSE:", ", ".join(ties))

final_model = final_models[best_model] if best_model != baseline else None

record = {
    "selected_model": best_model,
    "selection_metric": "rmse",
    "selection_year": 2021,
    "validation_rmse_minutes": best_metrics["rmse"],
    "validation_mae_minutes": best_metrics["mae"],
    "predictors": best_metrics["predictors"],
    "training_period": "2016-2020",
    "test_period": "2022-2023",
    "refitted_on_validation": False,
    "mean_dur_minutes": mean_dur
}

if final_model:
    config_keys = [
        "featuresCol", "fitIntercept", "standardization", "solver",
        "regParam", "elasticNetParam", "maxIter", "tol", "loss", "lossType",
        "maxDepth", "minInstancesPerNode", "maxBins", "minInfoGain",
        "impurity", "numTrees", "featureSubsetStrategy", "bootstrap",
        "subsamplingRate", "stepSize", "seed"
    ]
    for name in config_keys:
        if final_model.hasParam(name) and final_model.isDefined(name):
            record[name] = final_model.getOrDefault(name)

selection_path = write_regression_csv(
    "final_model_selection.csv",
    [record],
    output_dir=out_dir
)
print("Final model fixed before test evaluation:", best_model)
print("Selection record saved to:", selection_path)

prepared_test = tst

#--------------------------------------------------------------------
# Test Predictions & Performance Metrics
#--------------------------------------------------------------------

final_tst_preds = predict_duration(prepared_test, final_model, mean_dur)

base_preds = (final_tst_preds
    if best_model == baseline
    else predict_duration(prepared_test, None, mean_dur))

model_preds = {best_model: final_tst_preds}
if best_model != baseline:
    model_preds[baseline] = base_preds

ref_records = prepared_test.select("ID", "label")
ref_count = audit_data["test"]["rows"]

for name, predictions in model_preds.items():
    scored = predictions.select("ID", "label")
    if ref_records.exceptAll(scored).take(1):
        raise ValueError(f"{name} is missing expected test IDs or labels.")

metrics_list = []

for name, predictions in model_preds.items():
    feature_count = 0 if name == baseline else final_model.numFeatures

    metrics = compute_regression_metrics(
        predictions,
        predictor_count=feature_count,
        include_adjusted_r2=name in ["OLS", baseline]
    )

    if metrics["rows"] != ref_count:
        raise ValueError(
            f"{name} scored {metrics['rows']:,} test records. "
            f"The test audit contains {ref_count:,}."
        )

    metrics_list.append({"model": name, "split": "test", **metrics})

out_path = write_regression_csv("metrics_list.csv", metrics_list, output_dir=out_dir)

print("\nTEST PERFORMANCE")
for row in metrics_list:
    r2_val = "N/A" if row["r2"] is None else f"{row['r2']:.6f}"
    adj_r2 = "N/A" if row["adjusted_r2"] is None else f"{row['adjusted_r2']:.6f}"

    print(
        f"{row['model']}: "
        f"\n• Rows={row['rows']:,} "
        f"\n• R2={r2_val} "
        f"\n• Adjusted R2={adj_r2} "
        f"\n• MSE={row['mse']:.6f} min² "
        f"\n• RMSE={row['rmse']:.6f} min "
        f"\n• MAE={row['mae']:.6f} min"
    )

print("Test metrics saved to:", out_path)

#--------------------------------------------------------------------
# Training, Validation & Test Comparison
#--------------------------------------------------------------------

splits_config = {"train": "2016-2020", "validation": "2021", "test": "2022-2023"}

unique_models = list(dict.fromkeys([best_model, baseline]))

metrics_map = {}
for row in all_reg_res + metrics_list:
    if row["model"] not in unique_models:
        continue
    key = (row["model"], row["split"])
    if key in metrics_map:
        raise ValueError(f"Duplicate entry for {key}")
    metrics_map[key] = row

summary_rows = []
for model in unique_models:
    for split, period in splits_config.items():
        row = metrics_map[(model, split)]

        if row["rows"] != audit_data[split]["rows"]:
            raise ValueError(f"Row count mismatch for {model} on {split}")

        summary_rows.append({
            **row,
            "period": period,
            "validation_selected": model == best_model,
            "baseline": model == baseline
        })

diff_list = []
for split, period in splits_config.items():
    best = metrics_map[(best_model, split)]
    base = metrics_map[(baseline, split)]

    diff_list.append({
        "split": split,
        "period": period,
        "selected_model": best_model,
        "rmse_difference_minutes": best["rmse"] - base["rmse"],
        "mae_difference_minutes": best["mae"] - base["mae"],
        "mse_difference_squared_minutes": best["mse"] - base["mse"]
    })

print("\nTRAINING, VALIDATION, AND TEST ERRORS")
print(f"{'Model':<28} {'Split':<12} {'Rows':>10} {'RMSE':>14} {'MAE':>14} {'MSE':>18}")

for row in summary_rows:
    print(f"{row['model']:<28} {row['split']:<12} {row['rows']:>10,} "
          f"{row['rmse']:>14.4f} {row['mae']:>14.4f} {row['mse']:>18.4f}")

test_entry = next(r for r in diff_list if r["split"] == "test")
print(f"\nTest errors for {best_model} minus {baseline}: "
      f"RMSE {test_entry['rmse_difference_minutes']:+.4f} min, "
      f"MAE {test_entry['mae_difference_minutes']:+.4f} min.")

comparison_path = write_regression_csv("final_train_validation_test_metrics.csv", summary_rows, output_dir=out_dir)
diff_path = write_regression_csv("final_errors_relative_to_baseline.csv", diff_list, output_dir=out_dir)

print("Metrics saved to:", comparison_path)
print("Baseline differences saved to:", diff_path)
print("Selection details and training baseline saved to:", selection_path)

print("\nModel selected on validation:", best_model)

#--------------------------------------------------------------------
# Actual-VS-Predicted & Residual Plots
#--------------------------------------------------------------------

final_trn_preds = predict_duration(trn, final_model, mean_dur)

plot_rows = {
    split: audit_data[split]["rows"]
    for split in ["train", "test"]
}
plots_path = Path(out_dir) / "final_plots"
plots_path.mkdir(parents=True, exist_ok=True)

dens_report = save_final_density_plots(
    final_trn_preds,
    final_tst_preds,
    out_dir=plots_path,
    model_nm=best_model,
    bins=100,
    row_limit=plot_rows,
    zoom_qs=(0.005, 0.995),
    symlog_linthresh=60.0
)

max_pts = 5000
rng_seed = seed
scat_report = save_final_regression_plots(
    final_trn_preds,
    final_tst_preds,
    output_dir=plots_path,
    model_name=best_model,
    max_points_per_split=max_pts,
    seed=rng_seed,
    plt_cfg=dens_report["plt_cfg"]
)

cutoffs = sorted(set(final_trn_preds.approxQuantile("prediction", [0.25, 0.50, 0.75], 0.0001)))

band = F.lit(0)
for cutoff in cutoffs:
    band = band + (F.col("prediction") > F.lit(cutoff)).cast("int")

diag_rows = []
for split, preds in [("train", final_trn_preds), ("test", final_tst_preds)]:
    summaries = (
        preds
        .withColumn("residual", F.col("label") - F.col("prediction"))
        .withColumn("band", band)
        .groupBy("band")
        .agg(
            F.count("*").alias("rows"),
            F.min("prediction").alias("min_predicted_minutes"),
            F.max("prediction").alias("max_predicted_minutes"),
            F.avg("residual").alias("mean_residual_minutes"),
            F.stddev_pop("residual").alias("residual_sd_minutes"),
            F.min("residual").alias("min_residual_minutes"),
            F.max("residual").alias("max_residual_minutes")
        )
        .orderBy("band")
        .collect()
    )

    for summary in summaries:
        diag_rows.append({"split": split, **summary.asDict()})

diag_path = write_regression_csv("final_residual_diagnostics.csv", diag_rows, output_dir=plots_path)

for row in diag_rows:
    print(
        f"{row['split']}\n "
        f"• Predicted {row['min_predicted_minutes']:.2f} to {row['max_predicted_minutes']:.2f} min\n "
        f"• Mean residual {row['mean_residual_minutes']:+.2f} min\n "
        f"• Residual SD {row['residual_sd_minutes']:.2f} min\n "
        f"• Range [{row['min_residual_minutes']:.2f}, {row['max_residual_minutes']:.2f}] min"
    )

#--------------------------------------------------------------------
# Evaluation Outputs
#--------------------------------------------------------------------

sources = []

for plot_type, report, source_path in [
    ("density", dens_report, dens_report["bin_path"]),
    ("scatter", scat_report, scat_report["sample_path"])
]:
    for kind, figure_path in report["plots"].items():
        sources.append({
            "model": model_name,
            "plot": kind,
            "plot_type": plot_type,
            "figure_file": str(figure_path),
            "source_file": str(source_path),
            "settings_file": str(dens_report["settings_path"]),
            "input_dataset": data,
            "sample_seed": rng_seed if plot_type == "scatter" else None,
            "sample_cap_per_split": max_pts if plot_type == "scatter" else None,
            "residual_definition": "actual - predicted",
            "units": "minutes"
        })

manifest_path = write_regression_csv("final_figure_sources.csv", sources, output_dir=plots_path)

for split in ["train", "test"]:
    expected = plot_rows[split]
    metric_count = metrics_map[(best_model, split)]["rows"]
    dens_count = dens_report["row_counts"][split]
    scat_count = scat_report["sample_counts"][split]

    if metric_count != expected or dens_count != expected:
        raise ValueError(f"Full-split metric or density count differs for {split}.")
    if scat_count != min(max_pts, expected):
        raise ValueError(f"Unexpected scatter sample size for {split}.")

    print(f"{split}: "
          f"\n• {metric_count:,} records in metrics "
          f"\n• {dens_count:,} in density plots "
          f"\n• {scat_count:,} in scatter plots")

rec_inputs = {
    "selected_model": model_name,
    "selection": record,
    "validation_metrics": best_metrics,
    "test_metrics": metrics_map[(best_model, "test")],
    "baseline_test_metrics": metrics_map[(baseline, "test")],
    "test_difference_from_baseline": test_entry,
    "comparison_file": str(comparison_path),
    "residual_diagnostics_file": str(diag_path),
    "figure_manifest": str(manifest_path)
}

#====================================================================
# REGRESSOR COMPARISON AND RECOMMENDATION
#====================================================================

all_rows = all_reg_res + metrics_list

out = []
for row in all_rows:
    entry = {
        "model": row["model"],
        "winner": row["model"] == best_model,
        "split": row["split"],
        "period": splits_config[row["split"]],
        "rows": row["rows"],
        "predictors": row["predictors"],
        "r2": row["r2"],
        "adjusted_r2": row["adjusted_r2"],
        "mse_min_squared": row["mse"],
        "rmse_min": row["rmse"],
        "mae_min": row["mae"]
    }
    out.append(entry)

model_idx = {r["model"]: i for i, r in enumerate(val_rows)}
split_idx = {"train": 0, "validation": 1, "test": 2}

out.sort(key=lambda x: (model_idx[x["model"]], split_idx[x["split"]]))

headers = list(out[0])
metrics = {"r2", "adjusted_r2", "mse_min_squared", "rmse_min", "mae_min"}

formatted_rows = []

for row in out:
    row_vals = []

    for col in headers:
        val = row[col]

        if val is None:
            row_vals.append("N/A")
        elif col in metrics:
            row_vals.append(f"{val:.4f}")
        else:
            row_vals.append(str(val))

    formatted_rows.append(row_vals)

print("\nFINAL REGRESSOR COMPARISON")
spark.createDataFrame(formatted_rows, headers).show(n=len(formatted_rows), truncate=False)

print(
    f"Recommended model by validation RMSE: {best_model}\n"
    f"Validation RMSE: {rec_inputs['validation_metrics']['rmse']:,.4f} minutes\n"
    f"Test RMSE: {rec_inputs['test_metrics']['rmse']:,.4f} minutes"
)

out_path = write_regression_csv("final_regressor_comparison.csv", out, output_dir=out_dir)
print("Final regressor comparison saved to:", out_path)

spark.stop()

#====================================================================
# SOURCES
#====================================================================
# https://spark.apache.org/docs/latest/sql-data-sources-parquet.html
# https://spark.apache.org/docs/latest/api/python/reference/pyspark.sql/api/pyspark.sql.DataFrame.persist.html
# https://spark.apache.org/docs/latest/api/python/reference/api/pyspark.ml.feature.VectorAssembler.html
# https://spark.apache.org/docs/latest/api/python/reference/pyspark.sql/api/pyspark.sql.DataFrame.approxQuantile.html
# https://scikit-learn.org/stable/modules/generated/sklearn.dummy.DummyRegressor.html
# https://spark.apache.org/docs/latest/api/python/reference/api/pyspark.ml.regression.LinearRegression.html
# https://spark.apache.org/docs/latest/api/python/reference/api/pyspark.ml.regression.LinearRegressionSummary.html
# https://online.stat.psu.edu/stat501/Lesson05
# https://online.stat.psu.edu/stat501/Lesson06
# https://spark.apache.org/docs/latest/ml-tuning.html
# https://spark.apache.org/docs/latest/ml-classification-regression.html
# https://scikit-learn.org/stable/modules/model_evaluation.html#regression-metrics
# https://scikit-learn.org/stable/modules/generated/sklearn.metrics.PredictionErrorDisplay.html
# https://matplotlib.org/stable/users/explain/figure/backends.html
# https://docs.python.org/3/library/csv.html