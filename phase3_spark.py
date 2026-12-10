import os, time

from statistics import mean, pstdev

from pathlib import Path

from pyspark import StorageLevel
from pyspark.sql import SparkSession, functions as F
from pyspark.ml import PipelineModel
from pyspark.ml.evaluation import MulticlassClassificationEvaluator
from pyspark.ml.classification import (OneVsRest, LogisticRegression, DecisionTreeClassifier, RandomForestClassifier,
                                       GBTClassifier, MultilayerPerceptronClassifier)
from pyspark.ml.tuning import ParamGridBuilder

from phase3_helpers import (
    add_stratified_folds,
    audit_classification_data,
    audit_stratified_folds,
    audit_transformed_split,
    build_preprocessing_pipeline,
    classification_metrics,
    evaluate_classifier,
    fit_classification_preprocessing,
    fold_col,
    high_severity_metrics,
    lbl_map,
    plot_classifier_evaluation,
    prepare_fixed_classification_features,
    select_classifier,
    show_summary_table,
    splits,
    tune_classifier,
    validate_classification_audit,
    write_classification_csv,
    write_tuning_csv
)

#====================================================================
# SETUP AND PREPROCESSING
#====================================================================

spark = SparkSession.builder.appName("phase3").getOrCreate()

project_root = Path("/scratch") / os.environ["USER"] / "cs5644_project"
job_id = os.environ.get("SLURM_JOB_ID") or spark.sparkContext.applicationId

out_dir = project_root / "results" / "phase3_classification" / job_id
out_dir.mkdir(parents=True, exist_ok=True)

num_folds = 5
seed = 5644

print("Results directory:", out_dir)

retained_dataset_path = project_root / "dataset" / "phase1_deduplicated" / "9107102" / "retained"
want_rows = 7_584_511

df = spark.read.parquet(str(retained_dataset_path))
row_cnt = df.count()

if row_cnt != want_rows:
    raise ValueError(
        f"Expected {want_rows:,} retained records at "
        f"{retained_dataset_path}, found {row_cnt:,}."
    )

print("Phase III input:", retained_dataset_path)
print("Retained rows:", f"{row_cnt:,}")

fixed_df = prepare_fixed_classification_features(df).persist(
    StorageLevel.MEMORY_AND_DISK
)

input_audit = audit_classification_data(fixed_df)

audit_rows = [
    {"check": name, "count": count}
    for name, count in input_audit["totals"].items()
]

split_count_rows = [
    {"split": name, "rows": count}
    for name, count in input_audit["split_counts"].items()
]

write_classification_csv("input_audit.csv", audit_rows, out_dir)
write_classification_csv("split_counts.csv", split_count_rows, out_dir)
write_classification_csv("year_counts.csv", input_audit["year_counts"], out_dir)

validate_classification_audit(input_audit)

label_rows = [
    {"severity": severity, "model_label": label}
    for severity, label in lbl_map.items()
]

write_classification_csv("severity_label_mapping.csv", label_rows, out_dir)

class_rows = []

for row in input_audit["class_counts"]:
    split_name = row["Dataset_Split"]
    model_label = int(row["label"])
    count = row["count"]
    split_total = input_audit["split_counts"][split_name]

    class_rows.append({
        "split": split_name,
        "severity": model_label + 1,
        "model_label": model_label,
        "rows": count,
        "percent_of_split": 100 * count / split_total
    })

write_classification_csv("class_counts_by_split.csv", class_rows, out_dir)

print("\nCLASS COUNTS BY SPLIT")

for row in class_rows:
    print(
        f"{row['split']:<10}  Severity {row['severity']}  "
        f"{row['rows']:>10,} rows  ({row['percent_of_split']:.2f}%)"
    )

splits_frames = {
    name: fixed_df.filter(F.col("Dataset_Split") == name)
    for name in splits
}

train_data = add_stratified_folds(
    splits_frames["train"],
    num_folds=num_folds,
    seed=seed
).persist(StorageLevel.MEMORY_AND_DISK)

splits_frames["train"] = train_data
val_data = splits_frames["validation"]
test_data = splits_frames["test"]

fold_audit = audit_stratified_folds(train_data, num_folds)

fold_data = [
    {
        "severity": int(row["label"]) + 1,
        "model_label": int(row["label"]),
        "fold": row[fold_col],
        "rows": row["count"]
    }
    for row in fold_audit
]

write_classification_csv("stratified_training_folds.csv", fold_data, out_dir)

prep_model, prep_audit = fit_classification_preprocessing(train_data)

out = {
    name: prep_model.transform(frame)
    for name, frame in splits_frames.items()
}

train_df = out["train"]
val_df = out["validation"]
test_df = out["test"]

split_rep = {
    name: audit_transformed_split(frame, prep_audit)
    for name, frame in out.items()
}

med_rows = [
    {"predictor": name, "training_median": median}
    for name, median in prep_audit["medians"].items()
]

feat_rows = [
    {
        "position": position,
        "feature": name,
        "training_std": prep_audit["scaled_feature_std"][position]
    }
    for position, name in enumerate(prep_audit["feature_names"])
]

vec_rows = [
    {
        "split": name,
        "feature_count": report["feature_count"],
        "finite_scaled_features": report["finite_scaled_features"]
    }
    for name, report in split_rep.items()
]

unk_rows = [
    {"split": name, "predictor": predictor, "unseen_rows": count}
    for name, report in split_rep.items()
    for predictor, count in report["unseen_category_rows"].items()
]

write_classification_csv("training_weather_medians.csv", med_rows, out_dir)
write_classification_csv("feature_vector_positions.csv", feat_rows, out_dir)
write_classification_csv("transformed_split_audit.csv", vec_rows, out_dir)
write_classification_csv("unseen_category_counts.csv", unk_rows, out_dir)

print("\nPHASE III PREPROCESSING SUMMARY")
print(f"Predictors per feature vector: {prep_audit['feature_count']}")
print(f"Stratified training folds: {num_folds}")
print(f"Preprocessing reports: {out_dir}")

#====================================================================
# ONE-VS-REST CLASSIFIERS
#====================================================================

fitted_models = {}
clf_reports = {}

#--------------------------------------------------------------------
# Multinomial Logistic Regressor
#--------------------------------------------------------------------

clf_lr = LogisticRegression(
    featuresCol="Scaled_Features",
    labelCol="label",
    family="binomial",
    standardization=False,
    maxIter=100
)

ovr_lr = OneVsRest(
    classifier=clf_lr,
    featuresCol="Scaled_Features",
    labelCol="label",
    predictionCol="prediction",
    parallelism=1
)

grid_lr = (
    ParamGridBuilder()
    .addGrid(clf_lr.regParam, [0.001, 0.01, 0.1])
    .addGrid(clf_lr.elasticNetParam, [0.0, 1.0])
    .build()
)

print(f"\nTuning logistic regression: {len(grid_lr)} candidates x {num_folds} folds", flush=True)

model_lr, report_lr = tune_classifier(
    train_df=train_data,
    name="logistic_regression",
    estimator=ovr_lr,
    param_map=grid_lr,
    folds=num_folds,
    rand_seed=seed
)

fitted_models["logistic_regression"] = model_lr
clf_reports["logistic_regression"] = report_lr

write_tuning_csv(report_lr, out_dir)

model_path = out_dir / "models" / "logistic_regression"
model_lr.write().overwrite().save(str(model_path))

print(f"• Best parameters: {report_lr['params']}")
print(f"• Mean CV weighted F1: {report_lr['cv_mean']:.4f}")
print(f"• CV standard deviation: {report_lr['cv_std']:.4f}")

#--------------------------------------------------------------------
# Decision Tree Classifier
#--------------------------------------------------------------------

clf_dt = DecisionTreeClassifier(
    featuresCol="Features",
    labelCol="label",
    seed=seed
)

ovr_dt = OneVsRest(
    classifier=clf_dt,
    featuresCol="Features",
    labelCol="label",
    predictionCol="prediction",
    parallelism=1
)

grid_dt = (
    ParamGridBuilder()
    .addGrid(clf_dt.maxDepth, [5, 10])
    .addGrid(clf_dt.minInstancesPerNode, [100, 1000])
    .addGrid(clf_dt.impurity, ["gini", "entropy"])
    .addGrid(clf_dt.maxBins, [32, 64])
    .build()
)

print(f"\nTuning decision tree: {len(grid_dt)} candidates x {num_folds} folds", flush=True)

model_dt, report_dt = tune_classifier(
    train_df=train_data,
    name="decision_tree",
    estimator=ovr_dt,
    param_map=grid_dt,
    folds=num_folds,
    rand_seed=seed
)

bin_models = model_dt.stages[-1].models
rows = []

for sev, lbl in lbl_map.items():
    tree = bin_models[lbl]
    rows.append({
        "severity": sev,
        "model_label": lbl,
        "depth": tree.depth,
        "num_nodes": tree.numNodes
    })

best = report_dt["params"]

report_dt["binary_trees"] = rows
report_dt["multiclass_strategy"] = "one-vs-rest"
report_dt["pruning_statement"] = (
    f"Cross-validation selected maxDepth={best['maxDepth']} and "
    f"minInstancesPerNode={best['minInstancesPerNode']}. "
)

fitted_models["decision_tree"] = model_dt
clf_reports["decision_tree"] = report_dt

write_tuning_csv(report_dt, out_dir)

write_classification_csv(
    "decision_tree_structure.csv",
    rows,
    out_dir
)

dt_model_path = out_dir / "models" / "decision_tree"
model_dt.write().overwrite().save(str(dt_model_path))

print(f"• Best parameters: {report_dt['params']}")
print(f"• Mean CV weighted F1: {report_dt['cv_mean']:.4f}")
print(f"• CV standard deviation: {report_dt['cv_std']:.4f}")

print("\nFITTED DECISION TREES")

for r in rows:
    print(
        f"• Severity {r['severity']} vs. rest: "
        f"depth={r['depth']}, nodes={r['num_nodes']:,}"
    )

#--------------------------------------------------------------------
# Random Forest Classifier
#--------------------------------------------------------------------

clf_forest = RandomForestClassifier(
    featuresCol="Features",
    labelCol="label",
    seed=seed,
    bootstrap=True,
    featureSubsetStrategy="sqrt",
    minInstancesPerNode=100,
    maxBins=32
)

ovr_forest = OneVsRest(
    classifier=clf_forest,
    featuresCol="Features",
    labelCol="label",
    predictionCol="prediction",
    parallelism=1
)

grid_forest = ParamGridBuilder() \
    .addGrid(clf_forest.numTrees, [50, 100]) \
    .addGrid(clf_forest.maxDepth, [5, 10]) \
    .build()

print(
    f"\nTuning random forest: {len(grid_forest)} candidates x {num_folds} folds",
    flush=True
)

model_forest, report_forest = tune_classifier(
    train_df=train_data,
    name="random_forest",
    estimator=ovr_forest,
    param_map=grid_forest,
    folds=num_folds,
    rand_seed=seed
)

report_forest["multiclass_strategy"] = "one-vs-rest"

fitted_models["random_forest"] = model_forest
clf_reports["random_forest"] = report_forest

write_tuning_csv(report_forest, out_dir)

forest_model_path = out_dir / "models" / "random_forest"
model_forest.write().overwrite().save(str(forest_model_path))

print(f"• Best parameters: {report_forest['params']}")
print(f"• Mean CV weighted F1: {report_forest['cv_mean']:.4f}")
print(f"• CV standard deviation: {report_forest['cv_std']:.4f}")

#--------------------------------------------------------------------
# Gradient-Boosted Tree Classifier
#--------------------------------------------------------------------

clf_gbt = GBTClassifier(
    featuresCol="Features",
    labelCol="label",
    seed=seed,
    stepSize=0.1,
    minInstancesPerNode=100,
    maxBins=32
)

ovr_gbt = OneVsRest(
    classifier=clf_gbt,
    featuresCol="Features",
    labelCol="label",
    predictionCol="prediction",
    parallelism=1
)

grid_gbt = (
    ParamGridBuilder()
    .addGrid(clf_gbt.maxDepth, [3, 5])
    .addGrid(clf_gbt.maxIter, [20, 50])
    .build()
)

print(f"\nTuning gradient-boosted trees: {len(grid_gbt)} candidates x {num_folds} folds", flush=True)

model_gbt, report_gbt = tune_classifier(
    train_df=train_data,
    name="gbtree",
    estimator=ovr_gbt,
    param_map=grid_gbt,
    folds=num_folds,
    rand_seed=seed
)

report_gbt["multiclass_strategy"] = "one-vs-rest"

fitted_models["gbtree"] = model_gbt
clf_reports["gbtree"] = report_gbt

write_tuning_csv(report_gbt, out_dir)

model_path = out_dir / "models" / "gbtree"
model_gbt.write().overwrite().save(str(model_path))

print(f"• Best parameters: {report_gbt['params']}")
print(f"• Mean CV weighted F1: {report_gbt['cv_mean']:.4f}")
print(f"• CV standard deviation: {report_gbt['cv_std']:.4f}")

#--------------------------------------------------------------------
# Multilayer Perceptron
#--------------------------------------------------------------------

clf_mlp = MultilayerPerceptronClassifier(
    featuresCol="Scaled_Features",
    labelCol="label",
    predictionCol="prediction",
    solver="l-bfgs",
    blockSize=128,
    seed=seed
)

ovr_mlp = OneVsRest(
    classifier=clf_mlp,
    featuresCol="Scaled_Features",
    labelCol="label",
    predictionCol="prediction",
    parallelism=1
)

eval_mlp = MulticlassClassificationEvaluator(
    labelCol="label",
    predictionCol="prediction",
    metricName="f1"
)

cand_list = [
    {
        "params": {"hidden_layers": hidden_layers, "maxIter": max_iter},
        "fold_scores": []
    }
    for hidden_layers in ([32], [64, 32])
    for max_iter in (50, 100)
]

print(
    f"\nTuning multilayer perceptron: {len(cand_list)} candidates "
    f"x {num_folds} folds",
    flush=True
)

mlp_started = time.time()

for fold in range(num_folds):
    fold_train = train_data.filter(F.col(fold_col) != fold)
    fold_validation = train_data.filter(F.col(fold_col) == fold)

    preproc = build_preprocessing_pipeline().fit(fold_train)

    training = (
        preproc.transform(fold_train)
        .select("Scaled_Features", "label")
        .cache()
    )

    validation = (
        preproc.transform(fold_validation)
        .select("Scaled_Features", "label")
        .cache()
    )

    inp_width = training.schema["Scaled_Features"].metadata["ml_attr"]["num_attrs"]

    for cand in cand_list:
        params = cand["params"]
        layers = [inp_width, *params["hidden_layers"], 2]

        clf_mlp.setLayers(layers)
        clf_mlp.setMaxIter(params["maxIter"])

        fold_mod = ovr_mlp.fit(training)
        preds = fold_mod.transform(validation)

        sc = eval_mlp.evaluate(preds)
        cand["fold_scores"].append(sc)

    training.unpersist()
    validation.unpersist()

for cand in cand_list:
    scores = cand["fold_scores"]
    cand["mean_weighted_f1"] = mean(scores)
    cand["std_weighted_f1"] = pstdev(scores)

avg_scores = [cand["mean_weighted_f1"] for cand in cand_list]
best_idx = avg_scores.index(max(avg_scores))

best_cand = cand_list[best_idx]
best_par = best_cand["params"]

inp_width = prep_audit["feature_count"]
final_layers = [inp_width, *best_par["hidden_layers"], 2]

clf_mlp.setLayers(final_layers)
clf_mlp.setMaxIter(best_par["maxIter"])

final_ovr = ovr_mlp.fit(train_df)
final_pipe = PipelineModel(stages=[*prep_model.stages, final_ovr])

time_spent = time.time() - mlp_started

net_rows = []

for severity, model_label in lbl_map.items():
    net = final_ovr.models[model_label]
    net_rows.append({
        "severity": severity,
        "model_label": model_label,
        "layers": list(net.getLayers())
    })

mlp_rep = {
    "model": "mlp",
    "params": best_par,
    "num_folds": num_folds,
    "cv_metric": "weighted_f1",
    "cv_mean": best_cand["mean_weighted_f1"],
    "cv_std": best_cand["std_weighted_f1"],
    "tuning_and_refit_seconds": time_spent,
    "best_index": best_idx,
    "candidates": cand_list,
    "multiclass_strategy": "one-vs-rest",
    "layers": net_rows[0]["layers"],
    "binary_networks": net_rows
}

fitted_models["mlp"] = final_pipe
clf_reports["mlp"] = mlp_rep

write_tuning_csv(mlp_rep, out_dir)
write_classification_csv("mlp_network_structure.csv", net_rows, out_dir)

mlp_model_path = out_dir / "models" / "mlp"
final_pipe.write().overwrite().save(str(mlp_model_path))

print(f"• Best parameters: {mlp_rep['params']}")
print(f"• Mean CV weighted F1: {mlp_rep['cv_mean']:.4f}")
print(f"• CV standard deviation: {mlp_rep['cv_std']:.4f}")
print(f"• Fitted network layers: {mlp_rep['layers']}")

#====================================================================
# CLASSIFIER EVALUATION
#====================================================================

#--------------------------------------------------------------------
# Training & Validation Performance
#--------------------------------------------------------------------

splits_map = {"train": train_data, "validation": val_data}

fig_path = out_dir / "figures"
out_plots = {}
stats_list = []

for name, model in fitted_models.items():
    report = clf_reports[name]

    for split, df in splits_map.items():
        print(f"\nEvaluating {name} on {split}", flush=True)

        scores = evaluate_classifier(model, df)
        report[split] = scores

        stats_list.append({
            "model": name,
            "split": split,
            "rows": scores["rows"],
            "accuracy": scores["accuracy"],
            "macro_precision": scores["macro_precision"],
            "macro_recall": scores["macro_recall"],
            "macro_specificity": scores["macro_specificity"],
            "macro_f1": scores["macro_f1"],
            "weighted_f1": scores["weighted_f1"],
            "macro_auc": scores["roc"]["macro_auc"],
            "high_severity_recall": scores["high_severity"]["recall"]
        })

        print(
            f"• Rows: {scores['rows']:,}\n"
            f"• Accuracy: {scores['accuracy']:.4f}\n"
            f"• Macro F1: {scores['macro_f1']:.4f}\n"
            f"• Weighted F1: {scores['weighted_f1']:.4f}"
        )

    out_plots[name] = {
        "train": plot_classifier_evaluation(
            report["train"], name, "train", fig_path
        )
    }

write_classification_csv(
    "training_validation_performance.csv",
    stats_list,
    out_dir
)

#--------------------------------------------------------------------
# Classifier Selection
#--------------------------------------------------------------------

best_clf = select_classifier(clf_reports)
best_val = clf_reports[best_clf]["validation"]

train_rows = [row for row in class_rows if row["split"] == "train"]

majority = min(
    train_rows,
    key=lambda row: (-row["rows"], row["model_label"])
)

maj_label = majority["model_label"]
maj_sev = majority["severity"]

base_preds = val_data.withColumn(
    "prediction",
    F.lit(float(maj_label))
)

base_val = classification_metrics(base_preds)
base_val["high_severity"] = high_severity_metrics(base_val)

rows_to_save = []

for model_name, report in clf_reports.items():
    validation = report["validation"]
    severe = validation["high_severity"]

    rows_to_save.append({
        "model": model_name,
        "selected": model_name == best_clf,
        "validation_macro_f1": validation["macro_f1"],
        "high_severity_recall": severe["recall"],
        "missed_high_severity_cases": severe["fn"],
        "false_high_severity_alarms": severe["fp"],
        "baseline_macro_f1": base_val["macro_f1"],
        "macro_f1_minus_baseline": (validation["macro_f1"] - base_val["macro_f1"])
    })

write_classification_csv("classifier_selection.csv", rows_to_save, out_dir)

print("\nCLASSIFIER SELECTION")
print(f"• Selected classifier: {best_clf}")
print(f"• Validation macro F1: {best_val['macro_f1']:.4f}")
print(f"• High-severity recall: {best_val['high_severity']['recall']:.4f}")
print(f"• Training-majority baseline: Severity {maj_sev}")
print(f"• Baseline validation macro F1: {base_val['macro_f1']:.4f}")

#--------------------------------------------------------------------
# Test Performance
#--------------------------------------------------------------------

model = fitted_models[best_clf]
best_test = evaluate_classifier(model, test_data)

report_dict = clf_reports.copy()
report_dict[best_clf]["test"] = best_test

figs = out_plots.copy()
figs[best_clf]["test"] = plot_classifier_evaluation(best_test, best_clf, "test", fig_path)

base_preds = test_data.withColumn(
    "prediction", F.lit(float(maj_label))
)
base_metrics = classification_metrics(base_preds)
base_metrics["high_severity"] = high_severity_metrics(base_metrics)

final_results = [
    (best_clf, best_test),
    ("training_majority_baseline", base_metrics)
]

out_rows = []

for name, metrics in final_results:
    severe = metrics["high_severity"]

    out_rows.append({
        "model": name,
        "split": "test",
        "rows": metrics["rows"],
        "accuracy": metrics["accuracy"],
        "macro_precision": metrics["macro_precision"],
        "macro_recall": metrics["macro_recall"],
        "macro_specificity": metrics["macro_specificity"],
        "macro_f1": metrics["macro_f1"],
        "weighted_f1": metrics["weighted_f1"],
        "macro_auc": metrics.get("roc", {}).get("macro_auc"),
        "high_severity_recall": severe["recall"],
        "missed_high_severity_cases": severe["fn"],
        "false_high_severity_alarms": severe["fp"]
    })

write_classification_csv("test_performance.csv", out_rows, out_dir)

print("\nTEST PERFORMANCE")
print(f"• Selected classifier: {best_clf}")
print(f"• Test rows = {best_test['rows']:,}")
print(f"• Test accuracy = {best_test['accuracy']:.4f}")
print(f"• Test macro F1 = {best_test['macro_f1']:.4f}")
print(f"• Baseline macro F1 (Severity {maj_sev}) = {base_metrics['macro_f1']:.4f}")
print(f"• Test high-severity recall = {best_test['high_severity']['recall']:.4f}")

#--------------------------------------------------------------------
# Confusion Matrices
#--------------------------------------------------------------------

out_rows = []

for name, rpt in clf_reports.items():
    for splt in splits:
        if splt not in rpt:
            continue

        mtrcs = rpt[splt]
        levels = mtrcs["matrix_order"]
        mtx = mtrcs["confusion_matrix"]

        hdrs = ["Actual severity"] + [f"Predicted {lvl}" for lvl in levels]
        tbl_rows = []

        for actual, cnts in zip(levels, mtx):
            tbl_rows.append((actual, *cnts))

            csv_row = {"model": name, "split": splt, "actual_severity": actual}
            for pred, n in zip(levels, cnts):
                csv_row[f"predicted_{pred}"] = n

            out_rows.append(csv_row)

        show_summary_table(
            spark,
            f"{name.upper()} | {splt.upper()} CONFUSION MATRIX",
            hdrs,
            tbl_rows
        )

write_classification_csv("confusion_matrices.csv", out_rows, out_dir)

#--------------------------------------------------------------------
# Per-Class Metrics
#--------------------------------------------------------------------

metrics_names = ("precision", "recall", "specificity", "f1", "auc")

pc_rows = []
display_data = []
roc_points = []

for model_name, report in clf_reports.items():
    for split_name in splits:
        if split_name not in report:
            continue

        metrics = report[split_name]

        for row in metrics["per_class"]:
            per_class_dict = {
                "model": model_name,
                "split": split_name,
                "severity": row["severity"],
                "support": row["support"]
            }

            for name in metrics_names:
                per_class_dict[name] = row[name]
            pc_rows.append(per_class_dict)

            formatted_values = []
            for name in metrics_names:
                val = row[name]
                formatted_values.append(f"{val:.4f}" if val is not None else "undefined")

            display_data.append((
                model_name, split_name, row["severity"], row["support"], *formatted_values
            ))

        for curve in metrics["roc"]["curves"]:
            points = zip(curve["fpr"], curve["tpr"])

            for idx, (fpr, tpr) in enumerate(points):
                roc_points.append({
                    "model": model_name,
                    "split": split_name,
                    "severity": curve["severity"],
                    "point_index": idx,
                    "false_positive_rate": fpr,
                    "true_positive_rate": tpr
                })

show_summary_table(
    spark,
    "PER-CLASS PERFORMANCE",
    ["Model", "Split", "Severity", "Support", "Precision", "Recall", "Specificity", "F1", "AUC"],
    display_data
)

write_classification_csv("per_class_metrics.csv", pc_rows, out_dir)

if roc_points:
    write_classification_csv("roc_curve_points.csv", roc_points, out_dir)

print(f"ROC figures saved to: {fig_path}")

cv_rows = []
cv_display_rows = []

for model_name, report in clf_reports.items():
    folds = report["num_folds"]
    mean = report["cv_mean"]
    std = report["cv_std"]

    cv_rows.append({
        "model": model_name,
        "folds": folds,
        "mean_weighted_f1": mean,
        "std_weighted_f1": std
    })

    cv_display_rows.append((
        model_name, folds, f"{mean:.4f}", f"{std:.4f}"
    ))

show_summary_table(
    spark,
    "STRATIFIED TRAINING-FOLD CROSS-VALIDATION",
    ["Model", "Folds", "Mean weighted F1", "Std weighted F1"],
    cv_display_rows
)

write_classification_csv("stratified_cv_summary.csv", cv_rows, out_dir)

#====================================================================
# CLASSIFIER COMPARISON AND RECOMMENDATION
#====================================================================

sorted_entries = sorted(
    rows_to_save,
    key=lambda r: (
        -r["validation_macro_f1"],
        -r["high_severity_recall"],
        r["model"]
    )
)

model_order = [r["model"] for r in sorted_entries]
model_order.append("training_majority_baseline")

reports = {
    **clf_reports,
    "training_majority_baseline": {
        "validation": base_val,
        "test": base_metrics
    }
}

phases = {
    "train": "2016-2020",
    "validation": "2021",
    "test": "2022-2023"
}

comp_rows = []

for model_name in model_order:
    report = reports[model_name]

    for split_name in splits:
        if split_name not in report:
            continue

        metrics = report[split_name]
        severe = metrics["high_severity"]

        comp_rows.append({
            "model": model_name,
            "winner": model_name == best_clf,
            "split": split_name,
            "period": phases[split_name],
            "rows": metrics["rows"],
            "accuracy": metrics["accuracy"],
            "macro_f1": metrics["macro_f1"],
            "weighted_f1": metrics["weighted_f1"],
            "macro_precision": metrics["macro_precision"],
            "macro_recall": metrics["macro_recall"],
            "macro_specificity": metrics["macro_specificity"],
            "macro_auc": metrics.get("roc", {}).get("macro_auc"),
            "high_severity_recall": severe["recall"],
            "missed_high_severity_cases": severe["fn"],
            "false_high_severity_alarms": severe["fp"]
        })

display_cols = [
    "model", "winner", "split", "period", "rows",
    "macro_f1", "weighted_f1", "macro_auc", "high_severity_recall"
]

score_cols = {
    "macro_f1", "weighted_f1", "macro_auc", "high_severity_recall"
}

formatted_rows = []

for row in comp_rows:
    vals = []

    for col in display_cols:
        val = row[col]

        if val is None:
            vals.append("N/A")
        elif col in score_cols:
            vals.append(f"{val:.4f}")
        else:
            vals.append(val)

    formatted_rows.append(vals)

show_summary_table(
    spark,
    "FINAL CLASSIFIER COMPARISON",
    display_cols,
    formatted_rows
)

val_gain = best_val["macro_f1"] - base_val["macro_f1"]
test_gain = best_test["macro_f1"] - base_metrics["macro_f1"]

print("\nCLASSIFIER RECOMMENDATION")
print(f"• Validation-selected classifier: {best_clf}")
print(f"• Validation macro F1: {best_val['macro_f1']:.4f}")
print(f"• Test macro F1: {best_test['macro_f1']:.4f}")
print(f"• Macro F1 difference vs. majority baseline on validation: {val_gain:+.4f}")
print(f"• Macro F1 difference vs. majority baseline on test: {test_gain:+.4f}")

if val_gain > 0:
    print(f"Recommended classifier for four-class severity prediction: {best_clf}.")
else:
    print("Validation macro F1 gives no improvement over the majority baseline.")

test_sev = best_test["high_severity"]

print(
    f"On test, {best_clf} missed {test_sev['fn']:,} high-severity cases "
    f"and raised {test_sev['fp']:,} false high-severity alarms."
)

comparison_path = write_classification_csv("final_classifier_comparison.csv", comp_rows, out_dir)
print("Final classifier comparison saved to:", comparison_path)

spark.stop()

#====================================================================
# SOURCES
#====================================================================
# https://spark.apache.org/docs/latest/sql-data-sources-parquet.html
# https://spark.apache.org/docs/latest/ml-pipeline.html
# https://spark.apache.org/docs/latest/api/python/reference/api/pyspark.ml.classification.OneVsRest.html
# https://spark.apache.org/docs/latest/api/python/reference/api/pyspark.ml.classification.LogisticRegression.html
# https://spark.apache.org/docs/latest/ml-classification-regression.html
# https://spark.apache.org/docs/latest/api/python/reference/api/pyspark.ml.classification.MultilayerPerceptronClassifier.html
# https://spark.apache.org/docs/latest/ml-tuning.html
# https://spark.apache.org/docs/latest/api/python/reference/api/pyspark.ml.evaluation.MulticlassClassificationEvaluator.html
# https://scikit-learn.org/stable/modules/generated/sklearn.metrics.f1_score.html
# https://scikit-learn.org/stable/modules/generated/sklearn.dummy.DummyClassifier.html
# https://scikit-learn.org/stable/modules/generated/sklearn.metrics.confusion_matrix.html
# https://scikit-learn.org/stable/auto_examples/model_selection/plot_roc.html