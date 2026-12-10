import math, csv, re, matplotlib, matplotlib.pyplot as plt, numpy as np
matplotlib.use("Agg")

from matplotlib.colors import LogNorm
from matplotlib.scale import SymmetricalLogTransform
from pyspark.ml.feature import Bucketizer

from pathlib import Path

from scipy.stats import f as f_dist, t as student_t

from pyspark import StorageLevel
from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.feature import (
    Imputer, OneHotEncoder, StandardScaler,
    StringIndexer, VectorAssembler, VectorSlicer
)
from pyspark.ml.regression import LinearRegression
from pyspark.ml.tuning import ParamGridBuilder
from pyspark.ml.functions import vector_to_array
from pyspark.ml.stat import Correlation, Summarizer
from pyspark.sql import functions as F
from pyspark.sql.types import StructType, StructField, StringType

weather_feat = [
    "Temperature(F)",
    "Wind_Chill(F)",
    "Humidity(%)",
    "Pressure(in)",
    "Visibility(mi)",
    "Wind_Speed(mph)",
    "Precipitation(in)"
]

road_feat = [
    "Amenity",
    "Bump",
    "Crossing",
    "Give_Way",
    "Junction",
    "No_Exit",
    "Railway",
    "Roundabout",
    "Station",
    "Stop",
    "Traffic_Calming",
    "Traffic_Signal"
]

binary_feat = road_feat + ["Weather_Windy_Reported", "Weather_Nearby_Reported"]

temp_feat = [
    name + suffix for name in ["Hour_Of_Day", "Day_Of_Week", "Month"]
    for suffix in ["_sin", "_cos"]
]

cat_feat = [
    "Weather_Condition_Broader",
    "Weather_Intensity",
    "Wind_Direction_Standardized",
    "Sunrise_Sunset"
]

weather_groups = {
    "Clear": ["Clear", "Fair"],
    "Cloudy": ["Partly Cloudy", "Scattered Clouds", "Mostly Cloudy", "Cloudy", "Overcast"],
    "Rain": ["Rain", "Drizzle", "Rain Shower", "Rain Showers", "Showers in the Vicinity"],
    "Snow": ["Snow", "Snow Grains", "Snow Shower", "Snow Showers"],
    "Blowing Snow": ["Blowing Snow", "Blowing Snow Nearby", "Drifting Snow", "Low Drifting Snow"],
    "Freezing Rain": ["Freezing Rain", "Freezing Drizzle"],
    "Sleet": ["Sleet", "Ice Pellets"],
    "Wintry Mix": ["Wintry Mix", "Snow and Sleet", "Rain and Sleet"],
    "Thunder": ["Thunder", "T-Storm", "Thunderstorm", "Thunder in the Vicinity"],
    "Rain with Thunder": ["Rain with Thunder", "Thunderstorms and Rain"],
    "Snow with Thunder": ["Snow with Thunder", "Snow and Thunder", "Thunderstorms and Snow"],
    "Sleet with Thunder": ["Sleet and Thunder"],
    "Wintry Mix with Thunder": ["Thunder / Wintry Mix"],
    "Hail with Thunder": ["Thunder and Hail", "Thunderstorms with Small Hail"],
    "Fog": ["Fog", "Mist", "Patches of Fog", "Shallow Fog", "Partial Fog", "Freezing Fog"],
    "Drizzle with Fog": ["Drizzle and Fog"],
    "Haze": ["Haze"],
    "Smoke": ["Smoke"],
    "Dusty": ["Blowing Dust", "Widespread Dust", "Sand", "Blowing Sand", "Sand / Dust Whirlwinds", "Sand / Dust Whirls Nearby", "Dust Whirls", "Duststorm"],
    "Hail": ["Hail", "Small Hail"],
    "Squalls": ["Squalls"],
    "Funnel Cloud": ["Funnel Cloud"],
    "Tornado": ["Tornado"],
    "Volcanic Ash": ["Volcanic Ash"],
    "Unknown": ["Unknown", "N/A Precipitation"]
}

plot_configs = {
    "actual_vs_predicted": {
        "y_column": "actual",
        "title": "Actual vs. Predicted Duration",
        "y_label": "Actual Duration (minutes)"
    },
    "residual_vs_predicted": {
        "y_column": "residual",
        "title": "Residual vs. Predicted Duration",
        "y_label": "Residual: Actual − Predicted (minutes)"
    }
}

split_labels = {
    "train": "Training (2016-2020)",
    "test": "Test (2022–2023)"
}

def add_fixed_features(tbl):
    needed_cols = weather_feat + road_feat + ["Start_Time", "Wind_Direction", "Weather_Condition", "Sunrise_Sunset"]
    missing = sorted(set(needed_cols) - set(tbl.columns))

    if missing:
        raise ValueError("The following columns are missing:", missing)

    time_col = F.expr("try_cast(Start_Time as TIMESTAMP_NTZ)")

    tbl = tbl.withColumns({
        "Accident_Year": F.year(time_col),
        "Hour_Of_Day": F.hour(time_col),
        "Day_Of_Week": F.date_format(time_col, "EEEE"),
        "Month": F.date_format(time_col, "MMMM"),
    })

    cyclic_feats = [
        ("Hour_Of_Day", F.hour(time_col), 24),
        ("Day_Of_Week", F.dayofweek(time_col) - 1, 7),
        ("Month", F.month(time_col) - 1, 12)
    ]

    cyc_dict = {}
    for name, position, period in cyclic_feats:
        angle = 2 * math.pi * position / period
        cyc_dict[name + "_sin"] = F.round(F.sin(angle), 4)
        cyc_dict[name + "_cos"] = F.round(F.cos(angle), 4)

    tbl = tbl.withColumns(cyc_dict)

    wind = F.upper(F.trim(F.col("Wind_Direction")))
    wind_st = (
        F.when(wind.isNull() | wind.isin("", "UNKNOWN"), "Unknown"
               ).when(wind == "NORTH", "N"
               ).when(wind == "SOUTH", "S"
               ).when(wind == "EAST", "E"
               ).when(wind == "WEST", "W"
               ).when(wind.isin("VAR", "VARIABLE"), "Variable"
               ).when(wind == "CALM", "Calm"
               ).otherwise(wind)
    )

    weather = F.lower(F.trim(F.regexp_replace(
        F.coalesce(F.col("Weather_Condition"), F.lit("")), r"\s+", " "
    )))

    weather_clean = F.regexp_replace(weather, r"\s*/\s*windy$", "")
    weather_clean = F.regexp_replace(weather_clean, r"^(light|heavy)\s+", "")

    mapping_entries = []
    for broader, originals in weather_groups.items():
        for original in originals:
            mapping_entries.extend([F.lit(original.lower()), F.lit(broader)])

    tbl = tbl.withColumns({
        "Wind_Direction_Standardized": wind_st,
        "Sunrise_Sunset": F.coalesce(F.col("Sunrise_Sunset"), F.lit("Unknown")),
        "Weather_Condition_Broader": F.when(weather == "", "Unknown").otherwise(
            F.coalesce(F.element_at(F.create_map(*mapping_entries), weather_clean), F.lit("Unmapped"))
        ),
        "Weather_Intensity": F.when(weather.rlike(r"^light\s+"), "Light")
        .when(weather.rlike(r"^heavy\s+"), "Heavy").otherwise("Not specified"),
        "Weather_Windy_Reported": weather.rlike(r"/\s*windy$").cast("int"),
        "Weather_Nearby_Reported": weather.rlike(r"\bnearby\b|\bin the vicinity\b").cast("int"),
    })

    tbl = tbl.withColumns({
        name: F.col(name).cast("double")
        for name in weather_feat
    })

    tbl = tbl.withColumns({
        name: F.col(name).cast("boolean").cast("int")
        for name in road_feat
    })

    return tbl

def assign_cv_folds(train_data, num_folds, seed):
    if num_folds < 2:
        raise ValueError("Cross-validation requires at least two folds.")

    if train_data.filter(F.col("ID").isNull()).limit(1).count() > 0:
        raise ValueError("CV folds cannot be assigned because a training record has a missing ID.")

    fold_col = F.pmod(F.xxhash64("ID", F.lit(seed)), F.lit(num_folds)).cast("int")
    folded = train_data.withColumn("_cv_fold", fold_col)

    fold_counts = {}
    for row in folded.groupBy("_cv_fold").count().collect():
        fold_counts[row["_cv_fold"]] = row["count"]

    missing_folds = sorted(set(range(num_folds)) - set(fold_counts))
    if missing_folds:
        raise ValueError("The following CV folds have no training records:", missing_folds)

    return folded, fold_counts

def audit_duration_labels(splits):
    audit_info = {}

    for split_name, subset in splits.items():
        required_cols = {"Incident_Duration", "label"}
        missing = required_cols.difference(subset.columns)
        if missing:
            raise ValueError(split_name + " is missing columns: " + sorted(missing))

        duration = F.col("Incident_Duration")
        label = F.col("label")
        finite_label = label.isNotNull() & ~F.isnan(label) & (F.abs(label) != float("inf"))

        validation_rules = {
            "missing": duration.isNull(),
            "nonnumeric": duration.isNotNull() & label.isNull(),
            "nan": F.isnan(label),
            "infinite": F.abs(label) == float("inf"),
            "negative": finite_label & (label < 0),
            "zero": finite_label & (label == 0)
        }

        stats = subset.agg(
            F.count("*").alias("rows"),
            *[
                F.count(F.when(condition, 1)).alias(name)
                for name, condition in validation_rules.items()
            ]
        ).first()

        audit_info[split_name] = stats.asDict()

    return audit_info

def check_regularized_fit(mdl, model_name, pred_names):
    coeffs = [float(value) for value in mdl.coefficients]
    intercept = float(mdl.intercept)

    if len(coeffs) != len(pred_names):
        raise ValueError(f"{model_name} returned {len(coeffs)} slopes for {len(pred_names)} predictor names.")

    for name, slope in zip(pred_names, coeffs):
        if not math.isfinite(slope):
            raise ValueError(f"{model_name} returned a nonfinite slope for {name}.")

    if not math.isfinite(intercept):
        raise ValueError(f"{model_name} returned a nonfinite intercept.")

    iters = int(mdl.summary.totalIterations)
    if iters >= mdl.getMaxIter():
        raise ValueError(
            f"{model_name} reached the iteration limit of {mdl.getMaxIter()} at regParam={mdl.getRegParam():g}.")

    return coeffs, intercept, iters

def check_training_matrix(tbl, feature_col, pred_names):
    train_mat = tbl.select(feature_col).persist(StorageLevel.MEMORY_AND_DISK)

    vec = F.col(feature_col)
    bad_val = F.exists(
        vector_to_array(vec),
        lambda value: value.isNull() | F.isnan(value) | (F.abs(value) == float("inf"))
    )
    bad_row = F.when(vec.isNull(), True).otherwise(bad_val)
    bad_rows = train_mat.filter(bad_row).count()

    if bad_rows > 0:
        raise ValueError(
            feature_col, "contains invalid predictor values in", bad_rows, "training rows."
        )

    stats = train_mat.select(
        Summarizer.metrics("count", "variance", "min", "max").summary(vec).alias("predictor_stats")
    ).first()["predictor_stats"]

    training_rows = int(stats["count"])
    mins = stats["min"].toArray()
    maxs = stats["max"].toArray()
    variances = stats["variance"].toArray()
    pred_count = len(pred_names)

    if len(mins) != pred_count:
        raise ValueError(feature_col, "has", len(mins), "entries but", pred_count, "predictor names.")

    for values in (mins, maxs, variances):
        if not np.isfinite(values).all():
            raise ValueError("The training predictor summaries contain infinite values.")

    const_indices = np.flatnonzero(mins == maxs)
    var_indices = np.flatnonzero(mins != maxs)
    const_preds = [pred_names[i] for i in const_indices]

    if np.any(variances[var_indices] <= 0):
        raise ValueError("A varying predictor has zero or negative training variance.")

    rank = 0
    if len(var_indices) > 0:
        corr_matrix = Correlation.corr(train_mat, feature_col, "pearson").first()[0]
        var_corr = corr_matrix.toArray()[np.ix_(var_indices, var_indices)]

        if not np.isfinite(var_corr).all():
            raise ValueError("A correlation between varying predictors is undefined.")

        svds = np.linalg.svd(var_corr, compute_uv=False)
        tol = svds[0] * len(var_indices) * np.finfo(float).eps
        rank = int(np.count_nonzero(svds > tol))

    design_rank = rank + 1
    exp_rank = pred_count + 1
    res_df = training_rows - design_rank

    train_mat.unpersist()

    return {
        "training_rows": training_rows,
        "pred_count": pred_count,
        "constant_preds": const_preds,
        "design_rank": design_rank,
        "exp_design_rank": exp_rank,
        "residual_df": res_df,
        "ready_for_ols": design_rank == exp_rank and res_df > 0
    }

def combined_plot_points(training_predictions, test_predictions):
    train = plot_points(training_predictions).withColumn("split", F.lit("train"))
    test = plot_points(test_predictions).withColumn("split", F.lit("test"))

    return train.unionByName(test)

def compare_slopes_with_ols(ols_model, regularized_model):
    ols_coefs = ols_model.coefficients
    reg_coefs = regularized_model.coefficients

    if len(ols_coefs) != len(reg_coefs):
        raise ValueError("OLS and the regularized model have different predictor counts.")

    smaller_nonzero = 0
    newly_zero = 0

    for o_val, r_val in zip(ols_coefs, reg_coefs):
        original = abs(float(o_val))
        fitted = abs(float(r_val))

        if fitted == 0.0 and original != 0.0:
            newly_zero += 1
        elif 0.0 < fitted < original and not math.isclose(
            fitted, original, rel_tol=1e-9, abs_tol=1e-12
        ):
            smaller_nonzero += 1

    return {
        "smaller_nonzero_slopes": smaller_nonzero,
        "newly_zero_slopes": newly_zero,
    }

def compute_regression_metrics(predictions, predictor_count, include_adjusted_r2=False):
    observed = F.col("label")
    predicted = F.col("prediction")
    residual = observed - predicted

    invalid_value = (
        observed.isNull() | predicted.isNull()
        | F.isnan(observed) | F.isnan(predicted)
        | (F.abs(observed) == float("inf"))
        | (F.abs(predicted) == float("inf"))
    )

    error_stats = predictions.agg(
        F.count("*").alias("rows"),
        F.count(F.when(invalid_value, 1)).alias("invalid_rows"),
        F.avg(residual * residual).alias("mse"),
        F.avg(F.abs(residual)).alias("mae"),
        F.var_pop(observed).alias("duration_variance")
    ).first()

    row_count = error_stats["rows"]
    if row_count == 0:
        raise ValueError("Regression evaluation requires at least one row.")

    invalid_rows = error_stats["invalid_rows"]
    if invalid_rows > 0:
        raise ValueError(str(invalid_rows) + "rows have a missing or infinite label or prediction.")

    mse = error_stats["mse"]
    mae = error_stats["mae"]
    duration_variance = error_stats["duration_variance"]

    for value in (mse, mae, duration_variance):
        if value is None or not math.isfinite(value):
            raise ValueError("The prediction errors or duration variance are infinite.")

    r2 = None
    if duration_variance > 0:
        r2 = 1.0 - mse / duration_variance

    adjusted_r2 = None
    residual_df = row_count - predictor_count - 1
    if include_adjusted_r2 and r2 is not None and residual_df > 0:
        adjusted_r2 = 1.0 - (1.0 - r2) * (row_count - 1) / residual_df

    return {
        "rows": row_count,
        "predictors": predictor_count,
        "r2": r2,
        "adjusted_r2": adjusted_r2,
        "mse": mse,
        "rmse": math.sqrt(mse),
        "mae": mae
    }

def evaluate_tree_splits(model,
                         model_name,
                         fit_train,
                         fit_validation,
                         reference_records,
                         target_audit):
    predictions_by_split = {}
    metric_rows = []

    for split_name, data in [("train", fit_train), ("validation", fit_validation)]:
        predictions = model.transform(data).select("ID", "label", "prediction")
        metrics = compute_regression_metrics(
            predictions,
            predictor_count=model.numFeatures,
            include_adjusted_r2=False
        )

        if metrics["rows"] != target_audit[split_name]["rows"]:
            raise ValueError(f"{model_name} row count changed on {split_name}.")

        scored_records = predictions.select("ID", "label")
        if reference_records[split_name].exceptAll(scored_records).take(1):
            raise ValueError(f"{model_name} IDs or labels differ on {split_name}.")

        predictions_by_split[split_name] = predictions
        metric_rows.append({"model": model_name, "split": split_name, **metrics})

    return predictions_by_split, metric_rows

def fit_training_preprocessing(train_df):
    valid_counts = train_df.agg(*[
        F.count(F.when(F.col(name).isNotNull() & ~F.isnan(name), 1)).alias(name)
        for name in weather_feat
    ]).first().asDict()

    missing_values = []
    for name, count in valid_counts.items():
        if count == 0:
            missing_values.append(name)

    if missing_values:
        raise ValueError("The following training values for median imputation are missing:", missing_values)

    imputed_cols = [name + "_Imputed" for name in weather_feat]
    indexed_cols = [name + "_Indexed" for name in cat_feat]
    encoded_cols = [name + "_Encoded_Ref" for name in cat_feat]

    imputer = Imputer(
        inputCols=weather_feat,
        outputCols=imputed_cols,
        strategy="median"
    )

    indexer = StringIndexer(
        inputCols=cat_feat,
        outputCols=indexed_cols,
        stringOrderType="frequencyAsc",
        handleInvalid="keep"
    )

    encoder = OneHotEncoder(
        inputCols=indexed_cols,
        outputCols=encoded_cols,
        dropLast=True,
        handleInvalid="error",
    )

    pipeline = Pipeline(stages=[imputer, indexer, encoder])
    pipeline_model = pipeline.fit(train_df)

    labels = pipeline_model.stages[1].labelsArray
    slicers = []
    encoded_features = []
    refs = {}

    for name, known in zip(cat_feat, labels):
        refs[name] = {"labels": list(known), "reference": known[-1]}

        if len(known) > 1:
            output = name + "_Encoded"
            slicers.append(VectorSlicer(
                inputCol=name + "_Encoded_Ref",
                outputCol=output,
                indices=list(range(len(known) - 1))
            ))
            encoded_features.append(output)

    assembler = VectorAssembler(inputCols=imputed_cols, outputCol="Continuous_Features")
    prepared_train = assembler.transform(pipeline_model.transform(train_df))

    scaler = StandardScaler(
        inputCol="Continuous_Features",
        outputCol="Scaled_Features",
        withMean=True,
        withStd=True
    ).fit(prepared_train)

    features = imputed_cols + binary_feat + temp_feat + encoded_features

    model = PipelineModel(
        stages=list(pipeline_model.stages) + slicers + [
            assembler, scaler,
            VectorAssembler(inputCols=features, outputCol="Features", handleInvalid="error")
    ])

    audit = {
        "medians": pipeline_model.stages[0].surrogateDF.first().asDict(),
        "means": dict(zip(weather_feat, map(float, scaler.mean))),
        "std_devs": dict(zip(weather_feat, map(float, scaler.std))),
        "categories": refs,
        "feature_inputs": features
    }

    return model, audit

def format_regression_panel(axis,
                            kind,
                            view,
                            split,
                            settings,
                            inside,
                            total):
    cfg = settings["figures"][kind][view]
    x_lims = cfg["x_bounds"]
    y_lims = cfg["y_bounds"]

    if view == "full":
        thresh = settings["symlog_linthresh"]
        axis.set_xscale("symlog", base=10, linthresh=thresh, linscale=1)
        axis.set_yscale("symlog", base=10, linthresh=thresh, linscale=1)

    if kind == "actual_vs_predicted":
        axis.plot(x_lims, x_lims, "--", color="firebrick", linewidth=1)
        axis.set_aspect("equal", adjustable="box")
    else:
        axis.axhline(0, linestyle="--", color="firebrick", linewidth=1)

    axis.set(
        xlim=x_lims,
        ylim=y_lims,
        xlabel="Predicted duration (minutes)",
        ylabel=plot_configs[kind]["y_label"],
        title=(
            f"{split_labels[split]} | {view.capitalize()}\n"
            f"{inside:,} inside view, {total - inside:,} outside"
        )
    )

    axis.tick_params(labelsize=8)

def infer_ols_coefficients(ols_model, pred_names, alpha=0.05):
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1.")

    if not ols_model.getFitIntercept() or ols_model.getRegParam() != 0:
        raise ValueError("This function requires unregularized OLS with an intercept.")

    terms = [*pred_names, "Intercept"]
    est = [*map(float, ols_model.coefficients), float(ols_model.intercept)]

    summ = ols_model.summary
    std_err = summ.coefficientStandardErrors
    t_vals = summ.tValues
    res_df = summ.degreesOfFreedom

    if not (len(terms) == len(est) == len(std_err) == len(t_vals)):
        raise ValueError("The term names and training statistics have different lengths.")

    if res_df <= 0:
        raise ValueError("Coefficient tests require positive residual DOF.")

    crit_t = float(student_t.isf(alpha / 2, res_df))
    rows = []

    for name, estimate, se, t_stat in zip(terms, est, std_err, t_vals):
        valid_test = (math.isfinite(estimate) and math.isfinite(se) and se > 0 and math.isfinite(t_stat))
        p_val = ci_low = ci_up = None

        if valid_test:
            p_val = float(2 * student_t.sf(abs(t_stat), res_df))
            margin = crit_t * se
            ci_low = estimate - margin
            ci_up = estimate + margin

        rows.append({
            "term": name,
            "coefficient": estimate,
            "standard_error": se if math.isfinite(se) else None,
            "t_statistic": t_stat if math.isfinite(t_stat) else None,
            "p_value": p_val,
            "significant_at_alpha": p_val < alpha if valid_test else None,
            "ci_lower": ci_low,
            "ci_upper": ci_up
        })

    return rows

def named_decision_tree_rules(model, pred_names):
    if len(pred_names) != model.numFeatures:
        raise ValueError("The tree feature count differs from the predictor-name count.")

    return re.sub(
        r"\bfeature (\d+)\b",
        lambda match: pred_names[int(match.group(1))],
        model.toDebugString,
    )

def padded_bounds(low, high, view, linthresh):
    lims = np.array(
        [min(float(low), 0.0), max(float(high), 0.0)],
        dtype=float
    )

    if view == "full":
        transf = SymmetricalLogTransform(10, linthresh, 1.0)
        lims = transf.transform(lims)

    span_len = lims[1] - lims[0]
    pad_amt = 0.02 * span_len if span_len > 0 else 1.0
    lims = lims + np.array([-pad_amt, pad_amt])

    if view == "full":
        lims = transf.inverted().transform(lims)

    return [float(lims[0]), float(lims[1])]

def perform_ols_ftest(training_metrics, baseline_training_metrics, alpha):
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1.")

    n = training_metrics["rows"]
    p = training_metrics["predictors"]
    res_df = n - p - 1

    if n != baseline_training_metrics["rows"]:
        raise ValueError("OLS and baseline training row counts differ.")

    if baseline_training_metrics["predictors"] != 0:
        raise ValueError("The baseline must have zero-slope predictors.")

    if p < 1 or res_df <= 0:
        raise ValueError("The F-test requires positive numerator and denominator DOFs.")

    ols_sse = n * training_metrics["mse"]
    base_sse = n * baseline_training_metrics["mse"]

    if not all(math.isfinite(ss) and ss >= 0 for ss in (ols_sse, base_sse)):
        raise ValueError("Training sums of squared errors must be finite and non-negative.")

    tol = 1e-8 * max(base_sse, 1.0)
    if ols_sse > base_sse + tol:
        raise ValueError("OLS training SSE exceeds baseline SSE.")

    explained_ss = max(0.0, base_sse - ols_sse)
    res_var = ols_sse / res_df
    f_stat = p_val = None

    if base_sse == 0:
        status = "Training duration is constant."
    elif res_var == 0:
        status = "Residual variance is zero."
    else:
        f_val = (explained_ss / p) / res_var

        if math.isfinite(f_val):
            f_stat = f_val
            p_val = float(f_dist.sf(f_stat, p, res_df))
            status = "Okay."
        else:
            status = "F-statistic exceeds the numeric range."

    return {
        "training_rows":  n,
        "df_numerator": p,
        "df_denominator": res_df,
        "f_statistic": f_stat,
        "p_value": p_val,
        "reject_null": p_val < alpha if p_val is not None else None,
        "status": status
    }

def plot_lasso_path(penalties,
                    coefficient_matrix,
                    pred_names,
                    retained_counts,
                    selected_penalty,
                    output_dir):
    fig, (p_ax, c_ax) = plt.subplots(2, 1, figsize=(10, 8), sharex=True, constrained_layout=True)

    max_idx = int(np.argmax(np.max(np.abs(coefficient_matrix), axis=0)))
    for idx, name in enumerate(pred_names):
        vals = coefficient_matrix[:, idx]
        if idx == max_idx:
            p_ax.plot(
                penalties, vals, color="tab:blue", marker="o",
                markersize=3, linewidth=1.8, label=name, zorder=3,
            )
        else:
            p_ax.plot(penalties, vals, color="gray", alpha=0.45, linewidth=0.9)

    p_ax.axhline(0, color="black", linewidth=0.7)
    p_ax.set_title("Lasso coefficient paths on the complete training split")
    p_ax.set_ylabel("Coefficient (original feature units)")

    c_ax.plot(penalties, retained_counts, color="tab:blue", marker="o")
    c_ax.set_title("Predictors retained at each tested penalty")
    c_ax.set_xlabel("Regularization penalty (lambda)")
    c_ax.set_ylabel("Non-zero slopes")
    c_ax.set_ylim(-0.5, len(pred_names) + 0.5)

    for ax in (p_ax, c_ax):
        ax.set_xscale("log")
        ax.axvline(
            selected_penalty, color="tab:red", linestyle="--",
            label=f"CV-selected penalty = {selected_penalty:g}"
        )
        ax.grid(alpha=0.2)
        ax.legend()

    out_path = Path(output_dir) / "lasso_coefficient_path_and_retention.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path

def plot_points(preds):
    pts = preds.select(
        F.col("ID").cast("string").alias("ID"),
        F.col("label").cast("double").alias("actual"),
        F.col("prediction").cast("double").alias("predicted")
    )

    return pts.withColumn("residual", F.col("actual") - F.col("predicted"))

def plot_regularization_cv(cv_results, out_loc):
    models = ["Lasso", "Ridge", "Elastic Net"]
    fig, axs = plt.subplots(1, 3, figsize=(15, 5), sharey=True, constrained_layout=True)

    for ax, model_name in zip(axs, models):
        model_rows = [row for row in cv_results if row["model"] == model_name]
        chosen = [row for row in model_rows if row["selected"]]

        if len(chosen) != 1:
            raise ValueError(f"Expected one CV-selected setting for {model_name}.")

        mixing_vals = sorted({row["elasticNetParam"] for row in model_rows})
        for mix in mixing_vals:
            curve_data = sorted(
                (row for row in model_rows if row["elasticNetParam"] == mix),
                key=lambda row: row["regParam"]
            )
            ax.plot(
                [row["regParam"] for row in curve_data],
                [row["cv_mean_error"] for row in curve_data],
                marker="o", markersize=4,
                label=f"Mixing = {mix:g}"
            )

        top_one = chosen[0]
        ax.scatter(
            top_one["regParam"], top_one["cv_mean_error"],
            marker="*", s=150, color="black", zorder=5,
            label=f"Selected λ = {top_one['regParam']:g}"
        )
        ax.set(title=model_name, xlabel="Regularization penalty (λ)", xscale="log")
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)

    axs[0].set_ylabel("Mean held-out fold RMSE (minutes)")
    axs[0].ticklabel_format(axis="y", style="plain", useOffset=False)
    fig.suptitle("Training cross-validation error by penalty strength")

    out_path = Path(out_loc) / "regularization_cv_rmse.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)

    return out_path

def plot_training_duration_histogram(train_df, max_dur, out_loc):
    out_loc = Path(out_loc)
    nbins = 50
    hist_data = []

    config = [
        ("minutes", F.col("label"), max_dur, "Duration (minutes)"),
        ("log1p_minutes", F.log1p("label"), math.log1p(max_dur), "log1p(Duration (minutes))")
    ]

    fig, axs = plt.subplots(1, 2, figsize=(12, 4))

    for ax, (scale, val_col, upper, xlabel) in zip(axs, config):
        bw = max(upper, 1.0) / nbins

        bidx = F.least(F.floor(val_col / bw), F.lit(nbins - 1))
        bin_counts = (
            train_df.select(bidx.cast("int").alias("bin")).groupBy("bin").count().collect()
        )

        counts_by_bin = {row["bin"]: row["count"] for row in bin_counts}
        counts = [counts_by_bin.get(i, 0) for i in range(nbins)]
        edges = np.arange(nbins) * bw

        for i, cnt in enumerate(counts):
            hist_data.append((scale, i * bw, (i + 1) * bw, cnt))

        ax.bar(edges, counts, width=bw, align="edge")
        ax.set(xlabel=xlabel, ylabel="Training Accidents", title="Training Duration Distribution")

    fig.tight_layout()
    fig.savefig(out_loc / "training_duration_histogram.png", dpi=200)
    plt.close(fig)

    with (out_loc / "training_duration_histogram.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["scale", "lower_inclusive", "upper_exclusive", "count"])
        writer.writerows(hist_data)

def predict_duration(split_data, model, training_mean_duration):
    if model is None:
        return split_data.select(
            "ID", "label",
            F.lit(training_mean_duration).alias("prediction")
        )

    inp = split_data.select("ID", "label", model.getFeaturesCol())
    return model.transform(inp).select("ID", "label", "prediction")

def prepare_splits(df):
    data_splits, row_counts = split_by_year(df)

    bad_vals = df.agg(*[
        F.count(F.when(F.col(name).isNull(), 1)).alias(name) for name in binary_feat],
        *[F.count(F.when(F.abs(F.col(name)) == float("inf"), 1)).alias(name) for name in weather_feat
    ]).first().asDict()

    if any(bad_vals.values()):
        raise ValueError("The dataset has the following null binary values or infinite weather values:", bad_vals)

    trn_model, audit = fit_training_preprocessing(data_splits["train"])

    prep = {}
    summaries = {}

    for name, subset in data_splits.items():
        transformed_df = trn_model.transform(subset)

        if "Incident_Duration" in transformed_df.columns:
            transformed_df = transformed_df.withColumn("label", F.expr("try_cast(Incident_Duration AS DOUBLE)"))

        unseen_cats = transformed_df.agg(*[
            F.count(F.when(F.col(column + "_Indexed") == len(details["labels"]), 1)).alias(column)
            for column, details in audit["categories"].items()
        ]).first().asDict()

        meta = {"Features": transformed_df.schema["Features"].metadata["ml_attr"]["num_attrs"]}

        summaries[name] = {"rows": row_counts[name], "unseen": unseen_cats, "sizes": meta}
        prep[name] = transformed_df

    print_summary(audit, summaries)
    return prep, trn_model, audit

def print_summary(audit, summaries):
    print("\nTRAINING-SPLIT WEATHER STATISTICS")

    for name in weather_feat:
        med = audit["medians"][name]
        avg = audit["means"][name]
        sd = audit["std_devs"][name]

        print(str(name))
        print("• Median =", round(med, 4))
        print("• Mean after imputation =", round(avg, 4))
        print("• Standard deviation after imputation =", round(sd, 4))

    print("\nCATEGORY ENCODING SUMMARY")

    for name, details in audit["categories"].items():
        num_cats = len(details["labels"])
        num_ind = max(0, num_cats - 1)
        reference = details["reference"]

        print(str(name))
        print("• Number of known Categories =", num_cats)
        print("• Number of indicators =", num_ind)
        print("• Reference category:", reference)

    print("\nSPLIT SIZES AND FEATURE COUNTS")

    total_rows = 0
    for summary in summaries.values():
        total_rows += summary["rows"]

    periods = {"train": "2016-2020", "validation": "2021", "test": "2022-2023"}

    for name, summary in summaries.items():
        rows = summary["rows"]
        feat_count = summary["sizes"]["Features"]

        pct = 0.0
        if total_rows > 0:
            pct = (rows / total_rows) * 100

        print(str(name.title()) + " (" + str(periods[name]) + ")")
        print("• Number of records =", rows)
        print("• Share of records =", round(pct, 2))
        print("• Number of predictor entries =", feat_count)

    print("\nROWS WITH CATEGORIES NOT SEEN DURING TRAINING")

    for column in audit["categories"]:
        print(str(column))

        for split_name in ["train", "validation", "test"]:
            unseen_rows = summaries[split_name]["unseen"][column]
            print("• " + split_name.title() + ": " + str(unseen_rows))

    print("\nTRAINING CATEGORY LABELS AND INDEX ORDER")

    for name, details in audit["categories"].items():
        print(str(name))

        for idx, label in enumerate(details["labels"]):
            if label == details["reference"]:
                encoding = "Reference"
            else:
                encoding = "Indicator"

            print("• " + str(idx) + ": " + label + " is a(n) " + encoding)

def regression_bin_counts(df, y_col, x_edg, y_edg):
    filtered = df.filter(
        F.col("predicted").between(float(x_edg[0]), float(x_edg[-1]))
        & F.col(y_col).between(float(y_edg[0]), float(y_edg[-1]))
    )

    binner = Bucketizer(
        splitsArray=[x_edg.tolist(), y_edg.tolist()],
        inputCols=["predicted", y_col],
        outputCols=["x_bin", "y_bin"]
    )

    grouped_rows = (
        binner.transform(filtered)
        .groupBy("split", "x_bin", "y_bin")
        .count()
        .collect()
    )

    dims = (len(y_edg) - 1, len(x_edg) - 1)
    mat = {split: np.zeros(dims, dtype=np.int64) for split in split_labels}

    for r in grouped_rows:
        mat[r["split"]][int(r["y_bin"]), int(r["x_bin"])] = r["count"]

    return mat

def regression_bin_edges(rng, bins, view, linthresh):
    lo, hi = rng

    if view == "zoom":
        return np.linspace(lo, hi, bins + 1)

    tr = SymmetricalLogTransform(10, linthresh, 1.0)
    s_lo, s_hi = tr.transform(np.array([lo, hi]))

    edg = tr.inverted().transform(np.linspace(s_lo, s_hi, bins + 1))

    edg[0], edg[-1] = lo, hi
    return edg

def regression_plt_cfg(df, zoom_qs, symlog_linthresh, row_limit=None):
    lo_q, hi_q = zoom_qs

    if not 0 <= lo_q < hi_q <= 1:
        raise ValueError("Zoom quantiles must be increasing probabilities between 0 and 1.")

    if not math.isfinite(symlog_linthresh) or symlog_linthresh <= 0:
        raise ValueError("The symmetric-log threshold must be finite and positive.")

    cols = ["actual", "predicted", "residual"]
    bad = F.lit(False)
    agg = [F.count("*").alias("rows")]

    for name in cols:
        val = F.col(name)
        bad = bad | val.isNull() | F.isnan(val) | (F.abs(val) == float("inf"))

        agg.extend([
            F.min(val).alias(f"min_{name}"),
            F.max(val).alias(f"max_{name}"),
            F.percentile_approx(
                F.when(F.col("split") == "train", val),
                [lo_q, hi_q],
                10000
            ).alias(f"quantiles_{name}")
        ])

    agg.append(F.count(F.when(bad, 1)).alias("invalid_rows"))

    info = {
        row["split"]: row.asDict()
        for row in df.groupBy("split").agg(*agg).collect()
    }

    for split_name in split_labels:
        if split_name not in info or info[split_name]["invalid_rows"] > 0:
            raise ValueError(f"Expected nonempty, finite predictions for {split_name}.")

        if row_limit is not None and info[split_name]["rows"] != row_limit[split_name]:
            raise ValueError(f"Plotting row count differs from the audit for {split_name}.")

    cfg = {
        "zoom_quantiles": [lo_q, hi_q],
        "symlog_linthresh": symlog_linthresh,
        "row_counts": {split_name: info[split_name]["rows"] for split_name in split_labels},
        "figures": {}
    }

    for kind, details in plot_configs.items():
        y_col = details["y_column"]
        cfg["figures"][kind] = {}

        for view in ["zoom", "full"]:
            rngs = {}

            for name in ["predicted", y_col]:
                if view == "zoom":
                    rngs[name] = info["train"][f"quantiles_{name}"]
                else:
                    rngs[name] = [
                        min(info[split_name][f"min_{name}"] for split_name in split_labels),
                        max(info[split_name][f"max_{name}"] for split_name in split_labels)
                    ]

            if kind == "actual_vs_predicted":
                lo = min(rngs["predicted"][0], rngs["actual"][0])
                hi = max(rngs["predicted"][1], rngs["actual"][1])

                x_rng = padded_bounds(lo, hi, view, symlog_linthresh)
                y_rng = x_rng.copy()
            else:
                x_rng = padded_bounds(*rngs["predicted"], view, symlog_linthresh)
                y_rng = padded_bounds(*rngs["residual"], view, symlog_linthresh)

            cfg["figures"][kind][view] = {
                "x_bounds": x_rng,
                "y_bounds": y_rng,
                "axis_scale": "linear" if view == "zoom" else "symlog"
            }

    return cfg

def save_final_density_plots(tr_pred, te_pred, out_dir, model_nm,
                                        bins=100, row_limit=None,
                                        zoom_qs=(0.005, 0.995),
                                        symlog_linthresh=60.0):
    if not isinstance(bins, int) or not 2 <= bins <= 300:
        raise ValueError("Use an integer from 2 through 300 for bins.")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = combined_plot_points(tr_pred, te_pred)
    df.persist(StorageLevel.MEMORY_AND_DISK)

    paths = {}
    bin_rows = []
    setting_rows = []

    cfg = regression_plt_cfg(df, zoom_qs, symlog_linthresh, row_limit)
    row_cnt = cfg["row_counts"]

    for kind, details in plot_configs.items():
        fig, axes = plt.subplots(2, 2, figsize=(14, 10), layout="constrained")

        for row_idx, view in enumerate(["zoom", "full"]):
            config = cfg["figures"][kind][view]

            x_edg = regression_bin_edges(config["x_bounds"], bins, view, symlog_linthresh)
            y_edg = regression_bin_edges(config["y_bounds"], bins, view, symlog_linthresh)

            mat = regression_bin_counts(df, details["y_column"], x_edg, y_edg)

            percentages = {
                split_name: vals * (100.0 / row_cnt[split_name])
                for split_name, vals in mat.items()
            }

            positive = np.concatenate([
                vals[vals > 0] for vals in percentages.values()
            ])

            minimum = float(positive.min()) if positive.size else 1.0
            maximum = float(positive.max()) if positive.size else 1.0
            norm = LogNorm(vmin=minimum, vmax=max(maximum, minimum * 1.01))

            for col_idx, split_name in enumerate(split_labels):
                ax = axes[row_idx, col_idx]
                vals = mat[split_name]
                tot_cnt = row_cnt[split_name]
                inside_cnt = int(vals.sum())

                if view == "full" and inside_cnt != tot_cnt:
                    raise ValueError(f"Full density bins lost {split_name} records.")

                mesh = ax.pcolormesh(
                    x_edg,
                    y_edg,
                    np.ma.masked_equal(percentages[split_name], 0),
                    cmap="viridis",
                    norm=norm,
                    shading="flat"
                )

                format_regression_panel(
                    ax, kind, view, split_name, cfg, inside_cnt, tot_cnt
                )

                setting_rows.append({
                    "model": model_nm,
                    "plot": kind,
                    "view": view,
                    "split": split_name,
                    "scale": config["axis_scale"],
                    "x_min": x_edg[0],
                    "x_max": x_edg[-1],
                    "y_min": y_edg[0],
                    "y_max": y_edg[-1],
                    "bins_per_axis": bins,
                    "zoom_lower_quantile": zoom_qs[0],
                    "zoom_upper_quantile": zoom_qs[1],
                    "zoom_source": "training predictions",
                    "full_range_source": "training and test extrema",
                    "quantile_accuracy": 10000,
                    "padding_fraction": 0.02,
                    "symlog_linear_threshold_minutes": symlog_linthresh,
                    "split_rows": tot_cnt,
                    "inside_view": inside_cnt,
                    "outside_view": tot_cnt - inside_cnt
                })

                for y_bin, count_row in enumerate(vals):
                    for x_bin, count in enumerate(count_row):
                        bin_rows.append({
                            "plot": kind,
                            "view": view,
                            "split": split_name,
                            "x_bin": x_bin,
                            "y_bin": y_bin,
                            "x_left": x_edg[x_bin],
                            "x_right": x_edg[x_bin + 1],
                            "y_bottom": y_edg[y_bin],
                            "y_top": y_edg[y_bin + 1],
                            "count": int(count),
                            "percent_of_split": percentages[split_name][y_bin, x_bin]
                        })

            fig.colorbar(
                mesh,
                ax=list(axes[row_idx]),
                label="Percent of entire split per bin"
            )

        fig.suptitle(f"{model_nm}: {details['title']}")
        destination = out_dir / f"final_{kind}_density.png"
        fig.savefig(destination, dpi=200)
        paths[kind] = destination

        plt.close(fig)

    df.unpersist()

    bin_path = write_regression_csv("final_density_bins.csv", bin_rows, output_dir=out_dir)
    settings_path = write_regression_csv("final_plt_cfg.csv", setting_rows, output_dir=out_dir)

    return {
        "plots": paths,
        "bin_path": bin_path,
        "settings_path": settings_path,
        "row_counts": row_cnt,
        "plt_cfg": cfg
    }

def save_final_regression_plots(train_preds, test_preds, output_dir,
                                model_name, max_points_per_split=5000,
                                seed=5644, plt_cfg=None,
                                zoom_qs=(0.005, 0.995),
                                symlog_linthresh=60.0):
    if not isinstance(max_points_per_split, int) or max_points_per_split < 1:
        raise ValueError("max_points_per_split must be a positive integer.")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if plt_cfg is None:
        pts = combined_plot_points(train_preds, test_preds)
        plt_cfg = regression_plt_cfg(
            pts,
            zoom_qs,
            symlog_linthresh
        )

    frames = {"train": train_preds, "test": test_preds}

    sample_data = {}
    sample_rows = []

    for split, predictions in frames.items():
        points = plot_points(predictions)

        sample = (
            points.orderBy(
                F.xxhash64("ID", F.lit(seed), F.lit(split)),
                "ID",
                "actual",
                "predicted"
            )
            .limit(max_points_per_split)
            .collect()
        )

        if not sample:
            raise ValueError(f"No {split} predictions were available for sampling.")

        if any(row["ID"] is None for row in sample):
            raise ValueError(f"The {split} plotting sample contains a missing accident ID.")

        sample_data[split] = [row.asDict() for row in sample]
        sample_rows.extend({"split": split, **row} for row in sample_data[split])

    sample_path = write_regression_csv("final_plot_samples.csv", sample_rows, output_dir=output_dir)

    out_paths = {}
    coverage_stats = {}

    for kind, details in plot_configs.items():
        y_column = details["y_column"]
        coverage_stats[kind] = {}

        figure, axes = plt.subplots(
            2, 2, figsize=(14, 10), layout="constrained"
        )

        for row_index, view in enumerate(["zoom", "full"]):
            config = plt_cfg["figures"][kind][view]
            x_min, x_max = config["x_bounds"]
            y_min, y_max = config["y_bounds"]
            coverage_stats[kind][view] = {}

            for column_index, split in enumerate(split_labels):
                axis = axes[row_index, column_index]
                rows = sample_data[split]

                visible = [
                    row for row in rows
                    if x_min <= row["predicted"] <= x_max
                       and y_min <= row[y_column] <= y_max
                ]

                inside = len(visible)
                total = len(rows)

                if view == "full" and inside != total:
                    raise ValueError(f"The full scatter view excludes {split} observations.")

                coverage_stats[kind][view][split] = {
                    "inside": inside,
                    "outside": total - inside,
                    "total": total
                }

                axis.scatter(
                    [row["predicted"] for row in visible],
                    [row[y_column] for row in visible],
                    s=10,
                    alpha=0.4,
                    color="tab:blue" if split == "train" else "tab:orange",
                    edgecolors="none",
                    rasterized=True
                )

                format_regression_panel(
                    axis, kind, view, split, plt_cfg, inside, total
                )

        figure.suptitle(f"{model_name}: {details['title']}")
        destination = output_dir / f"final_{kind}_scatter.png"
        figure.savefig(destination, dpi=200)
        out_paths[kind] = destination

        plt.close(figure)

    return {
        "plots": out_paths,
        "sample_path": sample_path,
        "sample_counts": {split: len(rows) for split, rows in sample_data.items()},
        "coverage": coverage_stats
    }

def score_penalty_grid(train_data, fold_info, penalties, mix_grid, metric):
    evaluator = RegressionEvaluator(
        labelCol="label",
        predictionCol="prediction",
        metricName=metric
    )

    fold_errors = {}
    for family, mixing_values in mix_grid.items():
        for penalty in sorted(penalties):
            for mixing in sorted(mixing_values):
                fold_errors[(family, penalty, mixing)] = []

    total_rows = sum(fold_info.values())

    for fold in sorted(fold_info.keys()):
        heldout_count = fold_info[fold]

        fit_data = train_data.filter(F.col("_cv_fold") != fold)
        test_data = train_data.filter(F.col("_cv_fold") == fold)

        preprocessing, _ = fit_training_preprocessing(fit_data)

        train_rows = preprocessing.transform(fit_data).select("label", "Features")
        test_rows = preprocessing.transform(test_data).select("label", "Features")

        train_rows.persist(StorageLevel.MEMORY_AND_DISK)
        test_rows.persist(StorageLevel.MEMORY_AND_DISK)

        if train_rows.count() != total_rows - heldout_count:
            raise ValueError(f"The training record count changed in fold {fold}.")

        if test_rows.count() != heldout_count:
            raise ValueError(f"The held-out record count changed in fold {fold}.")

        for (family, penalty, mixing), errors in fold_errors.items():
            model = LinearRegression(
                featuresCol="Features",
                labelCol="label",
                predictionCol="prediction",
                regParam=penalty,
                elasticNetParam=mixing,
                fitIntercept=True,
                standardization=True,
                solver="auto",
                maxIter=500,
                tol=1e-6,
                loss="squaredError",
            ).fit(train_rows)

            error = evaluator.evaluate(model.transform(test_rows))
            if not math.isfinite(error):
                raise ValueError(
                    f"Nonfinite {metric} for {family} in fold {fold} "
                    f"with regParam={penalty:g} and elasticNetParam={mixing:g}."
                )

            errors.append(float(error))

            train_rows.unpersist()
            test_rows.unpersist()

    scores = []
    for (family, penalty, mixing), errors in fold_errors.items():
        scores.append({
            "model": family,
            "featuresCol": "Features",
            "regParam": penalty,
            "elasticNetParam": mixing,
            "cv_mean_error": float(np.mean(errors)),
            "cv_std_error": float(np.std(errors, ddof=0))
        })

    return scores

def score_tree_grid(folded_train,
                    fold_counts,
                    estimator,
                    search_grid,
                    metric):
    grid_builder = ParamGridBuilder()
    for name, values in search_grid.items():
        grid_builder.addGrid(estimator.getParam(name), sorted(set(values)))

    param_sets = grid_builder.build()
    fold_errs = [[] for _ in param_sets]

    eval = RegressionEvaluator(
        labelCol="label", predictionCol="prediction", metricName=metric
    )
    features_col = estimator.getFeaturesCol()
    total_rows = sum(fold_counts.values())

    for fold, held_out_count in sorted(fold_counts.items()):
        train_data = folded_train.filter(F.col("_cv_fold") != fold)
        holdout_data = folded_train.filter(F.col("_cv_fold") == fold)

        prep, _ = fit_training_preprocessing(train_data)
        train_df = prep.transform(train_data).select("label", features_col)
        holdout_df = prep.transform(holdout_data).select("label", features_col)

        train_df.persist(StorageLevel.MEMORY_AND_DISK)
        holdout_df.persist(StorageLevel.MEMORY_AND_DISK)

        if train_df.count() != total_rows - held_out_count:
            raise ValueError(f"Training row count changed in fold {fold}.")
        if holdout_df.count() != held_out_count:
            raise ValueError(f"Held-out row count changed in fold {fold}.")

        for pset, err_list in zip(param_sets, fold_errs):
            model = estimator.fit(train_df, pset)
            error = float(eval.evaluate(model.transform(holdout_df)))

            if not math.isfinite(error):
                settings = {param.name: value for param, value in pset.items()}
                raise ValueError(f"Nonfinite {metric} in fold {fold}: {settings}")

            err_list.append(error)

        train_df.unpersist()
        holdout_df.unpersist()

    results = []
    for pset, err_list in zip(param_sets, fold_errs):
        results.append({
            **{param.name: value for param, value in pset.items()},
            "cv_metric": metric,
            "cv_mean_error": float(np.mean(err_list)),
            "cv_std_error": float(np.std(err_list, ddof=0)),
        })
    return results

def split_by_year(df):
    spark = df.sparkSession

    split_col = F.when(F.col("Accident_Year") < 2021, "train"
                       ).when(F.col("Accident_Year") == 2021, "validation"
                              ).when(F.col("Accident_Year").isin(2022, 2023), "test"
                                     ).otherwise("unassigned")

    with_split = df.withColumn("Dataset_Split", split_col)
    grouped = with_split.groupBy("Dataset_Split", "Accident_Year").count().collect()

    counts = {name: 0 for name in ["train", "validation", "test", "unassigned"]}
    yearly_counts = []

    for row in sorted(grouped, key=lambda r: (r.Accident_Year is None, r.Accident_Year or 0)):
        yearly_counts.append((
            row.Dataset_Split.title(),
            row.Accident_Year if row.Accident_Year is not None else "Missing/Invalid",
            f"{row["count"]:,}"
        ))
        counts[row.Dataset_Split] += row["count"]

    print("\nSPLIT COUNTS BY YEAR")
    headers = ["Split", "Year", "Rows"]
    table_df = spark.createDataFrame(
        [tuple(str(v) for v in row) for row in yearly_counts],
        schema=StructType([StructField(name, StringType(), False) for name in headers]))
    table_df.show(n=len(yearly_counts), truncate=False)

    if counts["unassigned"]:
        raise ValueError("Unassigned records must be resolved before fitting.")
    if counts["train"] < 2 or not counts["validation"] or not counts["test"]:
        raise ValueError("At least two training rows and non-empty holdouts are needed:", counts)

    return {
        name: with_split.filter(F.col("Dataset_Split") == name)
        for name in ["train", "validation", "test"]
    }, counts

def write_regression_csv(filename, rows, output_dir):
    out_path = Path(output_dir) / filename

    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    return out_path

#====================================================================
# SOURCES
#====================================================================
# https://spark.apache.org/docs/latest/api/python/reference/pyspark.sql/functions.html
# https://scikit-learn.org/stable/auto_examples/applications/plot_cyclical_feature_engineering.html
# https://spark.apache.org/docs/latest/ml-pipeline.html
# https://spark.apache.org/docs/latest/ml-features.html
# https://spark.apache.org/docs/latest/ml-statistics.html
# https://numpy.org/doc/stable/reference/generated/numpy.linalg.matrix_rank.html
# https://spark.apache.org/docs/latest/api/python/reference/api/pyspark.ml.regression.LinearRegressionSummary.html
# https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.t.html
# https://online.stat.psu.edu/stat501/Lesson06
# https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.f.html
# https://spark.apache.org/docs/latest/api/python/reference/api/pyspark.ml.evaluation.RegressionEvaluator.html
# https://spark.apache.org/docs/latest/api/python/reference/api/pyspark.ml.regression.LinearRegressionSummary.html
# https://spark.apache.org/docs/latest/api/python/reference/pyspark.sql/api/pyspark.sql.functions.xxhash64.html
# https://spark.apache.org/docs/latest/ml-tuning.html
# https://spark.apache.org/docs/latest/api/python/reference/api/pyspark.ml.regression.LinearRegression.html
# https://spark.apache.org/docs/latest/api/python/reference/api/pyspark.ml.regression.DecisionTreeRegressionModel.html
# https://spark.apache.org/docs/latest/ml-features.html#bucketizer
# https://matplotlib.org/stable/api/_as_gen/matplotlib.colors.LogNorm.html
# https://matplotlib.org/stable/gallery/scales/symlog_demo.html
# https://docs.python.org/3/library/csv.html#csv.DictWriter