import csv, math, time, statistics, matplotlib, matplotlib.pyplot as plt, numpy as np
matplotlib.use("Agg")

from pathlib import Path

from pyspark import StorageLevel
from pyspark.ml import Pipeline
from pyspark.ml.feature import Imputer, OneHotEncoder, StandardScaler, StringIndexer, VectorAssembler
from pyspark.sql import Window, functions as F
from pyspark.sql.types import StructType, StructField, StringType
from pyspark.ml.functions import vector_to_array
from pyspark.ml.evaluation import MulticlassClassificationEvaluator, BinaryClassificationEvaluator
from pyspark.ml.tuning import CrossValidator

lbl_map = {1: 0, 2: 1, 3: 2, 4: 3}

splits = ("train", "validation", "test")

fold_col = "cv_fold"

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

def add_fixed_features(df):
    needed_cols = weather_feat + road_feat + [
        "Start_Time",
        "Wind_Direction",
        "Weather_Condition",
        "Sunrise_Sunset"
    ]

    missing = sorted(set(needed_cols) - set(df.columns))

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    ts = F.expr("try_cast(Start_Time AS TIMESTAMP_NTZ)")

    df = df.withColumns({
        "Accident_Year": F.year(ts),
        "Hour_Of_Day": F.hour(ts),
        "Day_Of_Week": F.date_format(ts, "EEEE"),
        "Month": F.date_format(ts, "MMMM")
    })

    time_cy = [
        ("Hour_Of_Day", F.hour(ts), 24),
        ("Day_Of_Week", F.dayofweek(ts) - 1, 7),
        ("Month", F.month(ts) - 1, 12)
    ]

    cyc = {}
    for name, pos, period in time_cy:
        angle = 2 * math.pi * pos / period
        cyc[f"{name}_sin"] = F.round(F.sin(angle), 4)
        cyc[f"{name}_cos"] = F.round(F.cos(angle), 4)

    df = df.withColumns(cyc)

    wd = F.upper(F.trim(F.col("Wind_Direction")))

    wd_std = (
        F.when(wd.isNull() | wd.isin("", "UNKNOWN"), "Unknown")
        .when(wd == "NORTH", "N")
        .when(wd == "SOUTH", "S")
        .when(wd == "EAST", "E")
        .when(wd == "WEST", "W")
        .when(wd.isin("VAR", "VARIABLE"), "Variable")
        .when(wd == "CALM", "Calm")
        .otherwise(wd)
    )

    raw_wx = F.coalesce(F.col("Weather_Condition"), F.lit(""))
    wx = F.lower(F.trim(F.regexp_replace(raw_wx, r"\s+", " ")))

    base_wx = F.regexp_replace(wx, r"\s*/\s*windy$", "")
    base_wx = F.regexp_replace(base_wx, r"^(light|heavy)\s+", "")

    map_entries = []
    for grp, descs in weather_groups.items():
        for desc in descs:
            map_entries.extend([F.lit(desc.lower()), F.lit(grp)])

    weather_lookup = F.create_map(*map_entries)
    matched_group = F.element_at(weather_lookup, base_wx)

    broader = (
        F.when(wx == "", "Unknown")
        .otherwise(F.coalesce(matched_group, F.lit("Unmapped")))
    )

    intensity = (
        F.when(wx.rlike(r"^light\s+"), "Light")
        .when(wx.rlike(r"^heavy\s+"), "Heavy")
        .otherwise("Not specified")
    )

    df = df.withColumns({
        "Wind_Direction_Standardized": wd_std,
        "Sunrise_Sunset": F.coalesce(F.col("Sunrise_Sunset"), F.lit("Unknown")),
        "Weather_Condition_Broader": broader,
        "Weather_Intensity": intensity,
        "Weather_Windy_Reported": wx.rlike(r"/\s*windy$").cast("int"),
        "Weather_Nearby_Reported": wx.rlike(r"\bnearby\b|\bin the vicinity\b").cast("int")
    })

    wx_cols = {
        name: F.expr(f"try_cast(`{name}` AS DOUBLE)")
        for name in weather_feat
    }

    rd_cols = {
        name: F.expr(f"try_cast(`{name}` AS BOOLEAN)").cast("int")
        for name in road_feat
    }

    return df.withColumns({**wx_cols, **rd_cols})

def add_stratified_folds(train_df,
                         num_folds=5,
                         seed=5644,
                         num_buckets=256):
    if type(num_folds) is not int or num_folds < 2:
        raise ValueError("num_folds must be an integer of at least two.")

    if type(num_buckets) is not int or num_buckets < 1:
        raise ValueError("num_buckets must be a positive integer.")

    split = F.col("Dataset_Split")
    label = F.col("label")

    bad_rows = (
            split.isNull()
            | (split != "train")
            | label.isNull()
            | ~label.isin(*lbl_map.values())
    )

    if train_df.filter(bad_rows).limit(1).count():
        raise ValueError(
            "Fold assignment requires valid labels and training rows only."
        )

    class_counts = {
        int(row["label"]): row["count"]
        for row in train_df.groupBy("label").count().collect()
    }

    min_required = num_folds
    if any(class_counts.get(l, 0) < min_required for l in lbl_map.values()):
        raise ValueError(
            f"Every Severity class needs at least {min_required} training rows. "
            f"Class counts: {class_counts}"
        )

    hashed_df = train_df.withColumn("_fold_hash", F.xxhash64("ID", F.lit(seed)))
    hashed_df = hashed_df.withColumn(
        "_fold_bucket",
        F.pmod(F.col("_fold_hash"), F.lit(num_buckets))
    )

    keys = ["label", "_fold_bucket"]
    counts = hashed_df.groupBy(*keys).count()

    earlier = (
        Window.partitionBy("label")
        .orderBy("_fold_bucket")
        .rowsBetween(Window.unboundedPreceding, -1)
    )

    offsets_df = counts.withColumn(
        "_offset",
        F.coalesce(F.sum("count").over(earlier), F.lit(0))
    )

    within = (
        Window.partitionBy(*keys)
        .orderBy("_fold_hash", "ID")
    )

    folded = hashed_df.join(
        F.broadcast(offsets_df.select(*keys, "_offset")),
        on=keys
    )

    fold_id = F.col("_offset") + F.row_number().over(within) - 1
    folded = folded.withColumn(
        fold_col,
        F.pmod(fold_id, F.lit(num_folds)).cast("int")
    )

    return folded.drop("_fold_hash", "_fold_bucket", "_offset")

def audit_classification_data(fixed_df):
    invalid_id = F.col("ID").isNull() | (F.trim(F.col("ID")) == "")

    stats = [
        F.count("*").alias("rows"),
        F.countDistinct("ID").alias("unique_nonnull_ids"),
        F.count(F.when(invalid_id, 1)).alias("invalid_ids"),
        F.count(F.when(F.col("label").isNull(), 1)).alias("invalid_severity"),
        F.count(F.when(F.col("Dataset_Split") == "unassigned", 1)).alias("unassigned_time")
    ]

    for name in binary_feat:
        value = F.col(name)
        bad = value.isNull() | ~value.isin(0, 1)
        stats.append(F.count(F.when(bad, 1)).alias(f"bad_binary_{name}"))

    for name in weather_feat:
        inf = F.abs(F.col(name)) == float("inf")
        stats.append(F.count(F.when(inf, 1)).alias(f"infinite_{name}"))

    summary = fixed_df.agg(*stats).first().asDict()

    class_data = (
        fixed_df.groupBy("Dataset_Split", "label")
        .count()
        .orderBy("Dataset_Split", "label")
        .collect()
    )
    class_counts = [x.asDict() for x in class_data]

    split_counts = {name: 0 for name in (*splits, "unassigned")}

    for item in class_counts:
        split_counts[item["Dataset_Split"]] += item["count"]

    year_data = (
        fixed_df.groupBy("Dataset_Split", "Accident_Year")
        .count()
        .orderBy("Dataset_Split", "Accident_Year")
    )
    year_counts = [row.asDict() for row in year_data.collect()]

    return {
        "totals": summary,
        "split_counts": split_counts,
        "class_counts": class_counts,
        "year_counts": year_counts,
        "label_mapping": lbl_map
    }

def audit_stratified_folds(train_df, num_folds=5):
    fold_list = (
        train_df.groupBy("label", fold_col)
        .count()
        .orderBy("label", fold_col)
        .collect()
    )

    expected_folds = set(range(num_folds))

    for label in lbl_map.values():
        class_data = [x for x in fold_list if x["label"] == label]
        observed_folds = {x[fold_col] for x in class_data}

        if observed_folds != expected_folds:
            raise ValueError(
                f"Missing or invalid folds for label {label}. "
                f"Expected {expected_folds}, found {observed_folds}."
            )

        counts = [x["count"] for x in class_data]

        if min(counts) < 1 or max(counts) - min(counts) > 1:
            raise ValueError(f"Unbalanced folds for label {label}: {counts}")

    expected_rows = len(lbl_map) * num_folds

    if len(fold_list) != expected_rows:
        raise ValueError(
            f"Expected {expected_rows} class/fold groups, found {len(fold_list)}."
        )

    return fold_list

def audit_transformed_split(df, audit):
    expected_size = audit["feature_count"]

    for name in ("Features", "Scaled_Features"):
        meta = df.schema[name].metadata
        actual_size = meta["ml_attr"]["num_attrs"]

        if actual_size != expected_size:
            raise ValueError(
                f"{name} has {actual_size} coordinates. Expected {expected_size}."
            )

    scaled_vec = vector_to_array(F.col("Scaled_Features"))

    has_bad_vals = F.exists(
        scaled_vec,
        lambda val: F.isnan(val) | (F.abs(val) == float("inf"))
    )

    checks = [
        F.count(F.when(has_bad_vals, 1)).alias("nonfinite_rows")
    ]

    for predictor, details in audit["categories"].items():
        idx_col = F.col(f"{predictor}_Index")
        is_unseen = idx_col == details["unseen_index"]

        checks.append(F.count(F.when(is_unseen, 1)).alias(predictor))

    summary_counts = df.agg(*checks).first().asDict()
    bad_rows = summary_counts.pop("nonfinite_rows")

    if bad_rows:
        raise ValueError(
            f"Found {bad_rows:,} rows with nonfinite scaled features."
        )

    return {
        "feature_count": expected_size,
        "unseen_category_rows": summary_counts,
        "finite_scaled_features": True
    }

def build_preprocessing_pipeline():
    imputed = [f"{name}_Imputed" for name in weather_feat]
    indexed = [f"{name}_Index" for name in cat_feat]
    encoded = [f"{name}_Encoded" for name in cat_feat]

    imputer = Imputer(
        inputCols=weather_feat,
        outputCols=imputed,
        strategy="median"
    )

    indexer = StringIndexer(
        inputCols=cat_feat,
        outputCols=indexed,
        stringOrderType="alphabetAsc",
        handleInvalid="keep"
    )

    encoder = OneHotEncoder(
        inputCols=indexed,
        outputCols=encoded,
        dropLast=False,
        handleInvalid="error"
    )

    feature_cols = imputed + binary_feat + temp_feat + encoded

    assembler = VectorAssembler(
        inputCols=feature_cols,
        outputCol="Features",
        handleInvalid="error"
    )

    scaler = StandardScaler(
        inputCol="Features",
        outputCol="Scaled_Features",
        withMean=False,
        withStd=True
    )

    return Pipeline(stages=[
        imputer,
        indexer,
        encoder,
        assembler,
        scaler
    ])

def classification_metrics(predictions):
    counts = (
        predictions.groupBy("label", "prediction")
        .count()
        .collect()
    )

    scores = metrics_from_confusion_counts(counts)

    for name in ("precision", "recall", "specificity"):
        scores[f"macro_{name}"] = statistics.mean(
            row[name] for row in scores["per_class"]
        )

    return scores

def evaluate_classifier(pipeline, raw_df, include_roc=True):
    sc = pipeline.transform(raw_df)
    cols = ["label", "prediction"]

    score_col = "probability" if "probability" in sc.columns else "rawPrediction"
    if include_roc:
        cols.append(score_col)

    preds = sc.select(*cols).persist(StorageLevel.MEMORY_AND_DISK)
    stats = classification_metrics(preds)
    stats["high_severity"] = high_severity_metrics(stats)

    if include_roc:
        stats["roc"] = multiclass_roc(preds)
        auc_by_severity = {}

        for curve in stats["roc"]["curves"]:
            auc_by_severity[curve["severity"]] = curve["auc"]

        for row in stats["per_class"]:
            row["auc"] = auc_by_severity[row["severity"]]

    preds.unpersist()
    return stats

def fit_classification_preprocessing(train_df):
    split_col = F.col("Dataset_Split")
    is_outside = split_col.isNull() | (split_col != "train")

    if train_df.filter(is_outside).limit(1).count():
        raise ValueError("Preprocessing must be fitted on training rows only.")

    checks = []
    for name in weather_feat:
        val = F.col(name)
        is_finite = (val.isNotNull() & ~F.isnan(val) & (F.abs(val) != float("inf")))
        checks.append(F.count(F.when(is_finite, 1)).alias(name))

    obs = train_df.agg(*checks).first().asDict()
    missing = [name for name, cnt in obs.items() if cnt == 0]

    if missing:
        raise ValueError(f"No observed training values for median imputation: {missing}")

    model = build_preprocessing_pipeline().fit(train_df)
    imputer, indexer, _, assembler, scaler = model.stages

    feat_names = [f"{name}_Imputed" for name in weather_feat]
    feat_names.extend(binary_feat)
    feat_names.extend(temp_feat)

    cat_map = {}
    for predictor, labels in zip(cat_feat, indexer.labelsArray):
        known = list(labels)
        cat_map[predictor] = {
            "known_labels": known,
            "unseen_index": len(known)
        }
        feat_names.extend(f"{predictor}={label}" for label in known)
        feat_names.append(f"{predictor}=<unseen>")

    stds = [float(v) for v in scaler.std]

    if len(stds) != len(feat_names):
        raise ValueError(
            f"The scaler has {len(stds)} coordinates, "
            f"but the feature map has {len(feat_names)} names."
        )

    audit = {
        "medians": imputer.surrogateDF.first().asDict(),
        "categories": cat_map,
        "feature_names": feat_names,
        "feature_count": len(feat_names),
        "feature_inputs": list(assembler.getInputCols()),
        "scaled_feature_std": stds
    }

    return model, audit

def high_severity_metrics(metrics):
    cm = metrics["confusion_matrix"]
    low_sev = (1, 2)
    high_sev = (3, 4)

    low_idx = [lbl_map[sev] for sev in low_sev]
    high_idx = [lbl_map[sev] for sev in high_sev]

    tp = sum(cm[i][j] for i in high_idx for j in high_idx)
    fn = sum(cm[i][j] for i in high_idx for j in low_idx)
    fp = sum(cm[i][j] for i in low_idx for j in high_idx)
    tn = sum(cm[i][j] for i in low_idx for j in low_idx)

    return {
        "tp": tp,
        "fn": fn,
        "fp": fp,
        "tn": tn,
        "recall": tp / (tp + fn) if (tp + fn) else 0.0,
        "precision": tp / (tp + fp) if (tp + fp) else 0.0,
        "specificity": tn / (tn + fp) if (tn + fp) else 0.0
    }

def metrics_from_confusion_counts(rows):
    lbls = set(lbl_map.values())
    sevs = sorted(lbl_map, key=lbl_map.get)
    cm = [[0] * len(lbls) for _ in lbls]

    for row in rows:
        actual = row["label"]
        predicted = row["prediction"]
        count = row["count"]

        if actual not in lbls or predicted not in lbls:
            raise ValueError(f"Unexpected label or prediction: {row}")

        if count is None or count < 0 or count != int(count):
            raise ValueError(f"Invalid confusion count: {count}")

        cm[int(actual)][int(predicted)] += int(count)

    total = sum(sum(r) for r in cm)

    if total == 0:
        raise ValueError("Cannot evaluate empty predictions.")

    per_class = []

    for severity in sevs:
        label = lbl_map[severity]
        support = sum(cm[label])
        pred_count = sum(row[label] for row in cm)

        tp = cm[label][label]
        fn = support - tp
        fp = pred_count - tp
        tn = total - tp - fn - fp

        per_class.append({
            "severity": severity,
            "label": label,
            "support": support,
            "precision": tp / pred_count if pred_count else 0.0,
            "recall": tp / support if support else 0.0,
            "specificity": tn / (tn + fp) if (tn + fp) else 0.0,
            "f1": 2 * tp / (support + pred_count) if (support + pred_count) else 0.0
        })

    correct = sum(cm[label][label] for label in lbls)
    weighted_f1 = sum(row["support"] * row["f1"] for row in per_class) / total

    return {
        "rows": total,
        "accuracy": correct / total,
        "macro_f1": statistics.mean(row["f1"] for row in per_class),
        "weighted_f1": weighted_f1,
        "balanced_accuracy": statistics.mean(row["recall"] for row in per_class),
        "per_class": per_class,
        "confusion_matrix": cm,
        "matrix_order": sevs,
        "zero_division": 0
    }

def multiclass_roc(preds, bins=256):
    if bins < 2:
        raise ValueError("ROC plots need at least two score bins.")

    score_col = "probability" if "probability" in preds.columns else "rawPrediction"
    scores = vector_to_array(F.col(score_col))

    eval_ = BinaryClassificationEvaluator(
        labelCol="binary_label",
        rawPredictionCol="score",
        metricName="areaUnderROC",
        numBins=0
    )

    out = []

    for sev, lbl in lbl_map.items():
        sub = preds.select(
            (F.col("label") == lbl).cast("double").alias("binary_label"),
            scores[lbl].alias("score")
        )

        stats = sub.agg(
            F.count("*").alias("total"),
            F.sum("binary_label").alias("positive"),
            F.min("score").alias("low"),
            F.max("score").alias("high")
        ).first()

        pos_cnt = int(stats["positive"] or 0)
        neg_cnt = stats["total"] - pos_cnt

        if pos_cnt == 0 or neg_cnt == 0:
            out.append({
                "severity": sev,
                "auc": None,
                "fpr": [],
                "tpr": []
            })
            continue

        area = float(eval_.evaluate(sub))

        low = stats["low"]
        high = stats["high"]

        if low == high:
            bucket = F.lit(0)
        else:
            fraction = (F.col("score") - low) / (high - low)
            bucket = F.least(F.floor(fraction * bins), F.lit(bins - 1))

        buckets = (
            sub.withColumn("bucket", bucket)
            .groupBy("bucket")
            .agg(
                F.count("*").alias("total"),
                F.sum("binary_label").alias("positive")
            )
            .orderBy(F.desc("bucket"))
            .collect()
        )

        true_pos = 0
        false_pos = 0
        recall = [0.0]
        fa_rate = [0.0]

        for row in buckets:
            bin_pos = int(row["positive"])
            true_pos = true_pos + bin_pos
            false_pos = false_pos + row["total"] - bin_pos

            recall.append(true_pos / pos_cnt)
            fa_rate.append(false_pos / neg_cnt)

        out.append({
            "severity": sev,
            "auc": area,
            "fpr": fa_rate,
            "tpr": recall,
            "positive": pos_cnt,
            "negative": neg_cnt
        })

    areas = [c["auc"] for c in out if c["auc"] is not None]

    return {
        "score_source": score_col,
        "curves": out,
        "macro_auc": statistics.mean(areas) if len(areas) == len(lbl_map) else None,
        "auc_method": "Unbinned one-vs-rest AUC for each severity",
        "curve_method": f"Approximate curve using {bins} equal-width score bins"
    }

def plot_classifier_evaluation(metrics, name, split, figure_dir):
    out_path = Path(figure_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    cm_path = out_path / f"{name}_{split}_confusion.png"
    roc_file = out_path / f"{name}_{split}_roc.png"

    labels = metrics["matrix_order"]
    tbl = np.asarray(metrics["confusion_matrix"])
    counts = tbl.sum(axis=1, keepdims=True)

    probs = np.divide(
        tbl,
        counts,
        out=np.zeros_like(tbl, dtype=float),
        where=counts != 0
    )

    plt_obj, figs = plt.subplots(1, 2, figsize=(11, 4.8), constrained_layout=True)

    plts = [
        (figs[0], tbl, "Accident counts", ",d", max(int(tbl.max()), 1)),
        (figs[1], probs, "Share of each actual severity", ".1%", 1.0)
    ]

    for ax, values, title, fmt, limit in plts:
        img = ax.imshow(values, cmap="Blues", vmin=0, vmax=limit)
        plt_obj.colorbar(img, ax=ax, shrink=0.8)

        for (i, j), val in np.ndenumerate(values):
            ax.text(
                j,
                i,
                format(val, fmt),
                ha="center",
                va="center",
                color="white" if val > 0.55 * limit else "black"
            )

        ax.set(
            xticks=range(len(labels)),
            xticklabels=labels,
            yticks=range(len(labels)),
            yticklabels=labels,
            xlabel="Predicted severity",
            ylabel="Actual severity",
            title=title
        )

    plt_obj.suptitle(f"{name} | {split} | Confusion matrix")
    plt_obj.savefig(cm_path, dpi=160)
    plt.close()

    plt_obj, ax = plt.subplots(figsize=(6.5, 5.5), constrained_layout=True)

    for curve in metrics["roc"]["curves"]:
        if curve["auc"] is None:
            continue

        legend_txt = f"Severity {curve['severity']} (AUC {curve['auc']:.4f})"
        ax.plot(curve["fpr"], curve["tpr"], label=legend_txt)

    ax.plot([0, 1], [0, 1], color="gray", linestyle="--", label="Chance")

    ax.set(
        xlim=(0, 1),
        ylim=(0, 1.02),
        xlabel="False positive rate",
        ylabel="True positive rate (recall)",
        title=f"{name} | {split} | One-vs-rest ROC\nBinned curves, unbinned AUC"
    )
    ax.legend(loc="lower right")

    plt_obj.savefig(roc_file, dpi=160, bbox_inches="tight")
    plt.close()

    return {"confusion": str(cm_path), "roc": str(roc_file)}

def prepare_fixed_classification_features(raw_df):
    missing = {"ID", "Severity"} - set(raw_df.columns)

    if missing:
        raise ValueError(f"Missing classification columns: {sorted(missing)}")

    fixed_df = add_fixed_features(raw_df)

    severity_raw = F.expr("try_cast(Severity AS DOUBLE)")
    year = F.col("Accident_Year")
    sunrise_sunset = F.trim(F.col("Sunrise_Sunset"))

    dataset_split = (
        F.when(year < 2021, "train")
        .when(year == 2021, "validation")
        .when(year.isin(2022, 2023), "test")
        .otherwise("unassigned")
    )

    fixed_df = fixed_df.withColumns({
        "ID": F.col("ID").cast("string"),
        "label": F.when(severity_raw.isin(*lbl_map), severity_raw - 1.0),
        "Sunrise_Sunset": F.when(
            sunrise_sunset == "", "Unknown"
        ).otherwise(sunrise_sunset),
        "Dataset_Split": dataset_split
    })

    return fixed_df.select(
        "ID",
        "Start_Time",
        "Severity",
        "Accident_Year",
        "Dataset_Split",
        "label",
        *weather_feat,
        *binary_feat,
        *temp_feat,
        *cat_feat
    )

def select_classifier(models):
    if not models:
        raise ValueError("No classifiers available for selection.")

    scores = []

    for name, info in models.items():
        val = info["validation"]
        scores.append((
            -val["macro_f1"],
            -val["high_severity"]["recall"],
            name
        ))

    return min(scores)[2]

def show_summary_table(spark, title, headers, rows):
    formatted = [tuple(str(x) for x in r) for r in rows]

    col_schema = StructType([
        StructField(h, StringType(), nullable=False)
        for h in headers
    ])

    print(f"\n{title}")
    df = spark.createDataFrame(formatted, col_schema)
    df.show(n=len(formatted), truncate=False)

def tune_classifier(train_df, name, estimator, param_map, folds, rand_seed):
    prep_stages = build_preprocessing_pipeline().getStages()
    pipe = Pipeline(stages=[*prep_stages, estimator])

    evaluator = MulticlassClassificationEvaluator(
        labelCol="label",
        predictionCol="prediction",
        metricName="f1",
    )

    cross_val = CrossValidator(
        estimator=pipe,
        estimatorParamMaps=param_map,
        evaluator=evaluator,
        numFolds=folds,
        foldCol=fold_col,
        seed=rand_seed,
        parallelism=1,
        collectSubModels=False,
    )

    start_time = time.time()
    cv = cross_val.fit(train_df)
    duration = time.time() - start_time

    results = []
    for idx, params in enumerate(param_map):
        p = {p.name: v for p, v in params.items()}
        results.append({
            "params": p,
            "mean_weighted_f1": float(cv.avgMetrics[idx]),
            "std_weighted_f1": float(cv.stdMetrics[idx]),
        })

    best_idx = max(range(len(results)), key=lambda i: results[i]["mean_weighted_f1"])
    best_cand = results[best_idx]

    tune_info = {
        "model": name,
        "params": best_cand["params"],
        "num_folds": folds,
        "cv_metric": "weighted_f1",
        "cv_mean": best_cand["mean_weighted_f1"],
        "cv_std": best_cand["std_weighted_f1"],
        "tuning_and_refit_seconds": duration,
        "best_index": best_idx,
        "candidates": results
    }

    return cv.bestModel, tune_info

def validate_classification_audit(check_data):
    totals = check_data["totals"]
    problems = {}

    for name, count in totals.items():
        if name not in ("rows", "unique_nonnull_ids") and count > 0:
            problems[name] = count

    id_mismatch = totals["rows"] - totals["unique_nonnull_ids"]
    if id_mismatch:
        problems["rows_minus_unique_nonnull_ids"] = id_mismatch

    split_list = [
        name for name in splits
        if check_data["split_counts"][name] == 0
    ]

    if problems or split_list:
        raise ValueError(
            f"Classification audit failed: {problems}. "
            f"Empty splits: {split_list}. "
            "Review the saved input audit before modeling."
        )

def write_classification_csv(fname, data, output_folder):
    if not data:
        raise ValueError(f"No summary rows were supplied for {fname}.")

    path = Path(output_folder) / fname

    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)

    return path

def write_tuning_csv(tune_report, output_dir):
    tuning_data = []
    best_idx = tune_report["best_index"]

    for idx, cand in enumerate(tune_report["candidates"]):
        tuning_data.append({
            "run": idx + 1,
            "selected": idx == best_idx,
            **cand["params"],
            "mean_weighted_f1": cand["mean_weighted_f1"],
            "std_weighted_f1": cand["std_weighted_f1"],
        })

    fname = f"{tune_report['model']}_tuning.csv"
    return write_classification_csv(fname, tuning_data, output_dir)

#====================================================================
# SOURCES
#====================================================================
# https://spark.apache.org/docs/latest/api/python/reference/pyspark.sql/functions.html
# https://scikit-learn.org/stable/auto_examples/applications/plot_cyclical_feature_engineering.html
# https://spark.apache.org/docs/latest/ml-features.html
# https://spark.apache.org/docs/latest/api/python/reference/pyspark.sql/functions.html
# https://spark.apache.org/docs/latest/sql-ref-syntax-qry-select-window.html
# https://spark.apache.org/docs/latest/api/python/reference/api/pyspark.ml.tuning.CrossValidator.html
# https://spark.apache.org/docs/latest/api/python/reference/api/pyspark.ml.evaluation.MulticlassClassificationEvaluator.html
# https://scikit-learn.org/stable/modules/generated/sklearn.metrics.confusion_matrix.html
# https://scikit-learn.org/stable/modules/model_evaluation.html#classification-metrics
# https://spark.apache.org/docs/latest/api/python/reference/api/pyspark.ml.evaluation.BinaryClassificationEvaluator.html
# https://scikit-learn.org/stable/auto_examples/model_selection/plot_roc.html
# https://matplotlib.org/stable/gallery/images_contours_and_fields/image_annotated_heatmap.html
# https://docs.python.org/3/library/csv.html#csv.DictWriter