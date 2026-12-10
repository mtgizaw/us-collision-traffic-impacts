import os, csv, numpy as np

import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

from pyspark import StorageLevel
from pyspark.sql import Window, functions as F
from pyspark.ml.functions import vector_to_array

num_features = [
    "Temperature(F)", "Wind_Chill(F)", "Humidity(%)", "Pressure(in)",
    "Visibility(mi)", "Wind_Speed(mph)", "Precipitation(in)"
]

key_features = [
    ("Temperature(F)", "Temperature"),
    ("Wind_Chill(F)", "Wind chill"),
    ("Month_cos", "Month cosine"),
    ("Bump", "Bump"),
    ("Traffic_Calming", "Traffic calming"),
    ("Hour_Of_Day_cos", "Hour cosine"),
    ("Sunrise_Sunset_Encoded_Night", "Night"),
    ("Weather_Condition_Broader_Encoded_Rain", "Weather: Rain"),
    ("Weather_Intensity_Encoded_Light", "Intensity: Light"),
    ("Weather_Condition_Broader_Encoded_Unknown", "Weather: Unknown"),
    ("Wind_Direction_Standardized_Encoded_Unknown", "Wind: Unknown")
]

wind_groups = {
    "Unknown": ["", "unknown"],
    "N": ["north"],
    "S": ["south"],
    "E": ["east"],
    "W": ["west"],
    "Variable": ["var", "variable"],
    "Calm": ["calm"],
}

def apply_weather_policy(df):
    return df.withColumns({
        "Exclusion_Reasons": F.concat(
            "Invalid_Value_Reasons",
            "Record_Review_Reasons",
            "Policy_Proxy_Reasons",
            "Context_Review_Reasons"
        ),
        "Exclude_From_Analysis": F.size("Exclusion_Reasons") > 0
    })

def calculate_severity_metrics(counts):
    classes = (1, 2, 3, 4)
    mat = [[0] * 4 for _ in classes]

    for actual, prediction, cnt in counts:
        if actual not in classes or prediction not in classes:
            raise ValueError("The severity metrics require original class labels 1-4.")
        if cnt < 0 or int(cnt) != cnt:
            raise ValueError("The confusion counts must be positive or zero.")
        mat[int(actual) - 1][int(prediction) - 1] += int(cnt)

    obs = [sum(row) for row in mat]
    pred = [sum(row[i] for row in mat) for i in range(4)]

    total = sum(obs)
    if not total:
        raise ValueError("An empty severity population cannot be evaluated.")

    metrics = []
    for i, sev in enumerate(classes):
        tp = mat[i][i]
        precision = tp / pred[i] if pred[i] else 0.0
        recall = tp / obs[i] if obs[i] else 0.0
        denom = obs[i] + pred[i]
        f1 = 2.0 * tp / denom if denom else 0.0
        metrics.append((sev, obs[i], precision, recall, f1))

    return {
        "rows": total,
        "accuracy": sum(mat[i][i] for i in range(4)) / total,
        "macro_f1": sum(row[4] for row in metrics) / 4,
        "metrics_per_class": metrics,
        "predicted_counts": dict(zip(classes, pred)),
        "confusion_matrix": mat
    }

def collect_reasons(conditions):
    return F.filter(
        F.array(*[
            F.when(cond, F.lit(reason))
            for cond, reason in conditions
        ]),
        lambda r: r.isNotNull()
    )

def column(name):
    return F.col("`" + name.replace("`", "``") + "`")

def create_covariance_heatmap(mat, features, path):
    mat = np.asarray(mat, dtype=float)
    if mat.size == 0:
        raise ValueError("The covariance matrix is empty.")

    labels = []
    for f in features:
        labels.append(f.replace("_", " "))

    color_limit = float(np.max(np.abs(mat)))
    if color_limit == 0:
        color_limit = 1.0

    return save_heatmap(
        heat_matrix=mat,
        axis_labels=labels,
        out_file=path,
        head="Covariance Matrix With Weather Features",
        cbar_lbl="Sample covariance",
        clim=color_limit,
        fig_dims=(12, 10),
        show_vals=True,
        fmt=".3g",
        rot=45,
        lbl_sz=10,
        cbar_tick_locs=None
    )

def create_pearson_heatmaps(corr_data, corr_features, save_path, selected_features=key_features):
    corrs = np.asarray(corr_data, dtype=float)
    features = list(corr_features)

    if not features:
        raise ValueError("The list of features for the correlation matrix must not be empty.")
    if corrs.shape != (len(features), len(features)):
        raise ValueError("The matrix dimensions must match the number of features.")
    if not np.isfinite(corrs).all():
        raise ValueError("The values in the correlation matrix are not finite.")
    if len(set(features)) != len(features):
        raise ValueError("The list of features contains duplicate names.")

    all_labels = []
    for name in features:
        all_labels.append(name.replace("_Encoded_", ": ").replace("_", " "))

    feature_map = {name: i for i, name in enumerate(features)}

    selected = list(selected_features)
    sel_positions = []
    sel_labels = []

    for feat_name, disp_label in selected:
        if feat_name not in feature_map:
            raise ValueError("The following features are missing:", feat_name)

        pos = feature_map[feat_name]
        if pos in sel_positions:
            raise ValueError("The following selected features are duplicated:", feat_name)

        sel_positions.append(pos)
        sel_labels.append(disp_label)

    subset = corrs[np.ix_(sel_positions, sel_positions)]

    full_path = save_path + "/phase1_pearson_heatmap_full.png"
    small_path = save_path + "/phase1_pearson_heatmap_small.png"

    save_heatmap(heat_matrix=corrs,
                 axis_labels=all_labels,
                 out_file=full_path,
                 head="Full Pearson Correlation Heatmap",
                 cbar_lbl="Pearson Correlation",
                 clim=1.0,
                 fig_dims=(26, 24),
                 show_vals=False,
                 fmt=".2f",
                 rot=90,
                 lbl_sz=7,
                 cbar_tick_locs=[-1, -0.5, 0, 0.5, 1])

    save_heatmap(heat_matrix=subset,
                 axis_labels=sel_labels,
                 out_file=small_path,
                 head="Pearson Correlation Heatmap Among Selected Predictors",
                 cbar_lbl="Pearson Correlation",
                 clim=1.0,
                 fig_dims=(12, 10),
                 show_vals=True,
                 fmt=".2f",
                 rot=45,
                 lbl_sz=10,
                 cbar_tick_locs=[-1, -0.5, 0, 0.5, 1])

    return {"full": full_path, "small": small_path}

def export_duplicate_descriptions(df, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    out_path = output_dir + "/duplicate_description_review.csv"

    if os.path.exists(out_path):
        raise FileExistsError("The following CSV file will not be overwritten:", out_path)

    dup_review, audit_info = find_duplicates(df, token_threshold=0.75, edit_threshold=0.90, max_desc_per_block=100)
    dup_review = dup_review.persist(StorageLevel.MEMORY_AND_DISK)

    stats = audit_info.first().asDict()
    match_counts = {row["Match_Type"]: row["count"]
                    for row in dup_review.groupBy("Match_Type").count().collect()}
    skipped = dup_review.filter(F.col("Near_Check_Status") == "skipped_large_block").count()
    review_records = sum(match_counts.values())

    store_duplicates_csv(df=dup_review, output_path=out_path)
    print("\nDUPLICATE DESCRIPTION REVIEW SUMMARY")
    print("Duplicate description review CSV saved to:", out_path)
    print("Number of records to review =", review_records)
    print("Number of match types =", match_counts)
    print("Number of records ineligible for description matching =", stats["ineligible_records"])
    print("Number of records with near matching skipped =", skipped)

    return {
        "input_records": stats["input_records"],
        "review_records": review_records
    }

def find_duplicates(df, token_threshold=0.75, edit_threshold=0.90,
                    max_desc_per_block=100):
    req_cols = {"ID", "Start_Time", "End_Time", "State", "Description", "Incident_Duration"}
    missing = req_cols - set(df.columns)

    if missing:
        raise ValueError("Missing columns: " + ", ".join(sorted(missing)))

    if not (0 < token_threshold <= 1 and 0 < edit_threshold <= 1 and max_desc_per_block >= 2):
        raise ValueError("Invalid thresholds or max_desc_per_block")

    cols_to_keep = []
    for name in ["ID", "Start_Time", "End_Time", "Source", "State",
                 "City", "Street", "Start_Lat", "Start_Lng", "End_Lat", "End_Lng", "Description"]:
        if name in df.columns:
            cols_to_keep.append(name)

    clean_desc = F.trim(
        F.regexp_replace(
            F.regexp_replace(
                F.lower(
                    F.coalesce(F.col("Description"), F.lit("")))
                , r"[^\p{L}\p{N}\s]+", " ")
            , r"\s+", " ")
    )

    base = df.select(*cols_to_keep, F.expr("try_cast(Incident_Duration AS DOUBLE)").alias("Incident_Duration")) \
        .withColumns({
        "_start": F.expr("try_cast(Start_Time AS TIMESTAMP_NTZ)"),
        "_state": F.upper(F.trim(F.col("State"))),
        "_normalized": clean_desc
    })

    good_rec = F.col("_start").isNotNull() & F.col("_state").isNotNull() \
               & (F.col("_state") != "") & (F.col("_normalized") != "")

    audit = base.agg(
        F.count(F.lit(1)).alias("input_records"),
        F.count(F.when(good_rec, 1)).alias("eligible_records"),
        F.count(F.when(~F.coalesce(good_rec, F.lit(False)), 1)).alias("ineligible_records")
    )

    base = base.filter(good_rec)

    group_keys = ["_start", "_state"]
    full_keys = group_keys + ["_normalized"]
    descriptions = base.select(*full_keys).distinct().withColumn(
        "_block_desc", F.count(F.lit(1)).over(Window.partitionBy(*group_keys))
    )

    candidates = descriptions.filter(
        (F.col("_block_desc") > 1) & (F.col("_block_desc") <= max_desc_per_block)
    ).withColumn("_tokens", F.array_distinct(F.split("_normalized", " ")))

    candidates = candidates.withColumn("_numbers", F.array_sort(
        F.filter(F.col("_tokens"), lambda token: token.rlike(r"\d"))))

    pairs = candidates.alias("a").join(candidates.alias("b"),
                                       (F.col("a._start") == F.col("b._start"))
                                       & (F.col("a._state") == F.col("b._state"))
                                       & (F.col("a._normalized") < F.col("b._normalized"))
                                       & (F.col("a._numbers") == F.col("b._numbers"))
                                       & (F.size(F.col("a._tokens")) >= 3) & (F.size(F.col("b._tokens")) >= 3)
                                       ).select(
        F.col("a._start").alias("_start"),
        F.col("a._state").alias("_state"),
        F.col("a._normalized").alias("_left"),
        F.col("b._normalized").alias("_right"),
        (F.size(F.array_intersect(F.col("a._tokens"), F.col("b._tokens")))
         / F.size(F.array_union(F.col("a._tokens"), F.col("b._tokens")))).alias("_token_similarity"),
        (1 - F.levenshtein(F.col("a._normalized"), F.col("b._normalized"))
         / F.greatest(F.length("a._normalized"), F.length("b._normalized"))).alias("_edit_similarity")
    ).filter((F.col("_token_similarity") >= token_threshold) | (F.col("_edit_similarity") >= edit_threshold))

    directed_pairs = pairs.select(
        *group_keys, F.col("_left").alias("_normalized"), F.col("_right").alias("_other"),
        "_token_similarity", "_edit_similarity"
    ).unionByName(pairs.select(
        *group_keys, F.col("_right").alias("_normalized"), F.col("_left").alias("_other"),
        "_token_similarity", "_edit_similarity"
    ))

    near_matches = directed_pairs.groupBy(*full_keys).agg(
        F.count(F.lit(1)).alias("Near_Desc_Count"),
        F.max(F.struct(
            F.greatest("_token_similarity", "_edit_similarity").alias("score"),
            F.col("_other").alias("description"),
            F.col("_token_similarity").alias("token_score"),
            F.col("_edit_similarity").alias("edit_score")
        )).alias("_best")
    )

    review_df = (
        base.withColumns({
            "Identical_Desc_Count": F.count(F.lit(1)).over(Window.partitionBy(*group_keys, "Description")),
            "Normalized_Desc_Count": F.count(F.lit(1)).over(Window.partitionBy(*full_keys))
        })
        .join(descriptions, full_keys, "inner")
        .join(near_matches, full_keys, "left")
        .fillna({"Near_Desc_Count": 0})
        .withColumn(
            "Near_Check_Status", F.when(
                F.col("_block_desc") > max_desc_per_block, "skipped_large_block"
            ).otherwise("checked_large_block")
        )
    )

    review_df = review_df.filter(
        (F.col("Normalized_Desc_Count") != 1)
        | (F.col("Near_Desc_Count") > 0)
        | (F.col("Near_Check_Status") == "skipped_large_block")
    ).withColumns({
        "Review_Block_ID": F.sha2(F.to_json(F.struct(*group_keys)), 256),
        "Desc_Group_ID": F.sha2(F.to_json(F.struct(*full_keys)), 256),
        "Match_Type": F.when(F.col("Identical_Desc_Count") > 1, "exact_desc"
                             ).when(F.col("Normalized_Desc_Count") > 1, "normalized_desc"
                                    ).when(F.col("Near_Desc_Count") > 0, "near_desc"
                                           ).otherwise("large_block_needs_review"),
        "Duration_Days": F.col("Incident_Duration") / 1440
    })

    review_df = review_df.withColumn(
        "Review_Block_Max_Duration",
        F.max("Incident_Duration").over(Window.partitionBy("Review_Block_ID"))
    )

    return review_df.select(
        "Review_Block_ID", "Desc_Group_ID", "Match_Type", "Identical_Desc_Count",
        "Normalized_Desc_Count", "Near_Desc_Count",
        F.col("_best.score").alias("Best_Near_Similarity"),
        F.col("_best.token_score").alias("Best_Near_Token_Similarity"),
        F.col("_best.edit_score").alias("Best_Near_Edit_Similarity"),
        F.col("_best.description").alias("Best_Near_Normalized_Desc"),
        "Near_Check_Status",
        F.col("_block_desc").alias("Distinct_Desc_In_Block"),
        "Review_Block_Max_Duration", *cols_to_keep, "Incident_Duration", "Duration_Days",
        F.col("_normalized").alias("Normalized_Desc")
    ), audit

def finite(val):
    return val.isNotNull() & ~F.isnan(val) & (F.abs(val) != F.lit(float("inf")))

def get_imp_rows(mdl_imp, attr_schema):
    rows = []
    for group in attr_schema.values():
        for attr in group:
            idx = attr["idx"]
            name = attr["name"]
            rows.append((int(idx), name, float(mdl_imp[idx])))
    return rows

def plot_pca_matrix(pca_df, selected_k, variance_ratios, output_path,
                    score_col="PCA_Scores", n_bins=60):
    if selected_k < 2:
        raise ValueError("The PCA component matrix requires at least two components.")

    if len(variance_ratios) < selected_k:
        raise ValueError("A variance ratio must be provided for every plotted component.")

    if n_bins < 1:
        raise ValueError("The number of bins must be positive.")

    pc_names = []
    for i in range(selected_k):
        pc_names.append("PC" + str(i + 1))

    arr_df = pca_df.select(vector_to_array(score_col).alias("Scores"))

    pc_cols = []
    for i, name in enumerate(pc_names):
        pc_cols.append(F.col("Scores")[i].alias(name))

    plot_df = arr_df.select(*pc_cols)

    sum_expr = [F.count("*").alias("n_records")]

    for name in pc_names:
        sum_expr.extend([
            F.count(name).alias(name + "_count"),
            F.min(name).alias(name + "_min"),
            F.max(name).alias(name + "_max")
        ])

    summ = plot_df.agg(*sum_expr).first().asDict()
    n_rec = summ["n_records"]

    if n_rec == 0:
        raise ValueError("The PCA result is empty.")

    edges = {}
    bin_expr = []

    for name in pc_names:
        low = summ[name + "_min"]
        high = summ[name + "_max"]

        if (
                summ[name + "_count"] != n_rec
                or low is None
                or high is None
                or not np.isfinite([low, high]).all()
        ):
            raise ValueError(name, "contains missing or infinite scores.")

        low = float(low)
        high = float(high)

        if low == high:
            low -= 0.5
            high += 0.5

        edges[name] = np.linspace(low, high, n_bins + 1)

        bin_number = F.floor((F.col(name) - F.lit(low)) / F.lit(high - low) * F.lit(n_bins))

        bin_expr.append(
            F.greatest(
                F.lit(0),
                F.least(F.lit(n_bins - 1), bin_number)
            ).cast("int").alias(name)
        )

    bins_df = plot_df.select(*bin_expr).cache()

    histos = {}
    pair_counts = {}

    for name in pc_names:
        counts = np.zeros(n_bins, dtype=np.int64)

        for record in bins_df.groupBy(name).count().collect():
            counts[record[name]] = record["count"]

        if int(counts.sum()) != n_rec:
            raise ValueError("There is a histogram count mismatch for", name)

        histos[name] = counts

    for row in range(selected_k):
        for col in range(row):
            x_name = pc_names[col]
            y_name = pc_names[row]

            counts = np.zeros((n_bins, n_bins), dtype=np.int64)
            grouped_counts = bins_df.groupBy(x_name, y_name).count().collect()

            for record in grouped_counts:
                counts[record[y_name], record[x_name]] = record["count"]

            if int(counts.sum()) != n_rec:
                raise ValueError("Pair count mismatch for", x_name, "and", y_name)

            pair_counts[(row, col)] = counts

    bins_df.unpersist()

    max_cnt = 0

    for counts in pair_counts.values():
        max_cnt = max(max_cnt, int(counts.max()))

    cnorm = LogNorm(vmin=1, vmax=max(2, max_cnt))

    pc_labels = []
    for i, name in enumerate(pc_names):
        label = str(name) + " (" + str(round(100 * variance_ratios[i], 2)) + "%)"
        pc_labels.append(label)

    fig, axes = plt.subplots(
        selected_k,
        selected_k,
        figsize=(3 * selected_k, 3 * selected_k),
        constrained_layout=True,
        squeeze=False
    )

    for row in range(selected_k):
        for col in range(selected_k):
            ax = axes[row, col]

            if row < col:
                ax.set_axis_off()
                continue

            x_name = pc_names[col]
            y_name = pc_names[row]

            if row == col:
                ax.stairs(
                    histos[x_name],
                    edges[x_name],
                    fill=True,
                    color="blue"
                )
                ax.set_ylim(bottom=0)
                ax.set_ylabel("Count", fontsize=8)
                ax.set_title(pc_labels[col], fontsize=10)
            else:
                visible_counts = np.ma.masked_equal(pair_counts[(row, col)], 0)

                density_plot = ax.pcolormesh(
                    edges[x_name],
                    edges[y_name],
                    visible_counts,
                    cmap="viridis",
                    norm=cnorm,
                    shading="flat",
                    rasterized=True
                )
                ax.set_ylim(edges[y_name][0], edges[y_name][-1])

            ax.set_xlim(edges[x_name][0], edges[x_name][-1])
            ax.tick_params(axis="both", labelsize=7)

            if row == selected_k - 1:
                ax.set_xlabel(pc_labels[col], fontsize=9)
            else:
                ax.tick_params(labelbottom=False)

            if col == 0 and row > 0:
                ax.set_ylabel(pc_labels[row], fontsize=9)
            elif row != col:
                ax.tick_params(labelleft=False)

    fig.suptitle(
        "PCA Component Matrix for Weather Features in US-Accidents",
        fontsize=16
    )

    colorbar = fig.colorbar(
        density_plot,
        ax=axes,
        location="right",
        shrink=0.65,
        pad=0.02
    )

    colorbar.set_label("Accidents per bin (log)", fontsize=10)

    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    fig.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight",
        facecolor="white"
    )

    plt.close(fig)

    print("\nPCA COMPONENT MATRIX SUMMARY")
    print("Number of records included =", n_rec)
    print("Number of bins per component =", n_bins)
    print("PCA component matrix plot saved to:", output_path)

    return output_path

def remove_duplicates(src_df):
    if "ID" not in src_df.columns or len(src_df.columns) < 2:
        raise ValueError("ID and original record fields are both required for removing exact duplicates.")

    meta_cols = {"_Dedup_Row_Number",
                 "_Dedup_Group_Size",
                 "_Dedup_Kept_ID",
                 "_Dedup_Removal_Reason"}

    if meta_cols.intersection(src_df.columns):
        raise ValueError("Input already contains duplicate-removal metadata.")

    group_keys = []
    for col_name in src_df.columns:
        if col_name != "ID":
            group_keys.append(column(col_name))

    window_spec = Window.partitionBy(*group_keys).orderBy(column("ID").asc_nulls_last())
    window_range = window_spec.rowsBetween(Window.unboundedPreceding, Window.unboundedFollowing)

    with_rank = src_df.withColumns({
        "_Dedup_Row_Number": F.row_number().over(window_spec),
        "_Dedup_Group_Size": F.count(F.lit(1)).over(window_range),
        "_Dedup_Kept_ID": F.first(column("ID")).over(window_range)
    })

    kept = with_rank.filter(F.col("_Dedup_Row_Number") == 1).select(*[column(c) for c in src_df.columns])
    dropped = with_rank.filter(F.col("_Dedup_Row_Number") > 1).withColumn(
        "_Dedup_Removal_Reason", F.lit("All original fields, excluding ID, are identical."))

    return kept, dropped

def run_dup_review(input_df, out_path, data_loc, target_count, source):
    os.makedirs(out_path, exist_ok=True)

    stats = export_duplicate_descriptions(df=input_df, output_dir=out_path)

    if stats["input_records"] != target_count:
        raise ValueError("The input count differs from the expected count.")

    kept, dropped = remove_duplicates(src_df=input_df)

    keep_path = data_loc + "/retained"
    drop_path = data_loc + "/removed"

    kept.write.mode("overwrite").parquet(keep_path)
    dropped.write.mode("overwrite").parquet(drop_path)

    spark = input_df.sparkSession
    kept_data = spark.read.parquet(keep_path)
    dropped_data = spark.read.parquet(drop_path)

    kept_cnt = kept_data.count()
    dropped_cnt = dropped_data.count()

    dup_groups_cnt = dropped_data.filter(
        F.col("_Dedup_Row_Number") == 2
    ).count()

    if kept_cnt + dropped_cnt != target_count:
        raise ValueError("The retained and removed rows do not sum up to the input row count.")

    dup_rows = dropped_data.orderBy(
        F.col("_Dedup_Kept_ID").asc_nulls_last(),
        F.col("ID").asc_nulls_last()
    )
    dup_csv = out_path + "/exact_duplicates_removed.csv"

    limit = 500_000 if dropped_cnt > 500_000 else None
    store_duplicates_csv(df=dup_rows, output_path=dup_csv, split_rows=limit)

    print("\nEXACT DUPLICATE REMOVAL SUMMARY")
    print("Source dataset:", source)
    print("Input records =", target_count)
    print("Description candidates to review =", stats["review_records"])
    print("Exact duplicate groups =", dup_groups_cnt)
    print("Records removed =", dropped_cnt)
    print("Records retained =", kept_cnt)
    print("Retained dataset saved to:", keep_path)
    print("Removed dataset saved to:", drop_path)
    print("Removed records CSV saved to:", dup_csv)

    return {
        "input_records": target_count,
        "retained_records": kept_cnt,
        "removed_records": dropped_cnt,
        "retained_dataset": keep_path,
        "removed_dataset": drop_path
    }

def save_heatmap(heat_matrix, axis_labels, out_file, head, cbar_lbl, clim, fig_dims, show_vals,
                 fmt, rot, lbl_sz, cbar_tick_locs=None):
    matrix = np.asarray(heat_matrix, dtype=float)
    size = len(axis_labels)

    if size == 0 or matrix.shape != (size, size):
        raise ValueError("The matrix dimensions must match the number of features.")
    if not np.isfinite(matrix).all():
        raise ValueError("The matrix contains missing or infinite values.")

    fig, ax = plt.subplots(
        figsize=fig_dims,
        constrained_layout=True
    )

    heatmap = ax.imshow(
        matrix,
        cmap="RdBu_r",
        vmin=-clim,
        vmax=clim,
        interpolation="nearest",
        aspect="equal"
    )

    positions = np.arange(size)
    ax.set_xticks(positions)
    ax.set_yticks(positions)

    rotation_mode = "anchor" if rot == 45 else "default"
    ha = "right" if rot == 45 else "center"

    ax.set_xticklabels(
        axis_labels,
        rotation=rot,
        ha=ha,
        rotation_mode=rotation_mode,
        fontsize=lbl_sz
    )
    ax.set_yticklabels(axis_labels, fontsize=lbl_sz)
    ax.tick_params(axis="both", length=0)
    ax.set_title(head, fontsize=15, pad=18)

    if show_vals:
        for row in range(size):
            for col in range(size):
                val = float(matrix[row, col])
                text_color = "white" if abs(val) >= 0.6 * clim else "black"
                ax.text(col, row, format(val, fmt), ha="center", va="center", color=text_color, fontsize=9)

    colorbar = fig.colorbar(heatmap, ax=ax, shrink=0.8, pad=0.03, ticks=cbar_tick_locs)
    colorbar.set_label(cbar_lbl, fontsize=11)

    out_dir = os.path.dirname(out_file)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    fig.savefig(out_file, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    return out_file

def screen_records_for_weather(master_df, exclude_list=None,
                               expected_count=None, pressure_type="unknown",
                               rain_period=None):
    needed = {"ID", *num_features}
    missing = needed - set(master_df.columns)

    if missing:
        raise ValueError("Missing columns: " + ", ".join(sorted(missing)))

    if pressure_type not in {"unknown", "station", "altimeter", "sea_level"}:
        raise ValueError("Invalid pressure_type. Must be unknown, station, altimeter, or sea_level")

    if rain_period not in (None, 60, 1440):
        raise ValueError("Precipitation time must be None, 60, or 1440")

    if exclude_list is None:
        work_df = master_df
        scope = "Full_Original_Population"
    else:
        ids = exclude_list.select("ID").distinct()

        if ids.filter(F.col("ID").isNull()).limit(1).count():
            raise ValueError("Exclusion list has a null ID.")

        unmatched = ids.join(master_df.select("ID"), on="ID", how="left_anti")

        if unmatched.limit(1).count():
            raise ValueError("Some excluded IDs are absent from the original dataset.")

        work_df = master_df.join(ids, on="ID", how="inner")
        scope = "Previously_Excluded_Population"

    summary = work_df.agg(
        F.count("*").alias("Rows"),
        F.countDistinct("ID").alias("Distinct_IDs")
    ).first()

    if summary["Rows"] != summary["Distinct_IDs"]:
        raise ValueError("Review input contains duplicate or null IDs.")

    if expected_count is not None and summary["Rows"] != expected_count:
        raise ValueError(f"Expected {expected_count}; found {summary['Rows']}.")

    cols = {}
    for name in num_features:
        cols[name] = F.col(name).cast("double")

    missing_rules = []
    invalid_rules = []

    for name, value in cols.items():
        missing_rules.append((
            value.isNull() | F.isnan(value),
            name
        ))

        invalid_rules.append((
            F.abs(value) == F.lit(float("inf")),
            name + " is an infinite value."
        ))

    humidity = cols["Humidity(%)"]
    pressure = cols["Pressure(in)"]
    temperature = cols["Temperature(F)"]

    invalid_rules.extend([
        (
            finite(humidity) & ((humidity < 0) | (humidity > 100)),
            "Humidity is below zero or above 100."
        ),
        (
            finite(pressure) & (pressure <= 0),
            "Pressure is non-positive."
        ),
        (
            finite(temperature) & (temperature < -459.67),
            "Temperature is below absolute zero."
        )
    ])

    for name in ["Visibility(mi)", "Wind_Speed(mph)", "Precipitation(in)"]:
        invalid_rules.append((
            finite(cols[name]) & (cols[name] < 0),
            name + " is a negative value."
        ))

    min_temp_F = -81.4
    max_temp_F = 134

    record_rules = [
        (
            finite(temperature) & (temperature < min_temp_F),
            "Temperature is below the WMO North American minimum."
        ),
        (
            finite(temperature) & (temperature > max_temp_F),
            "Temperature is above WMO North American maximum."
        )
    ]

    wind = cols["Wind_Speed(mph)"]
    max_wind_mph = 253

    proxy_rules = [(
        finite(wind) & (wind > max_wind_mph),
        "Wind speed is above the WMO general gust reference."
    )]

    wind_chill = cols["Wind_Chill(F)"]

    wind_chill_calc_domain = (
            finite(temperature) & finite(wind)
            & (temperature >= min_temp_F) & (temperature <= 50.0)
            & (wind > 3.0) & (wind <= max_wind_mph)
    )

    calc_wind_chill = F.when(
        wind_chill_calc_domain,
        35.74 + 0.6215 * temperature - 35.75 * F.pow(wind, 0.16)
        + 0.4275 * temperature * F.pow(wind, 0.16)
    )

    wind_chill_diff = F.when(
        wind_chill_calc_domain & finite(wind_chill),
        F.abs(wind_chill - calc_wind_chill)
    )

    wind_chill_tol_F = 5.0

    context_rules = [
        (
            wind_chill_diff > wind_chill_tol_F,
            "Wind chill differs from NWS formula by more than 5°F."
        ),
        (
            finite(cols["Visibility(mi)"]) & (cols["Visibility(mi)"] > 10.0),
            "Visibility is above the 10 mi ASOS reporting cap."
        )
    ]

    if pressure_type == "sea_level":
        min_pressure_in = (870.0 / 33.8638866667)
        max_pressure_in = (1089.1 / 33.8638866667)

        record_rules.extend([
            (
                finite(pressure) & (pressure > 0)
                & (pressure < min_pressure_in),
                "Pressure is below the WMO sea-level minimum."
            ),
            (
                finite(pressure) & (pressure > max_pressure_in),
                "Pressure is above the WMO sea-level maximum above 750 m."
            )
        ])
    else:
        min_pressure_in = (568.0 / 33.8638866667)
        max_pressure_in = (1100 / 33.8638866667)

        proxy_rules.extend([
            (
                finite(pressure) & (pressure > 0) & (pressure < min_pressure_in),
                "Pressure is below the NOAA MADIS station/altimeter lower reference."
            ),
            (
                finite(pressure) & (pressure > max_pressure_in),
                "Pressure is above the NOAA MADIS station/altimeter upper reference."
            )
        ])

    rainfall = cols["Precipitation(in)"]

    if rain_period is not None:
        rain_limits = {
            60: 12.0,
            1440: 64.3
        }

        rain_limit = rain_limits[rain_period]

        record_rules.append((
            finite(rainfall) & (rainfall > rain_limit),
            "Precipitation is above the WMO "
            + str(rain_period) + "-minute rainfall period "
            + ("for North America/Western Hemisphere" if rain_period == 1440 else "for the world.")
        ))
    else:
        rain_limit = 64.3

        proxy_rules.append((
            finite(rainfall) & (rainfall > rain_limit),
            "Precipitation is above the provisional North American 24-hour rainfall reference."
        ))

        context_rules.append((
            finite(rainfall) & (rainfall > 12.0),
            "Precipitation is above the 60-minute rainfall reference."
        ))

    reviewed = work_df.withColumns({
        "Missing_Weather_Features": collect_reasons(missing_rules),
        "Invalid_Value_Reasons": collect_reasons(invalid_rules),
        "Record_Review_Reasons": collect_reasons(record_rules),
        "Policy_Proxy_Reasons": collect_reasons(proxy_rules),
        "Context_Review_Reasons": collect_reasons(context_rules) if context_rules else F.array().cast("array<string>"),

        "Weather_Review_Status": F.when(
            F.size("Invalid_Value_Reasons") > 0,
            F.lit("Invalid_Value_Present")
        ).when(
            F.size("Record_Review_Reasons") > 0,
            F.lit("Beyond_WMO_Record")
        ).when(
            F.size("Policy_Proxy_Reasons") > 0,
            F.lit("Project_Proxy_Limit_Exceeded")
        ).when(
            F.size("Context_Review_Reasons") > 0,
            F.lit("Measurement_Context_Absent")
        ).otherwise(
            F.lit("Not_Flagged")
        ),

        "Review_Scope": F.lit(scope),
        "Pressure_Type": F.lit(pressure_type),
        "Lower_Pressure_Reference": F.lit(min_pressure_in),
        "Lower_Pressure_Check": F.lit("WMO_Sea_Level_Comparison" if pressure_type == "sea_level" else "Project_Proxy"),
        "Upper_Pressure_Reference": F.lit(max_pressure_in),
        "Upper_Pressure_Check": F.lit("WMO_Sea_Level_Comparison" if pressure_type == "sea_level" else "Project_Proxy"),
        "Upper_Precipitation_Reference": F.lit(rain_limit),
        "Precipitation_Reference_Window": F.lit(rain_period if rain_period is not None else 1440),
        "Upper_Precipitation_Check": F.lit(
            "WMO_Matching_Duration_Comparsion" if rain_period is not None else "Project_Proxy"),
        "Maximum_Wind_Speed_Proxy": F.lit(max_wind_mph),
        "Expected_Wind_Chill": calc_wind_chill,
        "Wind_Chill_Absolute_Error": wind_chill_diff,
        "Wind_Chill_Review_Tolerance": F.lit(wind_chill_tol_F),
        "Wind_Chill_Check_Status": F.when(~finite(wind_chill), "Missing_Or_Infinite")
        .when(wind_chill_diff.isNotNull(), "NWS_Formula_Compared").otherwise("Not_Compared_Inputs_Or_Domain"),
        "Precipitation_Window": F.lit(rain_period).cast("int")
    }).cache()

    print("\nWEATHER REVIEW BASED ON WMO 2024:", scope)
    print("Accident records reviewed:", summary["Rows"])
    reviewed.groupBy("Weather_Review_Status").count().orderBy("Weather_Review_Status").show(truncate=False)
    reviewed.select(F.explode(F.concat(
        "Invalid_Value_Reasons",
        "Record_Review_Reasons",
        "Policy_Proxy_Reasons",
        "Context_Review_Reasons"
    )).alias("Reason")).groupBy("Reason").count().orderBy(F.desc("count"), "Reason").show(100, truncate=False)
    return reviewed

def store_duplicates_csv(df, output_path, split_rows=None):
    if split_rows is not None and split_rows < 1:
        raise ValueError("The number of split rows must be positive.")
    if os.path.exists(output_path):
        raise FileExistsError("The following CSV file will not be overwritten:", output_path)

    parts = []
    part_handle = None
    part_count = 0
    part_path = None
    parts_dir = os.path.splitext(output_path)[0] + "_parts"
    if split_rows is not None:
        os.makedirs(parts_dir, exist_ok=False)

    with open(output_path + ".partial", "x", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, quoting=csv.QUOTE_ALL)
        writer.writerow(df.columns)

        for row in df.toLocalIterator(prefetchPartitions=False):
            values = list(row)
            writer.writerow(values)

            if split_rows is not None:
                if part_handle is None:
                    part_path = parts_dir + f"part-{len(parts) + 1:05d}.csv"
                    part_handle = open(part_path + ".partial", "x", newline="", encoding="utf-8")
                    part_writer = csv.writer(part_handle, quoting=csv.QUOTE_ALL)
                    part_writer.writerow(df.columns)
                    pert_count = 0
                part_writer.writerow(values)
                part_count += 1

                if part_count == split_rows:
                    part_handle.close()
                    part_handle = None
                    os.replace(part_path + ".partial", part_path)
                    parts.append({"path": part_path, "records": part_count})

        if part_handle is not None:
            part_handle.close()
            part_handle = None
            os.replace(part_path + ".partial", part_path)
            parts.append({"path": part_path, "records": part_count})

    os.replace(output_path + ".partial", output_path)

    if part_handle is not None:
        part_handle.close()

    return parts

#====================================================================
# SOURCES
#====================================================================
# https://public.wmo.int/sites/default/files/2024-07/Table_Records_02Jul2024.pdf
# https://madis.ncep.noaa.gov/madis_sfc_qc_notes.shtml
# https://www.weather.gov/safety/cold-faqs
# https://www.weather.gov/asos/Visibility.html
# https://www.weather.gov/lmk/humidity
# https://spark.apache.org/docs/latest/api/python/reference/pyspark.sql/functions.html
# https://scikit-learn.org/stable/modules/generated/sklearn.metrics.jaccard_score.html
# https://spark.apache.org/docs/latest/api/python/reference/pyspark.sql/api/pyspark.sql.functions.levenshtein.html
# https://spark.apache.org/docs/latest/api/python/reference/pyspark.sql/api/pyspark.sql.Window.html
# https://spark.apache.org/docs/latest/api/python/reference/pyspark.sql/api/pyspark.sql.DataFrame.toLocalIterator.html
# https://docs.python.org/3/library/csv.html
# https://scikit-learn.org/stable/modules/model_evaluation.html
# https://spark.apache.org/docs/latest/api/python/reference/api/pyspark.ml.classification.RandomForestClassificationModel.html
# https://spark.apache.org/docs/latest/api/python/reference/api/pyspark.ml.regression.RandomForestRegressionModel.html
# https://numpy.org/doc/stable/reference/generated/numpy.ix_.html
# https://matplotlib.org/stable/gallery/images_contours_and_fields/image_annotated_heatmap.html
# https://spark.apache.org/docs/latest/api/python/reference/api/pyspark.ml.functions.vector_to_array.html
# https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.stairs.html
# https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.pcolormesh.html
# https://matplotlib.org/stable/api/_as_gen/matplotlib.colors.LogNorm.html