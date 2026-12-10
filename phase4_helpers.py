import csv, math, numpy as np

from collections import defaultdict

from matplotlib.figure import Figure

from pyspark.ml.feature import VectorAssembler
from pyspark.sql import functions as F
from pyspark.ml.clustering import KMeans
from pyspark.ml.evaluation import ClusteringEvaluator
from pyspark.ml.functions import vector_to_array
from pyspark.ml.stat import Summarizer

from scipy.optimize import linear_sum_assignment

calendar = ["Hour_Of_Day", "Day_Of_Week", "Month"]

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
    name + suffix for name in calendar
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
    req_cols = weather_feat + road_feat + [
        "Start_Time",
        "Wind_Direction",
        "Weather_Condition",
        "Sunrise_Sunset"
    ]

    missing_cols = sorted(set(req_cols) - set(df.columns))

    if missing_cols:
        raise ValueError(f"Missing columns: {missing_cols}")

    time_col = F.expr("try_cast(Start_Time AS TIMESTAMP_NTZ)")

    df = df.withColumns({
        "Accident_Year": F.year(time_col),
        "Hour_Of_Day": F.hour(time_col),
        "Day_Of_Week": F.date_format(time_col, "EEEE"),
        "Month": F.date_format(time_col, "MMMM")
    })

    cyc_list = [
        ("Hour_Of_Day", F.hour(time_col), 24),
        ("Day_Of_Week", F.dayofweek(time_col) - 1, 7),
        ("Month", F.month(time_col) - 1, 12)
    ]

    cyc_features = {}
    for feat_name, pos, period in cyc_list:
        angle = 2 * math.pi * pos / period
        cyc_features[f"{feat_name}_sin"] = F.round(F.sin(angle), 4)
        cyc_features[f"{feat_name}_cos"] = F.round(F.cos(angle), 4)

    df = df.withColumns(cyc_features)

    wind_dir = F.upper(F.trim(F.col("Wind_Direction")))

    wind_std = (
        F.when(wind_dir.isNull() | wind_dir.isin("", "UNKNOWN"), "Unknown")
        .when(wind_dir == "NORTH", "N")
        .when(wind_dir == "SOUTH", "S")
        .when(wind_dir == "EAST", "E")
        .when(wind_dir == "WEST", "W")
        .when(wind_dir.isin("VAR", "VARIABLE"), "Variable")
        .when(wind_dir == "CALM", "Calm")
        .otherwise(wind_dir)
    )

    raw_weather = F.coalesce(F.col("Weather_Condition"), F.lit(""))
    clean_weather = F.lower(F.trim(F.regexp_replace(raw_weather, r"\s+", " ")))

    base_weather = F.regexp_replace(clean_weather, r"\s*/\s*windy$", "")
    base_weather = F.regexp_replace(base_weather, r"^(light|heavy)\s+", "")

    lookup_entries = []
    for grp, descs in weather_groups.items():
        for desc in descs:
            lookup_entries.extend([F.lit(desc.lower()), F.lit(grp)])

    wx_lookup = F.create_map(*lookup_entries)
    wx_group = F.element_at(wx_lookup, base_weather)

    broader_wx = (
        F.when(clean_weather == "", "Unknown")
        .otherwise(F.coalesce(wx_group, F.lit("Unmapped")))
    )

    wx_intensity = (
        F.when(clean_weather.rlike(r"^light\s+"), "Light")
        .when(clean_weather.rlike(r"^heavy\s+"), "Heavy")
        .otherwise("Not specified")
    )

    df = df.withColumns({
        "Wind_Direction_Standardized": wind_std,
        "Sunrise_Sunset": F.coalesce(F.col("Sunrise_Sunset"), F.lit("Unknown")),
        "Weather_Condition_Broader": broader_wx,
        "Weather_Intensity": wx_intensity,
        "Weather_Windy_Reported": clean_weather.rlike(r"/\s*windy$").cast("int"),
        "Weather_Nearby_Reported": clean_weather.rlike(r"\bnearby\b|\bin the vicinity\b").cast("int")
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

def audit_inputs(df, expected_rows, out_dir):
    validations = [
        F.count("*").alias("rows"),
        F.count(
            F.when(F.col("Hour_Of_Day").isNull(), 1)
        ).alias("invalid_start_time")
    ]

    for name in binary_feat:
        value = F.col(name)
        invalid = value.isNull() | ~value.isin(0, 1)

        validations.append(
            F.count(F.when(invalid, 1)).alias(f"invalid_{name}")
        )

    for name in weather_feat:
        value = F.col(name)
        missing = value.isNull() | F.isnan(value)
        infinite = F.abs(value) == float("inf")

        validations.extend([
            F.count(F.when(missing, 1)).alias(f"missing_{name}"),
            F.count(F.when(infinite, 1)).alias(f"infinite_{name}")
        ])

    stats = df.agg(*validations).first().asDict()
    audit_path = out_dir / "input_audit.csv"

    with audit_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(stats))
        writer.writeheader()
        writer.writerow(stats)

    if stats["rows"] != expected_rows:
        raise ValueError(
            f"Expected {expected_rows:,} retained incidents, "
            f"found {stats['rows']:,}."
        )

    failed_checks = {
        name: count
        for name, count in stats.items()
        if name.startswith(("invalid_", "infinite_")) and count > 0
    }

    if failed_checks:
        raise ValueError(f"Invalid clustering inputs: {failed_checks}")

def compare_memberships(scored, k, out_dir):
    counts = scored.groupBy("cluster", "component").count().collect()
    overlap_matrix = np.zeros((k, k), dtype=np.int64)

    for row in counts:
        overlap_matrix[row["cluster"], row["component"]] = row["count"]

    rows, cols = linear_sum_assignment(overlap_matrix, maximize=True)
    match_map = dict(zip(rows, cols))

    probs = vector_to_array("probability")
    ranked = F.sort_array(probs, asc=False)

    memberships = scored.select(
        "cluster",
        probs.alias("probabilities"),
        ranked[0].alias("top_prob"),
        (ranked[0] - ranked[1]).alias("gap")
    )

    metrics = [
        F.avg("top_prob").alias("mean_top_prob"),
        F.avg("gap").alias("mean_gap"),
        F.percentile_approx("gap", 0.5).alias("median_gap")
    ]

    for c in range(k):
        metrics.append(
            F.avg(F.col("probabilities")[c])
            .alias(f"p_mean_{c}")
        )

    summary_data = (
        memberships.groupBy("cluster")
        .agg(*metrics)
        .orderBy("cluster")
        .collect()
    )

    conf_rows, comp_rows = [], []

    for row in summary_data:
        d = row.asDict()
        cluster = d["cluster"]
        cluster_sz = int(overlap_matrix[cluster].sum())

        if not all(math.isfinite(v) for v in d.values()):
            raise ValueError(f"Bad stats for cluster {cluster}")

        conf_rows.append(d)

        for comp in range(k):
            count = int(overlap_matrix[cluster, comp])

            comp_rows.append({
                "cluster": cluster,
                "component": comp,
                "matched": comp == match_map[cluster],
                "incidents": count,
                "hard_pct": 100 * count / cluster_sz,
                "mean_probability": d[f"p_mean_{comp}"]
            })

    write_clustering_csv(out_dir, "kmeans_gmm_memberships", comp_rows)
    write_clustering_csv(out_dir, "gmm_confidence_by_cluster", conf_rows)

    matched = overlap_matrix[rows, cols].sum()
    agreement = matched / overlap_matrix.sum()

    worst_gap_cluster = min(
        conf_rows,
        key=lambda r: r["mean_gap"]
    )

    return {
        "agreement": agreement,
        "cluster_with_smallest_gap": worst_gap_cluster["cluster"],
        "mean_top_two_gap": worst_gap_cluster["mean_gap"]
    }

def distance_contributions(assigned, owners):
    summarizer = Summarizer.metrics("count", "mean", "variance")

    cluster_rows = (
        assigned.groupBy("cluster")
        .agg(summarizer.summary(F.col("features")).alias("stats"))
        .collect()
    )

    stats = [row["stats"] for row in cluster_rows]
    sizes = np.array([item["count"] for item in stats])
    means = np.stack([item["mean"].toArray() for item in stats])
    variances = np.stack([item["variance"].toArray() for item in stats])

    if means.shape[1] != len(owners):
        raise ValueError("Feature length mismatch")

    cohort_mean = np.average(means, axis=0, weights=sizes)

    between_ss = np.sum(sizes[:, None] * (means - cohort_mean) ** 2, axis=0)

    multiple = sizes > 1
    within_ss = np.sum((sizes[multiple, None] - 1) * variances[multiple], axis=0)

    between_by_feature, within_by_feature = defaultdict(float), defaultdict(float)

    for i, name in enumerate(owners):
        between_by_feature[name] += float(between_ss[i])
        within_by_feature[name] += float(within_ss[i])

    total_between, total_within = sum(between_by_feature.values()), sum(within_by_feature.values())

    contributions = []
    for name, between in between_by_feature.items():
        within = within_by_feature[name]

        contributions.append({
            "feature": name,
            "between_ss": between,
            "within_ss": within,
            "between_pct": 100 * between / total_between if total_between else 0.0,
            "within_pct": 100 * within / total_within if total_within else 0.0,
        })

    return sorted(contributions, key=lambda r: r["between_pct"], reverse=True)

def fit_candidates(features, seed):
    evaluator = ClusteringEvaluator(
        featuresCol="features",
        predictionCol="cluster",
        metricName="silhouette",
        distanceMeasure="squaredEuclidean"
    )

    candidates, models = [], {}

    for k in range(2, 11):
        estimator = KMeans(
            k=k,
            seed=seed,
            featuresCol="features",
            predictionCol="cluster",
            initMode="k-means||"
        )

        model = estimator.fit(features)
        summary = model.summary
        cluster_sizes = summary.clusterSizes

        if len(cluster_sizes) != k or min(cluster_sizes) == 0:
            raise ValueError(
                f"Expected {k} occupied clusters; "
                f"observed cluster sizes = {cluster_sizes}"
            )

        silhouette = evaluator.evaluate(summary.predictions)
        wcss = summary.trainingCost

        if not math.isfinite(silhouette) or not math.isfinite(wcss):
            raise ValueError(f"Nonfinite clustering metric at k={k}.")

        candidates.append({
            "k": k,
            "silhouette": silhouette,
            "wcss": wcss,
            "min_cluster": min(cluster_sizes),
            "max_cluster": max(cluster_sizes),
            "cluster_sizes": " ".join(map(str, cluster_sizes))
        })

        models[k] = model

        print(f"• k={k:2d}    silhouette={silhouette:.5f}", flush=True)

    return candidates, models

def plot_silhouette(candidates, best_k, out_dir):
    ks = [r["k"] for r in candidates]
    sil_scores = [r["silhouette"] for r in candidates]

    fig = Figure(figsize=(7, 4.5), layout="constrained")
    ax = fig.subplots()

    ax.plot(ks, sil_scores, marker="o")
    ax.axvline(best_k, color="red", linestyle="--", label=f"Highest silhouette at k={best_k}")

    ax.set(
        title="K-Means Silhouette Analysis",
        xlabel="Number of clusters (k)",
        ylabel="Silhouette score",
        xticks=ks
    )
    ax.legend()

    out_file = out_dir / "silhouette_by_k.png"
    fig.savefig(out_file, dpi=160)
    print("Silhouette plot saved to:", out_file)

def plot_wcss(candidates, final_k, out_dir):
    ks = [r["k"] for r in candidates]
    wcss = [r["wcss"] for r in candidates]

    fig = Figure(figsize=(7, 4.5), layout="constrained")
    ax = fig.subplots()

    ax.plot(ks, wcss, marker="o")
    ax.axvline(final_k, color="red", linestyle="--", label=f"Selected k = {final_k}")

    ax.set(
        title="K-Means Within-Cluster Sum of Squares",
        xlabel="Number of clusters (k)",
        ylabel="Within-cluster sum of squares",
        xticks=ks
    )
    ax.legend()

    out_file = out_dir / "wcss_by_k.png"
    fig.savefig(out_file, dpi=160)
    print("WCSS plot saved to:", out_file)

def prepare_incidents(df):
    df2 = add_fixed_features(df)

    sun_info = F.trim(F.col("Sunrise_Sunset"))

    df2 = df2.withColumn(
        "Sunrise_Sunset",
        F.when(sun_info.isNull() | (sun_info == ""), "Unknown")
        .otherwise(sun_info)
    )

    dur_raw = F.expr("try_cast(Incident_Duration AS DOUBLE)")
    sev_raw = F.expr("try_cast(Severity AS DOUBLE)")

    ok_dur = (dur_raw >= 0) & (dur_raw < float("inf"))
    ok_sev = sev_raw.isin(1, 2, 3, 4)

    return df2.select(
        *weather_feat,
        *binary_feat,
        *temp_feat,
        *calendar,
        *cat_feat,
        F.when(ok_dur, dur_raw).alias("minutes"),
        F.when(ok_sev, sev_raw.cast("int")).alias("severity")
    )

def prepare_vectors(df, out_dir):
    qts = df.approxQuantile(weather_feat, [0.5], 0.001)

    mids = {}
    filled = {}

    for name, vals in zip(weather_feat, qts):
        if not vals:
            raise ValueError(f"No observed measurements available for {name}.")

        median = vals[0]
        val = F.col(name)
        missing = val.isNull() | F.isnan(val)

        mids[name] = median
        filled[name] = F.when(missing, median).otherwise(val)

    direct_fields = binary_feat + temp_feat
    agg_cols = []

    for name, expr in filled.items():
        agg_cols.extend([
            F.avg(expr).alias(f"mean_{name}"),
            F.stddev_samp(expr).alias(f"sd_{name}")
        ])

    for name in direct_fields:
        agg_cols.append(F.stddev_samp(name).alias(f"sd_{name}"))

    for name in cat_feat:
        levels = F.sort_array(F.collect_set(name))
        agg_cols.append(levels.alias(f"levels_{name}"))

    summary_stats = df.agg(*agg_cols).first().asDict()
    coords = []

    for name in weather_feat:
        mean = summary_stats[f"mean_{name}"]
        sd = summary_stats[f"sd_{name}"]

        note = f"median={mids[name]}, mean={mean}, sample_sd={sd}"

        if sd is None or sd == 0:
            coords.append((name, None, "constant", note))
        else:
            standardized = (filled[name] - mean) / sd
            coords.append((name, standardized, "standardized weather", note))

    for name in direct_fields:
        sd = summary_stats[f"sd_{name}"]
        owner = name.rsplit("_", 1)[0] if name in temp_feat else name

        if sd is None or sd == 0:
            coords.append((owner, None, "constant", name))
        else:
            coords.append((owner, F.col(name), "original coordinate", name))

    for name in cat_feat:
        levels = summary_stats[f"levels_{name}"]

        if len(levels) == 1:
            coords.append((name, None, "constant", levels[0]))
            continue

        for j, level in enumerate(levels[1:], start=1):
            earlier = levels[:j]
            scale = math.sqrt(j * (j + 1))

            contrast = (
                F.when(F.col(name).isin(*earlier), 1 / scale)
                .when(F.col(name) == level, -j / scale)
                .otherwise(0.0)
            )

            note = f"{level} vs {', '.join(earlier)}"
            coords.append((name, contrast, "Helmert contrast", note))

    vec_cols = {}
    owners = []
    feature_list = []

    for owner, expr, enc, note in coords:
        idx = None

        if expr is not None:
            idx = len(owners)
            vec_cols[f"coord_{idx}"] = expr
            owners.append(owner)

        feature_list.append({
            "index": idx,
            "feature": owner,
            "encoding": enc,
            "detail": note
        })

    inventory_path = out_dir / "feature_coordinates.csv"

    with inventory_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=["index", "feature", "encoding", "detail"]
        )
        writer.writeheader()
        writer.writerows(feature_list)

    if not vec_cols:
        raise ValueError("All clustering inputs are constant.")

    vec_assembler = VectorAssembler(
        inputCols=list(vec_cols),
        outputCol="features"
    )

    with_coords = df.withColumns(vec_cols)
    prepared = vec_assembler.transform(with_coords).select(*df.columns, "features")

    return prepared, owners

def profile_clusters(assigned, out_dir):
    agg_cols = [
        F.count("*").alias("incidents"),
        F.count("minutes").alias("valid_durations"),
        F.count("severity").alias("valid_severities"),
        F.percentile_approx("minutes", [0.25, 0.50, 0.75]).alias("quartiles"),
    ]

    for level in range(1, 5):
        agg_cols.append((100 * F.avg((F.col("severity") == level).cast("int"))).alias(f"severity_{level}_pct"))

    for name in weather_feat:
        value = F.col(name)
        observed = F.when(value.isNotNull() & ~F.isnan(value), value)

        agg_cols.extend([
            F.percentile_approx(observed, 0.50).alias(f"{name}_median"),
            F.count(observed).alias(f"{name}_observed"),
        ])

    for name in binary_feat:
        agg_cols.append((100 * F.avg(name)).alias(f"{name}_pct"))

    summary_data = (
        assigned.rollup("cluster")
        .agg(*agg_cols)
        .orderBy("cluster")
        .collect()
    )

    profiles = []
    for row_data in summary_data:
        r = row_data.asDict()

        if r["cluster"] is None:
            r["cluster"] = "all"

        quartiles = r.pop("quartiles", [None, None, None])
        r["duration_q1_min"] = quartiles[0]
        r["duration_q3_min"] = quartiles[2]
        r["duration_median_min"] = quartiles[1]

        profiles.append(r)

    all_cluster = next((x for x in profiles if x["cluster"] == "all"), None)
    total_incidents = all_cluster["incidents"]

    size_by_cluster = {}
    for row_data in profiles:
        row_data["cohort_pct"] = 100 * row_data["incidents"] / total_incidents
        size_by_cluster[row_data["cluster"]] = row_data["incidents"]

    write_clustering_csv(out_dir, "cluster_profiles", profiles)

    breakdowns = []
    top_feat = {}

    for name in calendar + cat_feat:
        group_counts = (
            assigned.groupBy("cluster", name)
            .count()
            .orderBy("cluster", name)
            .collect()
        )

        all_counts = defaultdict(int)
        for row_data in group_counts:
            all_counts[row_data[name]] = all_counts[row_data[name]] + row_data["count"]

        for row_data in group_counts:
            cluster = row_data["cluster"]
            value = row_data[name]
            count = row_data["count"]

            entry = {
                "cluster": cluster,
                "feature": name,
                "value": value,
                "incidents": count,
                "cluster_pct": 100 * count / size_by_cluster[cluster],
                "cohort_pct": 100 * all_counts[value] / total_incidents,
            }

            breakdowns.append(entry)

            key = (cluster, name)
            if key not in top_feat or count > top_feat[key]["incidents"]:
                top_feat[key] = entry

    write_clustering_csv(out_dir, "calendar_weather_distributions", breakdowns)

    summary_notes = []
    for row_data in profiles:
        cluster = row_data["cluster"]
        if cluster == "all":
            continue

        weather = top_feat[cluster, "Weather_Condition_Broader"]
        hour = top_feat[cluster, "Hour_Of_Day"]

        road = max(
            road_feat,
            key=lambda name: abs(row_data[f"{name}_pct"] - all_cluster[f"{name}_pct"]),
        )

        details = [
            f"\n• Most frequent weather was {weather['value']} "
            f"({weather['cluster_pct']:.1f}% vs {weather['cohort_pct']:.1f}% overall)",

            f"\n• Most frequent start hour was {hour['value']:02d}:00 "
            f"({hour['cluster_pct']:.1f}% vs {hour['cohort_pct']:.1f}% overall)",

            f"\n• {road} was present in {row_data[f'{road}_pct']:.1f}% "
            f"vs {all_cluster[f'{road}_pct']:.1f}% overall",
        ]

        if row_data["valid_durations"]:
            details.append(
                f"\n• Median recorded duration was {row_data['duration_median_min']:g} minutes"
            )

        if row_data["valid_severities"]:
            high_pct = row_data["severity_3_pct"] + row_data["severity_4_pct"]
            details.append(f"\n• Severity was 3 or 4 in {high_pct:.1f}% of valid records")

        heading = f"Cluster {cluster} ({row_data['incidents']:,} incidents)"
        summary_notes.append(heading + ": " + ", ".join(details) + ".")

    return summary_notes

def select_k(candidates, best_candidate):
    start_val = candidates[0]
    end_val = candidates[-1]

    diff_k = end_val["k"] - start_val["k"]
    drop_wcss = start_val["wcss"] - end_val["wcss"]

    best_k = best_candidate["k"]
    best_score = best_candidate["silhouette"]

    if drop_wcss <= 0:
        for row in candidates:
            row["elbow_gap"] = None
        return best_k

    for row in candidates:
        relative_k = (row["k"] - start_val["k"]) / diff_k
        relative_drop = (start_val["wcss"] - row["wcss"]) / drop_wcss

        row["elbow_gap"] = relative_drop - relative_k

    elbow = max(candidates[1:-1], key=lambda row: row["elbow_gap"])

    elb_k = elbow["k"]
    elb_gap = elbow["elbow_gap"]
    score_diff = best_score - elbow["silhouette"]

    if elb_gap < 0.05:
        optimal_k = best_k
    elif score_diff > 0.02:
        optimal_k = best_k
    else:
        optimal_k = elb_k

    print("\nWCSS Analysis")
    print(f"• Peak silhouette: {best_score:.5f} at k={best_k}")
    print(f"• Largest interior WCSS bend: k={elb_k}")
    print(f"• Normalized gap={elb_gap:.4f}")
    print(f"• Silhouette={elbow['silhouette']:.5f}")
    print(f"• Selected k={optimal_k}")

    return optimal_k

def write_clustering_csv(out_dir, name, rows):
    csv_path = out_dir / f"{name}.csv"

    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

#====================================================================
# SOURCES
#====================================================================
# https://spark.apache.org/docs/latest/api/python/reference/pyspark.sql/functions.html
# https://scikit-learn.org/stable/auto_examples/applications/plot_cyclical_feature_engineering.html
# https://spark.apache.org/docs/latest/api/python/reference/pyspark.sql/api/pyspark.sql.DataFrame.approxQuantile.html
# https://spark.apache.org/docs/latest/api/python/reference/api/pyspark.ml.feature.VectorAssembler.html
# https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.helmert.html
# https://spark.apache.org/docs/latest/api/python/reference/api/pyspark.ml.clustering.KMeans.html
# https://spark.apache.org/docs/latest/api/python/reference/api/pyspark.ml.clustering.KMeansSummary.html
# https://spark.apache.org/docs/latest/api/python/reference/api/pyspark.ml.evaluation.ClusteringEvaluator.html
# https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.linear_sum_assignment.html
# https://spark.apache.org/docs/latest/api/python/reference/api/pyspark.ml.stat.Summarizer.html
# https://www.itl.nist.gov/div898/handbook/prc/section4/prc431.htm
# https://spark.apache.org/docs/latest/api/python/reference/pyspark.sql/api/pyspark.sql.DataFrame.rollup.html
# https://matplotlib.org/stable/api/_as_gen/matplotlib.figure.Figure.html
# https://docs.python.org/3/library/csv.html#csv.DictWriter