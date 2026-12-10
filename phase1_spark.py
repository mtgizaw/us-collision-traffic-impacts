import os, math
from numpy import linalg as LA

from pyspark.ml.stat import Correlation
from pyspark.sql import SparkSession, functions as F
from pyspark.ml.feature import Imputer, StringIndexer, OneHotEncoder, VectorAssembler, StandardScaler, PCA
from pyspark.ml.functions import *
from pyspark.ml.regression import RandomForestRegressor
from pyspark.ml.classification import RandomForestClassifier

from phase1_helpers import (
    apply_weather_policy,
    calculate_severity_metrics,
    create_covariance_heatmap,
    create_pearson_heatmaps,
    get_imp_rows,
    plot_pca_matrix,
    run_dup_review,
    screen_records_for_weather
)

#====================================================================
# SETUP
#====================================================================

spark = SparkSession.builder.appName("phase1").getOrCreate()
data_v2 = f"/scratch/{os.environ['USER']}/cs5644_project/dataset/data_v2"

src = data_v2 + "/part-*-ad4597f2-4bc2-4fed-afeb-254d4beaee1c-c000.snappy.parquet"
raw_df = spark.read.parquet(src)
raw_cnt = raw_df.count()

root = f"/scratch/{os.environ['USER']}/cs5644_project"
job_id = os.environ.get("SLURM_JOB_ID")

fig_dir = f"{root}/figures/{job_id}"
if not os.path.exists(fig_dir):
    os.makedirs(fig_dir)

prep_path = f"{root}/dataset/phase1_prepared/{job_id}"
if not os.path.exists(prep_path):
    os.makedirs(prep_path)

weather_df = screen_records_for_weather(
    master_df=raw_df,
    exclude_list=None,
    expected_count=None,
    pressure_type="unknown",
    rain_period=None
)

weather_path = f"{root}/dataset/phase1_weather_review/{job_id}"
policy_df = apply_weather_policy(weather_df)
policy_df.write.mode("overwrite").parquet(weather_path)
print(f"Full weather review saved to: {weather_path}")
policy_df = spark.read.parquet(weather_path)

excl_path = f"{root}/dataset/phase1_exclusion/{job_id}"
policy_df.filter(F.col("Exclude_From_Analysis")).write.mode("overwrite").parquet(excl_path)

outliers_df = spark.read.parquet(excl_path)
ids_to_drop = outliers_df.select("ID")
drop_cnt = ids_to_drop.count()

clean_df = raw_df.join(ids_to_drop, "ID", "left_anti")
clean_cnt = clean_df.count()

if raw_cnt != clean_cnt + drop_cnt:
    raise ValueError("The retained and excluded row counts do not sum up to the original row count.")

print(f"Weather policy exclusions saved to: {excl_path}")

review_cols = policy_df.select(
    "ID",
    "Airport_Code",
    "Weather_Timestamp",
    "Temperature(F)",
    "Wind_Chill(F)",
    "Humidity(%)",
    "Pressure(in)",
    "Visibility(mi)",
    "Wind_Speed(mph)",
    "Precipitation(in)",
    "Weather_Review_Status",
    "Exclude_From_Analysis",
    F.concat_ws("; ", "Exclusion_Reasons").alias("Exclusion_Reasons"),
    F.concat_ws("; ", "Policy_Proxy_Reasons").alias("Policy_Proxy_Reasons"),
    F.concat_ws("; ", "Invalid_Value_Reasons").alias("Invalid_Value_Reasons"),
    F.concat_ws("; ", "Record_Review_Reasons").alias("Record_Review_Reasons"),
    F.concat_ws("; ", "Context_Review_Reasons").alias("Context_Review_Reasons")
)

flagged_df = review_cols.filter(F.col("Weather_Review_Status") != "Not_Flagged")

flagged_csv = weather_path + "_flagged_csv"

flagged_df.orderBy(
    F.col("Temperature(F)").cast("double").desc_nulls_last(),
    F.col("ID")
).coalesce(1).write.mode("overwrite").option("header", True).csv(flagged_csv)

print(f"Flagged records exported =", flagged_df.count())
print("Flagged record CSV saved to:", flagged_csv)

weather_df.unpersist()

df = clean_df
print("\nPREPARING FOR THE MAIN PHASE I ANALYSIS")
print("Input source:", src)
print("Original records =", raw_cnt)
print("Records excluded =", drop_cnt)
print("Records retained after weather screening =", clean_cnt)
print("Figures will be saved to:", fig_dir)
print("Prepared dataset saved to:", prep_path)

#====================================================================
# DATA PREPROCESSING
#====================================================================

#--------------------------------------------------------------------
# Missing Values
#--------------------------------------------------------------------

excluded_cols = [
    "End_Lat", "End_Lng", "Description", "Street", "City",
    "Zipcode", "Timezone", "Airport_Code", "Weather_Timestamp",
    "Civil_Twilight", "Nautical_Twilight", "Astronomical_Twilight"
]
df = df.drop(*excluded_cols)

missing_or = df.filter(F.col("Severity").isNull() | F.col("Incident_Duration").isNull())
missing_and = df.filter(F.col("Severity").isNull() & F.col("Incident_Duration").isNull())

null_counts = df.agg(*[
    F.count(F.when(F.col(c).isNull(), 1)).alias(c)
    for c in df.columns
]).first().asDict()

null_cond = F.lit(False)

print("\nCOLUMNS WITH MISSING VALUES")
for col, cnt in null_counts.items():
    if cnt > 0:
        print(f"{col}: {cnt} nulls")
        null_cond = null_cond | F.col(col).isNull()

rows_with_nulls = df.filter(null_cond)
total_nulls = sum(null_counts.values())

print("\nROWS & CELLS WITH MISSING VALUES")
print("Total rows missing Severity and/or Duration =", missing_or.count() + missing_and.count())
print("Total rows with nulls in all other columns =", rows_with_nulls.count())
print("Total null cells =", total_nulls)

num_features = [
    "Temperature(F)", "Wind_Chill(F)", "Humidity(%)", "Pressure(in)",
    "Visibility(mi)", "Wind_Speed(mph)", "Precipitation(in)"
]

imputer = Imputer()
imputer.setInputCols(num_features)
imputer.setOutputCols([f"{col}_Imputed" for col in num_features])
imputer.setStrategy("median")

imputer_model = imputer.fit(df)

print("\nNUMERICAL FEATURE MEDIANS")
medians = imputer_model.surrogateDF.unpivot(
    ids=[], values=num_features,
    variableColumnName="Feature", valueColumnName="Median"
)
medians.show()

df = imputer_model.transform(df)
for orig, imp in zip(num_features, [f"{col}_Imputed" for col in num_features]):
    df = df.drop(orig).withColumnRenamed(imp, orig)

remaining_num_nulls = df.agg(*[
    F.count(F.when(F.col(c).isNull(), 1)).alias(c)
    for c in df.columns
]).first().asDict()

num_remaining = int(sum(remaining_num_nulls.values()))
num_affected = total_nulls - num_remaining

print("\nREMAINING NULL VALUES AFTER IMPUTATION")
print("Remaining null cells after imputation =", num_remaining)
print("Total cells affected by imputation =", num_affected)

cat_features = ["Wind_Direction", "Weather_Condition", "Sunrise_Sunset"]
original_nulls = num_remaining

df = df.fillna("Unknown", subset=cat_features)

cat_null_counts = df.agg(*[
    F.count(F.when(F.col(c).isNull(), 1)).alias(c)
    for c in df.columns
]).first().asDict()

cat_remaining = sum(cat_null_counts.values())
cat_affected = original_nulls - cat_remaining

print("\nREMAINING NULL VALUES AFTER UNKNOWN CATEGORY INCLUSION")
print("Remaining null cells after unknown category inclusion =", cat_remaining)
print("Total cells affected by unknown category inclusion =", cat_affected)

print("\nTOTAL NULL VALUES REPLACED =", num_affected + cat_affected)

#--------------------------------------------------------------------
# Duplicates
#--------------------------------------------------------------------

dup_review_path = f"{root}/results/phase1_duplicate_review/{job_id}"
dedup_path = f"{root}/dataset/phase1_deduplicated/{job_id}"

audit_log = run_dup_review(
    input_df=clean_df,
    out_path=dup_review_path,
    data_loc=dedup_path,
    target_count=clean_cnt,
    source=src
)

v3_path = audit_log["retained_dataset"]
cleaned_df = spark.read.parquet(v3_path)

rows_in = audit_log["input_records"]
rows_out = cleaned_df.count()
dup_rm_count = audit_log["removed_records"]

if rows_out != audit_log["retained_records"]:
    raise ValueError("Retained dataset differs from the duplicate-removal audit.")
if raw_cnt != drop_cnt + dup_rm_count + rows_out:
    raise ValueError("Weather exclusions, duplicate removals, and retained rows do not add up to the original row count.")

working_df = cleaned_df
working_cnt = rows_out

print("\nRETAINING THE DATASET AFTER DUPLICATE REMOVAL")
print("Retained dataset path:", v3_path)
print("Number of records before duplicate removal =", rows_in)
print("Number of duplicate records removed =", dup_rm_count)
print("Number of records retained =", working_cnt)

working_df = working_df.drop(*excluded_cols)
imputer = imputer.fit(working_df)

print("\nNUMERICAL FEATURE MEDIANS AFTER DUPLICATE REMOVAL")
imputer.surrogateDF.unpivot(
    ids=[],
    values=num_features,
    variableColumnName="Feature",
    valueColumnName="Median"
).show()

df = imputer.transform(working_df)

for feat in num_features:
    df = df.drop(feat).withColumnRenamed(f"{feat}_Imputed", feat)

df = df.fillna("Unknown", subset=cat_features)

#--------------------------------------------------------------------
# Aggregation & Down-Sampling
#--------------------------------------------------------------------

# This part is not necessary for this dataset. Please read my report for details.

#--------------------------------------------------------------------
# Discretization & Encoding
#--------------------------------------------------------------------

onehot_cols = ["Weather_Condition", "Wind_Direction", "Sunrise_Sunset"]

binary_cols = [
    "Amenity", "Bump", "Crossing", "Give Way", "Junction", "No Exit",
    "Railway", "Roundabout", "Station", "Stop", "Traffic_Calming", "Traffic_Signal"
]

ts_col = F.col("Start_Time").cast("TIMESTAMP_NTZ")
day_idx = F.dayofweek(ts_col) - 1
month_idx = F.month(ts_col) - 1

cyclical_features = [
    ("Hour_Of_Day", F.col("Hour_Of_Day"), 24),
    ("Day_Of_Week", day_idx, 7),
    ("Month", month_idx, 12)
]

for fname, fval, cycle_len in cyclical_features:
    angle = 2 * math.pi * (fval / cycle_len)

    df = df.withColumns({
        (fname + "_sin"): F.round(F.sin(angle), 4),
        (fname + "_cos"): F.round(F.cos(angle), 4)
    })

    print("\nENCODING FOR", fname)
    encoding_table = (
        df.select(
            F.col(fname).alias("Original_Value"),
            fval.alias("Cycle_Position"),
            F.round(F.col(fname + "_sin"), 4).alias("Sine"),
            F.round(F.col(fname + "_cos"), 4).alias("Cosine")
        ).distinct().orderBy("Cycle_Position")
    )
    encoding_table.show(30)

print("\nPREVIEW OF DATASET WITH ENCODED Hour_Of_Day")
df.select("ID", "Hour_Of_Day", "Hour_Of_Day_sin", "Hour_Of_Day_cos").orderBy(
    F.substring_index("ID", "-", -1).cast("long")).show(10)

print("\nPREVIEW OF DATASET WITH ENCODED Day_Of_Week")
df.select("ID", "Day_Of_Week", "Day_Of_Week_sin", "Day_Of_Week_cos").orderBy(
    F.substring_index("ID", "-", -1).cast("long")).show(10)

print("\nPREVIEW OF DATASET WITH ENCODED Month")
df.select("ID", "Month", "Month_sin", "Month_cos").orderBy(F.substring_index("ID", "-", -1).cast("long")).show(10)

wind_raw = F.upper(F.trim(F.col("Wind_Direction")))
wind_dir_clean = (
    F.when(
        wind_raw.isNull() | wind_raw.isin("", "UNKNOWN"), "Unknown"
    ).when(wind_raw == "NORTH", "N"
    ).when(wind_raw == "SOUTH", "S"
    ).when(wind_raw == "EAST", "E"
    ).when(wind_raw == "WEST", "W"
    ).when(wind_raw.isin("VAR", "VARIABLE"), "Variable"
    ).when(wind_raw == "CALM", "Calm"
    ).otherwise(wind_raw)
)

df = df.withColumn("Wind_Direction_Standardized", wind_dir_clean)

print("\nSTANDARDIZING WIND DIRECTIONS")
df.select("ID", "Wind_Direction", "Wind_Direction_Standardized").orderBy(
    F.substring_index("ID", "-", -1).cast("long")).show(20, truncate=False)

wind_counts = df.groupBy("Wind_Direction_Standardized").count().orderBy(F.desc("count")).show(20, truncate=False)
print("Accident counts by standardized wind direction =", wind_counts)

unique_wind_dirs = df.select("Wind_Direction_Standardized").distinct().count()
print("Standardized categories =", unique_wind_dirs)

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
    "Dusty": ["Blowing Dust", "Widespread Dust", "Sand", "Blowing Sand", "Sand / Dust Whirlwinds",
              "Sand / Dust Whirls Nearby", "Dust Whirls", "Duststorm"],
    "Hail": ["Hail", "Small Hail"],
    "Squalls": ["Squalls"],
    "Funnel Cloud": ["Funnel Cloud"],
    "Tornado": ["Tornado"],
    "Volcanic Ash": ["Volcanic Ash"],
    "Unknown": ["Unknown", "N/A Precipitation"]
}

weather_str = F.lower(
    F.trim(
        F.regexp_replace(
            F.coalesce(F.col("Weather_Condition"), F.lit("")), r"\s+", " "
        )
    )
)

intensity_label = (
    F.when(weather_str.rlike(r"^light\s+"), F.lit("Light"))
    .when(weather_str.rlike(r"^heavy\s+"), F.lit("Heavy"))
    .otherwise(F.lit("Not specified"))
)

is_windy_flag = weather_str.rlike(r"/\s*windy$").cast("int")
is_nearby_flag = weather_str.rlike(r"\bnearby\b|\bin the vicinity\b").cast("int")

weather_base = F.regexp_replace(weather_str, r"\s*/\s*windy$", "")
weather_base = F.regexp_replace(weather_base, r"^(light|heavy)\s+", "")

lookup_list = []
for broader_cat, orig_vals in weather_groups.items():
    for val in orig_vals:
        lookup_list.append(F.lit(val.lower()))
        lookup_list.append(F.lit(broader_cat))

weather_lookup_map = F.create_map(*lookup_list)

weather_group = (
    F.when(weather_str == "", F.lit("Unknown")
           ).otherwise(
        F.coalesce(
            F.element_at(weather_lookup_map, weather_base),
            F.lit("Unmapped")
        )
    )
)

df = df.withColumns({
    "Weather_Condition_Broader": weather_group,
    "Weather_Intensity": intensity_label,
    "Weather_Windy_Reported": is_windy_flag,
    "Weather_Nearby_Reported": is_nearby_flag
})

print("\nWEATHER GROUPS")
df.select(
    "ID",
    "Weather_Condition",
    "Weather_Condition_Broader"
).distinct().orderBy(F.substring_index("ID", "-", -1).cast("long")).show(20, truncate=False)
df.select(
    "ID",
    "Weather_Intensity",
    "Weather_Windy_Reported",
    "Weather_Nearby_Reported"
).distinct().orderBy(F.substring_index("ID", "-", -1).cast("long")).show(20, truncate=False)

print("\nACCIDENT COUNTS BY WEATHER GROUP")
df.groupBy("Weather_Condition_Broader").count().orderBy(F.desc("count")).show(25, truncate=False)

onehot_cols = [
    "Weather_Condition_Broader",
    "Weather_Intensity",
    "Wind_Direction_Standardized",
    "Sunrise_Sunset"
]

onehot_index_cols = []
onehot_encoded_cols = []
for col_name in onehot_cols:
    onehot_index_cols.append(col_name + "_Index")
    onehot_encoded_cols.append(col_name + "_Encoded")

indexer = StringIndexer(
    inputCols=onehot_cols,
    outputCols=onehot_index_cols,
    stringOrderType="frequencyAsc",
    handleInvalid="error"
)
indexer_model = indexer.fit(df)
indexed_df = indexer_model.transform(df)

encoder = OneHotEncoder(
    inputCols=onehot_index_cols,
    outputCols=onehot_encoded_cols,
    dropLast=True,
    handleInvalid="error"
)
encoder_model = encoder.fit(indexed_df)
categorical_df = encoder_model.transform(indexed_df)

for orig, idx_col, enc_col in zip(onehot_cols, onehot_index_cols, onehot_encoded_cols):
    print("\nENCODING FOR", orig)

    encoding_table = (
        categorical_df.select(
            F.col(orig).alias("Original_Value"),
            F.col(idx_col).alias("Indexed_Value"),
            F.col(enc_col).alias("Encoded_Value")
        )
    )
    encoding_table.show(10, truncate=False)

binary_cols = [
    "Weather_Windy_Reported",
    "Weather_Nearby_Reported",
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

binary_df = categorical_df
for col_name in binary_cols:
    binary_df = binary_df.withColumn(col_name, F.col(col_name).cast("boolean").cast("int"))

print("\nPREVIEW OF NEW VALUES IN BINARY FEATURES")
binary_df.select(*binary_cols).printSchema()
binary_df.select(
    "ID",
    "Weather_Windy_Reported",
    "Crossing",
    "Stop"
).distinct().orderBy(F.substring_index("ID", "-", -1).cast("long")).show(20, truncate=False)

encoded_df = binary_df
print("\nSCHEMA FOR A NEW DATAFRAME WITH ENCODED FEATURES")
encoded_df.printSchema()
df = encoded_df

#--------------------------------------------------------------------
# Variable Transformation
#--------------------------------------------------------------------

weather_cols = [
    "Temperature(F)",
    "Wind_Chill(F)",
    "Humidity(%)",
    "Pressure(in)",
    "Visibility(mi)",
    "Wind_Speed(mph)",
    "Precipitation(in)"
]

bad_exprs = []
for name in weather_cols:
    val = F.col(name)
    bad = val.isNull() | F.isnan(val) | (F.abs(val) == F.lit(float("inf")))
    bad_exprs.append(F.count(F.when(bad, 1)).alias(name))

bad_counts = df.agg(*bad_exprs).first().asDict()

print("\nINVALID VALUES BEFORE STANDARDIZATION")
for name, cnt in bad_counts.items():
    print(f"{name} : {cnt}")

if any(c > 0 for c in bad_counts.values()):
    raise ValueError("Invalid values must be resolved before standardization.")

if df.limit(2).count() < 2:
    raise ValueError("At least two rows are required for standardization.")

vec_assem = VectorAssembler(
    inputCols=weather_cols,
    outputCol="Continuous_Features",
    handleInvalid="error"
)

vec_df = vec_assem.transform(df)

print("\nCONTINUOUS FEATURE VECTOR")
vec_df.select("ID", "Continuous_Features").orderBy(
    F.substring_index("ID", "-", -1).cast("long")
).show(10)

scaler = StandardScaler(
    inputCol="Continuous_Features",
    outputCol="Scaled_Features",
    withMean=True,
    withStd=True
)
scaler_model = scaler.fit(vec_df)

stats = []
for idx, name in enumerate(weather_cols):
    stats.append((
        idx,
        name,
        float(round(scaler_model.mean[idx], 2)),
        float(round(scaler_model.std[idx], 2))
    ))

stats_df = spark.createDataFrame(
    stats,
    ["Vector_Position", "Feature", "Mean", "Standard_Deviation"]
)

print("\nSTANDARDIZATION STATISTICS")
stats_df.orderBy("Vector_Position").show(len(weather_cols))

flat_cols = []
for idx, name in enumerate(weather_cols):
    if scaler_model.std[idx] == 0.0:
        flat_cols.append(name)

if flat_cols:
    print(f"\nCONSTANT FEATURES: {', '.join(flat_cols)}")
else:
    print("\nCONSTANT FEATURES: None")

scaled = scaler_model.transform(vec_df)

print("\nORIGINAL AND STANDARDIZED VECTORS")
scaled.select("ID", "Continuous_Features", "Scaled_Features").orderBy(
    F.substring_index("ID", "-", -1).cast("long")
).show(10)

arr_df = scaled.withColumn("Continuous_Scaled_Array", vector_to_array("Scaled_Features"))

std_features = [f"{name}_Standardized" for name in weather_cols]

out_df = arr_df
for pos, out_name in enumerate(std_features):
    out_df = out_df.withColumn(out_name, F.col("Continuous_Scaled_Array")[pos])

out_df = out_df.drop("Continuous_Scaled_Array")

print("\nSAMPLE DATASET WITH STANDARDIZED VALUES")
out_df.select(
    "ID",
    "Temperature(F)",
    "Temperature(F)_Standardized",
    "Wind_Speed(mph)",
    "Wind_Speed(mph)_Standardized"
).orderBy(
    F.substring_index("ID", "-", -1).cast("long")
).show(10)

verify_exprs = []
for pos, name in enumerate(std_features):
    verify_exprs.extend([
        F.round(F.mean(F.col(name)), 2).alias(f"Mean_{pos}"),
        F.round(F.stddev_samp(F.col(name)), 2).alias(f"StdDev_{pos}")
    ])

verify = out_df.agg(*verify_exprs).first()

verify_rows = []
for pos, orig_name in enumerate(weather_cols):
    verify_rows.append((
        pos,
        orig_name,
        float(verify[f"Mean_{pos}"]),
        float(verify[f"StdDev_{pos}"])
    ))

verified_df = spark.createDataFrame(
    verify_rows,
    ["Vector_Position", "Feature", "Standardized_Mean", "Standardized_StdDev"]
)

print("\nSTANDARDIZATION CHECK")
verified_df.orderBy("Vector_Position").show(len(weather_cols))

df = out_df
print("SCHEMA FOR A NEW STANDARDIZED DATAFRAME BEFORE PCA")
df.printSchema()

#====================================================================
# DIMENSIONALITY REDUCTION & COLLINEARITY
#====================================================================

#--------------------------------------------------------------------
# Principal Component Analysis (PCA)
#--------------------------------------------------------------------

pca = PCA(
    k=len(weather_cols),
    inputCol="Scaled_Features",
    outputCol="PCA_Scores"
)

pca_model = pca.fit(df)
pca_df = pca_model.transform(df)

pc_scores = F.transform(
    vector_to_array("PCA_Scores"),
    lambda value: F.format_number(value, 3)
).alias("PCA_Scores")

print("\nORIGINAL PCA RESULTS")
pca_df.select("ID", pc_scores).orderBy(
    F.substring_index("ID", "-", -1).cast("long")
).show(10, truncate=False)

exp_var = []
var_rows = []
cum_var = 0.0

for value in pca_model.explainedVariance:
    exp_var.append(float(value))

for idx, ratio in enumerate(exp_var):
    cum_var += ratio
    var_rows.append((
        idx + 1,
        round(ratio, 4),
        round(cum_var, 4)
    ))

var_df = spark.createDataFrame(
    var_rows,
    ["Principal_Component", "Explained_Variance_Ratio", "Cumulative_Explained_Variance"]
)

print("\nEXPLAINED VARIANCE RATIOS BY PRINCIPAL COMPONENT")
var_df.orderBy("Principal_Component").show(len(weather_cols))

comp_mat = pca_model.pc
w_rows = []

for feat_idx, feat_name in enumerate(weather_cols):
    weights = []
    for comp_idx in range(len(weather_cols)):
        weights.append(round(float(comp_mat[feat_idx, comp_idx]), 4))
    w_rows.append((feat_idx, feat_name, *weights))

w_cols = ["Vector_Position", "Original_Feature"]
for i in range(len(weather_cols)):
    w_cols.append(f"PC{i + 1}_Weight")

weight_df = spark.createDataFrame(
    w_rows,
    w_cols
)

print("\nFEATURE WEIGHTS IN EACH COMPONENT")
weight_df.orderBy("Vector_Position").show(len(weather_cols))

var_thresh = 0.95
selected_k = len(weather_cols)
cum_var = 0.0

for idx, ratio in enumerate(exp_var):
    cum_var += ratio
    if cum_var >= var_thresh:
        selected_k = idx + 1
        break

print("\nSELECTED K COMPONENT")
print("Original vector dimensions =", len(weather_cols))
print("Selected k =", selected_k)
print("Retained variance =", round(sum(exp_var[:selected_k]), 4))

pca_red = PCA(
    k=selected_k,
    inputCol="Scaled_Features",
    outputCol="PCA_Scores"
)
pca_red_model = pca_red.fit(df)
pca_red_df = pca_red_model.transform(df)

print("\nREDUCED PCA RESULTS")
pca_red_df.select(
    "ID",
    pc_scores
).orderBy(
    F.substring_index("ID", "-", -1).cast("long")
).show(10, truncate=False)

var_arr = np.array(exp_var, dtype=float)
cond_before = np.sqrt(LA.cond(np.diag(var_arr)))
cond_after = np.sqrt(LA.cond(np.diag(var_arr[:selected_k])))

print("\nCONDITION NUMBERS")
print("Condition number before PCA reduction =", round(cond_before, 3))
print("Condition number after PCA reduction =", round(cond_after, 3))

plot_path = f"{fig_dir}/phase1_pca_component_matrix.png"
pca_plot = plot_pca_matrix(
    pca_df=pca_red_df,
    selected_k=selected_k,
    variance_ratios=exp_var,
    output_path=plot_path,
    n_bins=60
)

#--------------------------------------------------------------------
# Random Forest Feature Importance
#--------------------------------------------------------------------

temporal_cols = [
    "Hour_Of_Day_sin", "Hour_Of_Day_cos", "Day_Of_Week_sin",
    "Day_Of_Week_cos", "Month_sin", "Month_cos"
]

categorical_cols = [
    "Weather_Condition_Broader_Encoded", "Weather_Intensity_Encoded",
    "Wind_Direction_Standardized_Encoded", "Sunrise_Sunset_Encoded"
]

all_features = (
    weather_cols + binary_cols + temporal_cols + categorical_cols
)

severity_idx = StringIndexer(
    inputCol="Severity", outputCol="Severity_Label",
    stringOrderType="frequencyDesc", handleInvalid="error"
)

severity_idx_model = severity_idx.fit(df)
severity_idx_df = severity_idx_model.transform(df)

feature_vec = VectorAssembler(
    inputCols=all_features, outputCol="RF_Features",
    handleInvalid="error"
)

feature_vec_df = feature_vec.transform(severity_idx_df)

rf_clf = RandomForestClassifier(
    labelCol="Severity_Label", featuresCol="RF_Features",
    numTrees=100, maxDepth=8, seed=42
)

rf_clf_model = rf_clf.fit(feature_vec_df)
clf_imp = rf_clf_model.featureImportances

attr_schema = feature_vec_df.schema["RF_Features"].metadata["ml_attr"]["attrs"]

clf_imp_rows = get_imp_rows(clf_imp, attr_schema)
clf_imp_df = spark.createDataFrame(
    clf_imp_rows, ["Vector_Position", "Feature", "Importance"]
)

print("\nRANDOM FOREST FEATURE IMPORTANCE FOR SEVERITY")
clf_imp_df.select(
    "Vector_Position", "Feature",
    F.round("Importance", 4).alias("Importance_Score")
).orderBy(
    F.col("Importance_Score").desc(),
    F.col("Vector_Position").asc()
).show(len(clf_imp_rows), truncate=False)

rf_reg = RandomForestRegressor(
    labelCol="Incident_Duration", featuresCol="RF_Features",
    numTrees=100, maxDepth=8, seed=42
)

rf_reg_model = rf_reg.fit(feature_vec_df)
reg_imp = rf_reg_model.featureImportances
reg_imp_rows = get_imp_rows(reg_imp, attr_schema)

reg_imp_df = spark.createDataFrame(
    reg_imp_rows, ["Vector_Position", "Feature", "Importance"]
)

print("\nRANDOM FOREST FEATURE IMPORTANCE FOR INCIDENT DURATION")
reg_imp_df.select(
    "Vector_Position", "Feature",
    F.round("Importance", 4).alias("Importance_Score")
).orderBy(
    F.col("Importance_Score").desc(),
    F.col("Vector_Position").asc()
).show(len(reg_imp_rows), truncate=False)

#--------------------------------------------------------------------
# Variance Inflation Factor (VIF)
#--------------------------------------------------------------------

vec_col = "RF_Features"
meta_info = feature_vec_df.schema[vec_col].metadata["ml_attr"]["attrs"]

attr_list = []
for group in meta_info.values():
    attr_list.extend(group)
attr_list.sort(key=lambda x: x["idx"])

feat_names = [x["name"] for x in attr_list]

corr_mat = Correlation.corr(
    feature_vec_df,
    vec_col,
    method="pearson"
).first()[0].toArray()

n_feats = corr_mat.shape[0]

if len(feat_names) != n_feats or \
   [attr["idx"] for attr in attr_list] != list(range(n_feats)):
    raise ValueError("Feature names do not match the correlation matrix.")

if not np.isfinite(corr_mat).all():
    raise ValueError("The correlation matrix contains constant predictors and/or invalid values.")

corr_mat = (corr_mat + corr_mat.T) / 2.0

if LA.matrix_rank(corr_mat) < n_feats:
    raise ValueError("The correlation matrix is singular, and has duplicate predictors and/or exact linear dependencies.")

inv_mat = LA.solve(corr_mat, np.eye(n_feats))
vif_vals = np.diag(inv_mat)

vif_rows = [(i, name, float(vif_vals[i])) for i, name in enumerate(feat_names)]

vif_df = spark.createDataFrame(vif_rows, ["Vector_Position", "Feature", "VIF"])

print("\nVARIANCE INFLATION FACTORS")
vif_df.orderBy(
    F.col("VIF").desc(),
    F.col("Vector_Position").asc()
).select(
    "Vector_Position",
    "Feature",
    F.round("VIF", 4).alias("VIF_Score")
).show(n_feats, truncate=False)

#====================================================================
# OUTLIERS, STRUCTURE & BALANCE
#====================================================================

#--------------------------------------------------------------------
# Covariance Matrix Heatmap
#--------------------------------------------------------------------

weather_cols = list(weather_cols)
df_input = feature_vec_df.select(*weather_cols)
n_cols = len(weather_cols)

agg_cols = [F.count("*").alias("total_rows")]

for idx, col_name in enumerate(weather_cols):
    val = F.col(col_name)
    is_invalid = val.isNull() | F.isnan(val) | (F.abs(val) == float('inf'))
    agg_cols.append(F.count(F.when(is_invalid, 1)).alias(f"invalid_{idx}"))

for i in range(n_cols):
    for j in range(i, n_cols):
        cov_val = F.covar_samp(
            F.col(weather_cols[i]),
            F.col(weather_cols[j])
        )
        agg_cols.append(cov_val.alias(f"cov_{i}_{j}"))

res = df_input.agg(*agg_cols).first().asDict()
n_records = int(res["total_rows"])

if n_records < 2:
    raise ValueError("Need at least two records for covariance.")
if n_records != feature_vec_df.count():
    raise ValueError("Population mismatch detected.")

for idx, col_name in enumerate(weather_cols):
    if res[f"invalid_{idx}"] > 0:
        raise ValueError(f"Invalid values remain in {col_name}.")

mtx = np.zeros((n_cols, n_cols), dtype=float)

for i in range(n_cols):
    for j in range(i, n_cols):
        val = float(res[f"cov_{i}_{j}"])
        mtx[i, j] = val
        mtx[j, i] = val

if not np.isfinite(mtx).all():
    raise ValueError("Matrix contains infinite values.")

tbl_rows = []
for i, col_name in enumerate(weather_cols):
    row_vals = [col_name]
    for j in range(n_cols):
        row_vals.append(round(float(mtx[i, j]), 6))
    tbl_rows.append(tuple(row_vals))

tbl_df = spark.createDataFrame(
    tbl_rows,
    schema=["Feature"] + weather_cols
)

print("\nSAMPLE COVARIANCE MATRIX OF WEATHER FEATURES")
print("Records used =", n_records)
tbl_df.show(n_cols, truncate=False)

out_path = f"{fig_dir}/phase1_covariance_heatmap.png"
fig_path = create_covariance_heatmap(
    mat=mtx,
    features=weather_cols,
    path=out_path
)
print("Covariance heatmap saved to:", fig_path)

#--------------------------------------------------------------------
# Pearson Correlation Matrix Heatmap
#--------------------------------------------------------------------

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

heatmap_locs = create_pearson_heatmaps(
    corr_mat,
    feat_names,
    fig_dir,
    selected_features=key_features
)

print("\nPEARSON HEATMAPS")
print("Full heatmap saved to:", heatmap_locs["full"])
print("Smaller heatmap saved to:", heatmap_locs["small"])

#--------------------------------------------------------------------
# Class Balance
#--------------------------------------------------------------------

severity_counts = feature_vec_df.groupBy("Severity").count().collect()
counts_dict = {row["Severity"]: row["count"] for row in severity_counts}

if set(counts_dict) != {1, 2, 3, 4}:
    raise ValueError("Severity must be 1, 2, 3, or 4.")

total = sum(counts_dict.values())
num_classes = len(counts_dict)
weights = []

for sev in sorted(counts_dict):
    c = counts_dict[sev]
    w = total / (num_classes * c)

    weights.append((
        int(sev),
        int(c),
        float(w)
    ))

weights_df = spark.createDataFrame(weights, ["Severity", "Class_Count", "Severity_Class_Weight"])

print("\nSEVERITY CLASS COUNTS AND WEIGHTS")
weights_df.orderBy("Severity").show(truncate=False)

weighted_df = feature_vec_df.join(
    F.broadcast(
        weights_df.select("Severity", "Severity_Class_Weight")
    ),
    on="Severity",
    how="left"
)

weighted_rf = rf_clf.copy({
    rf_clf.weightCol: "Severity_Class_Weight"
})
weighted_rf_model = weighted_rf.fit(weighted_df)

idx_map = []
for label in severity_idx_model.labels:
    idx_map.append(int(float(label)))

if len(idx_map) != 4 or set(idx_map) != {1, 2, 3, 4}:
    raise ValueError("The label indexer must contain Severity class of 1 through 4.")

metrics = {}

for model_name, model in [
    ("unweighted", rf_clf_model),
    ("weighted", weighted_rf_model)
]:
    pred_col = model.getPredictionCol()
    pred_rows = model.transform(feature_vec_df).groupBy("Severity", pred_col).count().collect()

    conf_matrix = []

    for row in pred_rows:
        pred = row[pred_col]

        if pred not in (0, 1, 2, 3):
            raise ValueError("The model produced an invalid indexed prediction.")

        pred_severity = idx_map[int(pred)]

        conf_matrix.append((
            int(row["Severity"]),
            pred_severity,
            int(row["count"])
        ))

    metrics[model_name] = calculate_severity_metrics(conf_matrix)

rf_metrics = metrics["unweighted"]
weighted_rf_metrics = metrics["weighted"]

print("\nSEVERITY CLASSIFICATION DIAGNOSTICS")

for title, m in [
    ("Unweighted Random Forest:", rf_metrics),
    ("Weighted Random Forest:", weighted_rf_metrics)
]:
    print("\n", title)
    print("Evaluated records =", m["rows"])
    print("Accuracy =", round(m["accuracy"], 2))
    print("Macro-F1 =", round(m["macro_f1"], 2))

    for sev, observed, precision, recall, f1 in m["metrics_per_class"]:
        print("\nSEVERITY CLASS", sev)
        print("• Observed Records =", observed)
        print("• Predicted Records =", m["predicted_counts"][sev])
        print("• Precision =", round(precision, 2))
        print("• Recall =", round(recall, 2))
        print("• F1 =", round(f1, 2))

#--------------------------------------------------------------------
# Outlier Analysis Using Mahalanobis Distance
#--------------------------------------------------------------------

comps = len(weather_cols)

if comps != 7 or pca_model.getK() != 7:
    raise ValueError("This outlier analysis requires all seven weather components.")

dist_limit = 24.322
raw_scores = vector_to_array("PCA_Scores")
outlier_fields = []
pc_names = []

while comps:
    idx = comps - 1
    col_name = f"Outlier_PC{idx + 1}"
    pc_names.append(col_name)
    outlier_fields.append(raw_scores[idx].alias(col_name))
    comps -= 1

df = pca_df.select("ID", *weather_cols, *outlier_fields).cache()

agg_exprs = [F.count("*").alias("Total_Rows")]

for name in pc_names:
    agg_exprs.extend([
        F.mean(name).alias(name + "_Mean"),
        F.var_samp(name).alias(name + "_Variance")
    ])

stats = df.agg(*agg_exprs).first().asDict()

if stats["Total_Rows"] < 2:
    raise ValueError("At least two records are required.")

d2_val = F.lit(0.0)

for name in pc_names:
    mean_val = stats[name + "_Mean"]
    var_val = stats[name + "_Variance"]

    if mean_val is None or var_val is None or not np.isfinite([mean_val, var_val]).all():
        raise ValueError(f"The mean or variance for {name} is invalid.")

    centered = F.col(name) - F.lit(float(mean_val))
    d2_val = d2_val + (centered * centered / F.lit(float(var_val)))

final_df = df.withColumns({
    "Mahalanobis_D2": d2_val,
    "Outlier_Candidate": F.col("Mahalanobis_D2") > F.lit(dist_limit)
})

print("\nWEATHER OUTLIER SCREENING SUMMARY")
final_df.agg(
    F.count("*").alias("Total_Rows"),
    F.sum(F.col("Outlier_Candidate").cast("long")).alias("Flagged_Rows"),
    F.round(100 * F.avg(F.col("Outlier_Candidate").cast("double")), 4).alias("Flagged_Percent"),
    F.max("Mahalanobis_D2").alias("Maximum_D2")
).withColumns({
    "D2_Cutoff": F.lit(dist_limit),
    "Previously_Excluded_Rows": F.lit(drop_cnt + dup_rm_count),
    "Weather_Policy_Excluded_Rows": F.lit(drop_cnt),
    "Exact_Duplicates_Removed": F.lit(dup_rm_count),
    "Newly_Removed_Rows": F.lit(0)
}).show(truncate=False)

print("\nTOP 20 EXTREME WEATHER OUTLIER CANDIDATES")
final_df.filter(
    F.col("Outlier_Candidate")
).orderBy(
    F.col("Mahalanobis_D2").desc(),
    F.col("ID").asc()
).select(
    "ID",
    F.round("Mahalanobis_D2", 4).alias("Mahalanobis_D2"),
    *weather_cols
).show(20, truncate=False)

df.unpersist()
spark.stop()

#====================================================================
# SOURCES
#====================================================================
# https://docs.python.org/3/library/os.html
# https://spark.apache.org/docs/latest/api/python/reference/pyspark.sql/io.html
# https://spark.apache.org/docs/latest/api/python/reference/pyspark.sql/dataframe.html
# https://spark.apache.org/docs/latest/api/python/reference/pyspark.sql/functions.html
# https://spark.apache.org/docs/latest/ml-features.html
# https://scikit-learn.org/stable/auto_examples/applications/plot_cyclical_feature_engineering.html
# https://spark.apache.org/docs/latest/api/python/reference/api/pyspark.ml.functions.vector_to_array.html
# https://spark.apache.org/docs/latest/api/python/reference/api/pyspark.ml.feature.PCAModel.html
# https://spark.apache.org/docs/latest/ml-classification-regression.html
# https://spark.apache.org/docs/latest/api/python/reference/api/pyspark.ml.stat.Correlation.html
# https://spark.apache.org/docs/latest/api/python/reference/pyspark.sql/functions.html
# https://numpy.org/doc/stable/reference/routines.linalg.html
# https://www.sfu.ca/sasdoc/sashtml/insight/chap40/sect21.htm
# https://scikit-learn.org/stable/modules/generated/sklearn.utils.class_weight.compute_class_weight.html
# https://scikit-learn.org/stable/modules/generated/sklearn.metrics.classification_report.html
# https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.distance.mahalanobis.html
# https://www.itl.nist.gov/div898/handbook/eda/section3/eda3674.htm
# https://towardsdatascience.com/cyclical-encoding-an-alternative-to-one-hot-encoding-for-time-series-features-4db46248ebba/