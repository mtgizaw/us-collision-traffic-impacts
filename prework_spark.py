import os, pyarrow.parquet as pq
from pathlib import Path
from pyspark.sql import SparkSession, functions as F

spark = SparkSession.builder.appName("prework").getOrCreate()
data = "/scratch/" + os.environ['USER'] + "/cs5644_project/dataset/data"
df = spark.read.parquet(data + "/train-*.parquet")
print("\nUS-ACCIDENTS DATASET")

rows = df.count()
print("Number of rows =", rows)

columns = len(df.columns)
print("Number of columns =", columns)

df.printSchema()

folder = Path(data)
files = sorted(folder.glob("train-*.parquet"))

if not files:
    raise FileNotFoundError("No Parquet files found in " + data)

uncompressed_bytes = 0
rows = 0
columns = 0

for file in files:
    metadata = pq.read_metadata(file)
    rows += metadata.num_rows

    if columns == 0:
        columns = metadata.num_columns
    elif metadata.num_columns != columns:
        raise ValueError("The number of columns does not align with the Parquet file.")

    for i in range(metadata.num_row_groups):
        group = metadata.row_group(i)
        for j in range(group.num_columns):
            uncompressed_bytes += group.column(j).total_uncompressed_size

print("\nUNCOMPRESSED DATASET SIZE")
print("Files =", len(files))
print("Rows =", rows)
print("Columns =", columns)
print("Uncompressed Parquet Data Size =", round((uncompressed_bytes / 1e9),3), "GB")

total_rows = df.count()

sample_df = df.sample(
    withReplacement=False,
    fraction=0.01,
    seed=42,
).toPandas()

sample_rows = len(sample_df)

if sample_rows == 0:
    raise ValueError("No sample rows have been found.")

sample_bytes = sample_df.memory_usage(index=False,deep=True).sum()

estimated_bytes = (sample_bytes / sample_rows) * total_rows

print("\nNUMBER OF SAMPLE BYTES =", sample_bytes)
print("NUMBER OF SAMPLE ROWS =", sample_rows)
print("ESTIMATED PANDAS MEMORY USAGE =", round((estimated_bytes / 1e9),1),"GB")

start_time = F.col("Start_Time").cast("TIMESTAMP_NTZ")
end_time = F.col("End_Time").cast("TIMESTAMP_NTZ")

df = df.withColumn(
    "Incident_Duration",
    F.timestamp_diff("MICROSECOND", start_time, end_time) / round(6e7,1)
)

print("\nSAMPLE DATASET WITH Incident_Duration")
df.select("ID", "Start_Time", "End_Time", "Incident_Duration").show(10)

df = df.withColumns({
    "Hour_Of_Day": F.hour(
        F.col("Start_Time").cast("TIMESTAMP_NTZ")
    ),
    "Day_Of_Week": F.date_format(
        F.col("Start_Time").cast("TIMESTAMP_NTZ"), "EEEE"
    ),
    "Month": F.date_format(
        F.col("Start_Time").cast("TIMESTAMP_NTZ"), "MMMM"
    )
})

print("\nSAMPLE DATASET WITH Hour_Of_Day, Day_Of_Week, AND Month FROM Start_Time")
df.select("ID", "Start_Time", "Hour_Of_Day", "Day_Of_Week", "Month").show(10)

data_v2 = "/scratch/" + os.environ['USER'] + "/cs5644_project/dataset/data_v2"
df = spark.read.parquet(data_v2)
print("\nUS-ACCIDENTS DATASET WITH NEW FEATURES")

rows = df.count()
print("Number of rows =", rows)

columns = len(df.columns)
print("Number of columns =", columns)

df.printSchema()

spark.stop()

#====================================================================
# SOURCES
#====================================================================
# https://spark.apache.org/docs/latest/api/python/reference/pyspark.sql/spark_session.html
# https://docs.python.org/3/library/os.html#os.environ
# https://spark.apache.org/docs/latest/api/python/reference/pyspark.sql/api/pyspark.sql.DataFrameReader.parquet.html
# https://spark.apache.org/docs/latest/api/python/reference/pyspark.sql/dataframe.html
# https://spark.apache.org/docs/latest/api/python/reference/pyspark.sql/api/pyspark.sql.Column.cast.html
# https://spark.apache.org/docs/latest/api/python/reference/pyspark.sql/api/pyspark.sql.functions.timestamp_diff.html
# https://spark.apache.org/docs/latest/api/python/reference/pyspark.sql/api/pyspark.sql.functions.hour.html
# https://spark.apache.org/docs/latest/api/python/reference/pyspark.sql/api/pyspark.sql.functions.date_format.html
# https://spark.apache.org/docs/latest/sql-ref-datetime-pattern.html
# https://arrow.apache.org/docs/20.0/python/parquet.html#inspecting-the-parquet-file-metadata
# https://arrow.apache.org/docs/python/generated/pyarrow.parquet.ColumnChunkMetaData.html
# https://spark.apache.org/docs/latest/api/python/reference/pyspark.sql/api/pyspark.sql.DataFrame.sample.html
# https://stackoverflow.com/questions/18089667/how-to-estimate-how-much-memory-a-pandas-dataframe-will-need
# https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.memory_usage.html
# https://spark.apache.org/docs/latest/sql-ref-datatypes.html
# https://spark.apache.org/docs/4.0.0/api/python/reference/pyspark.sql/api/pyspark.sql.functions.lit.html
# https://spark.apache.org/docs/4.0.1/api/python/reference/pyspark.sql/api/pyspark.sql.DataFrame.filter.html
