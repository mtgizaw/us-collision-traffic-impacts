import os

from pathlib import Path

from pyspark import StorageLevel
from pyspark.sql import SparkSession
from pyspark.ml.clustering import GaussianMixture

from phase4_helpers import (
    audit_inputs,
    compare_memberships,
    distance_contributions,
    fit_candidates,
    plot_silhouette,
    plot_wcss,
    prepare_incidents,
    prepare_vectors,
    profile_clusters,
    select_k,
    write_clustering_csv
)

#====================================================================
# SETUP AND PREPROCESSING
#====================================================================

spark = SparkSession.builder.appName("phase4").getOrCreate()

base = Path("/scratch") / os.environ["USER"] / "cs5644_project"
job_id = os.environ.get("SLURM_JOB_ID")

input_path = base / "dataset" / "phase1_deduplicated" / "9107102" / "retained"
outdir = base / "results" / "phase4_clustering" / job_id

outdir.mkdir(parents=True, exist_ok=False)

target = 7_584_511
seed = 5644

print("Phase IV input:", input_path)
print("Results directory:", outdir)

raw = spark.read.parquet(str(input_path))
cleaned = prepare_incidents(raw).persist(StorageLevel.MEMORY_AND_DISK)
audit_inputs(cleaned, target, outdir)

vecs, dims = prepare_vectors(cleaned, outdir)
vecs = vecs.persist(StorageLevel.MEMORY_AND_DISK)

got = vecs.count()

if got != target:
    raise ValueError(
        f"Expected {target:,} incidents after preprocessing; "
        f"found {got:,}."
    )

cleaned.unpersist()

print("Incidents available for clustering:", f"{got:,}")
print("Coordinates in the clustering vector:", len(dims))

feat = vecs.select("features").persist(StorageLevel.MEMORY_AND_DISK)

#====================================================================
# K-MEANS
#====================================================================

#--------------------------------------------------------------------
# Silhouette Analysis
#--------------------------------------------------------------------

k_list, mods = fit_candidates(feat, seed)

best = max(k_list, key=lambda row: row["silhouette"])
k_best = best["k"]
sil_best = best["silhouette"]

print("\nSILHOUETTE ANALYSIS")
print(f"Highest silhouette score: {sil_best:.5f} at k={k_best}")

plot_silhouette(k_list, k_best, outdir)

#--------------------------------------------------------------------
# Within-Cluster Sum of Squares
#--------------------------------------------------------------------

final_k = select_k(k_list, best)

print("\nWITHIN-CLUSTER SUM OF SQUARES")
print(f"{'k':>3}  {'WCSS':>18}  {'Silhouette':>12}")

for row in k_list:
    print(
        f"{row['k']:>3}  "
        f"{row['wcss']:>18,.2f}  "
        f"{row['silhouette']:>12.5f}"
    )

write_clustering_csv(outdir, "kmeans_candidates", k_list)
plot_wcss(k_list, final_k, outdir)

chosen_model = mods[final_k]
labeled = chosen_model.transform(vecs).persist(StorageLevel.MEMORY_AND_DISK)

#====================================================================
# GAUSSIAN MIXTURE MODEL
#====================================================================

print("\nGAUSSIAN MIXTURE MODEL")
print(f"Fitting {final_k} components on {got:,} incidents", flush=True)

gauss = GaussianMixture(
    k=final_k,
    seed=seed,
    featuresCol="features",
    predictionCol="component",
    probabilityCol="probability",
)

gauss_model = gauss.fit(feat)
gauss_sum = gauss_model.summary

feat.unpersist()

fit_info = {
    "k": final_k,
    "seed": seed,
    "iterations": gauss_sum.numIter,
    "max_iterations": gauss.getMaxIter(),
    "log_likelihood": gauss_sum.logLikelihood,
    "weights": " ".join(str(w) for w in gauss_model.weights),
}

write_clustering_csv(outdir, "gmm_fit", [fit_info])

print(f"• EM iterations: {gauss_sum.numIter}")
print(f"• Training log-likelihood: {gauss_sum.logLikelihood:,.2f}")

if gauss_sum.numIter == gauss.getMaxIter():
    print("The GMM reached its iteration limit.")

joined = (
    gauss_model.transform(labeled.select("features", "cluster"))
    .select("cluster", "component", "probability")
    .persist(StorageLevel.MEMORY_AND_DISK)
)

diffs = compare_memberships(joined, final_k, outdir)

lines = [
    f"• Matched assignment agreement: {diffs['agreement']:.1%}",
    f"• Cluster with the smallest mean gap: {diffs['cluster_with_smallest_gap']}",
    f"• Mean gap for that cluster: {diffs['mean_top_two_gap']:.3f}",
]

print("\nK-MEANS AND GMM COMPARISON")
print("\n".join(lines))

joined.unpersist()

#====================================================================
# SELECTED CLUSTER INTERPRETATION
#====================================================================

contrib = distance_contributions(labeled, dims)
write_clustering_csv(outdir, "feature_distance_contributions", contrib)

notes = profile_clusters(labeled, outdir)

top_contrib = contrib[0]
feat_note = (
    f"• {top_contrib['feature']} accounted for "
    f"{top_contrib['between_pct']:.1f}% of between-cluster squared distance."
)

obs = [*lines, feat_note, *notes]

print("\nSELECTED CLUSTER INTERPRETATION")
print("\n".join(obs))

obs_path = outdir / "observations.txt"
obs_path.write_text("\n".join(obs) + "\n", encoding="utf-8")

labeled.unpersist()
vecs.unpersist()

spark.stop()

#====================================================================
# SOURCES
#====================================================================
# https://spark.apache.org/docs/latest/sql-data-sources-parquet.html
# https://spark.apache.org/docs/latest/api/python/reference/pyspark.sql/api/pyspark.sql.DataFrame.persist.html
# https://spark.apache.org/docs/latest/api/python/reference/pyspark.sql/api/pyspark.sql.DataFrame.approxQuantile.html
# https://spark.apache.org/docs/latest/api/python/reference/api/pyspark.ml.feature.VectorAssembler.html
# https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.helmert.html
# https://spark.apache.org/docs/latest/api/python/reference/api/pyspark.ml.clustering.KMeans.html
# https://spark.apache.org/docs/latest/api/python/reference/api/pyspark.ml.evaluation.ClusteringEvaluator.html
# https://spark.apache.org/docs/latest/api/python/reference/api/pyspark.ml.clustering.KMeansSummary.html
# https://spark.apache.org/docs/latest/api/python/reference/api/pyspark.ml.clustering.GaussianMixture.html
# https://spark.apache.org/docs/latest/api/python/reference/api/pyspark.ml.clustering.GaussianMixtureSummary.html
# https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.linear_sum_assignment.html
# https://spark.apache.org/docs/latest/api/python/reference/api/pyspark.ml.stat.Summarizer.html
# https://spark.apache.org/docs/latest/api/python/reference/pyspark.sql/api/pyspark.sql.DataFrame.rollup.html