"""Stage 0 - distributed ETL (Spark SQL).

raw CSV (HDFS) -> schema enforcement / cleaning -> parquet tables:
  claims            : inpatient U outpatient, joined with beneficiary + provider label (558,211 rows)
                      + the 13 claim-level engineered features (Fourkiotis & Tsadiras, Sec. 3.3)
  provider_features : provider-level aggregation used by Baseline 1 / Novelty 1 (5,410 rows)

Run:  python -m fraud.etl
"""
import time

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from . import config
from .spark_session import get_spark

CHRONIC = [
    "ChronicCond_Alzheimer", "ChronicCond_Heartfailure", "ChronicCond_KidneyDisease",
    "ChronicCond_Cancer", "ChronicCond_ObstrPulmonary", "ChronicCond_Depression",
    "ChronicCond_Diabetes", "ChronicCond_IschemicHeart", "ChronicCond_Osteoporasis",
    "ChronicCond_rheumatoidarthritis", "ChronicCond_stroke",
]
DIAG = [f"ClmDiagnosisCode_{i}" for i in range(1, 11)]
PROC = [f"ClmProcedureCode_{i}" for i in range(1, 7)]

# The 13 engineered claim-level features.
ENGINEERED = [
    "claim_duration_days", "admission_days", "age_at_claim", "is_dead", "n_diagnosis_codes",
    "n_procedure_codes", "n_physicians", "n_chronic_conditions", "total_claim_cost",
    "annual_reimb_total", "annual_deduct_total", "same_attending_operating", "reimb_per_day",
]

# Numeric claim-level columns used by Baseline 2 (flat claim-level schema, Prova).
CLAIM_NUMERIC = [
    "InscClaimAmtReimbursed", "DeductibleAmtPaid", "is_inpatient", "is_male", "Race",
    "renal_disease", "State", "NoOfMonths_PartACov", "NoOfMonths_PartBCov",
    "IPAnnualReimbursementAmt", "IPAnnualDeductibleAmt", "OPAnnualReimbursementAmt",
    "OPAnnualDeductibleAmt", "has_operating_physician", "has_other_physician",
    "has_admit_diag", "has_drg_code",
] + CHRONIC + ENGINEERED


def _read_csv(spark: SparkSession, key: str) -> DataFrame:
    # Everything is read as string, then cast explicitly below (schema enforcement).
    return spark.read.csv(
        f"{config.RAW_DIR}/{config.RAW_FILES[key]}", header=True, inferSchema=False, nullValue="NA"
    )


def load_beneficiary(spark: SparkSession) -> DataFrame:
    b = _read_csv(spark, "beneficiary")
    ints = ["Race", "State", "County", "NoOfMonths_PartACov", "NoOfMonths_PartBCov"]
    amts = ["IPAnnualReimbursementAmt", "IPAnnualDeductibleAmt", "OPAnnualReimbursementAmt", "OPAnnualDeductibleAmt"]
    out = b.select(
        "BeneID",
        F.to_date("DOB").alias("DOB"),
        F.to_date("DOD").alias("DOD"),
        (F.col("Gender").cast("int") == 1).cast("int").alias("is_male"),
        (F.col("RenalDiseaseIndicator") == "Y").cast("int").alias("renal_disease"),
        *[F.col(c).cast("int").alias(c) for c in ints],
        # chronic conditions are coded 1 = yes, 2 = no
        *[(F.col(c).cast("int") == 1).cast("int").alias(c) for c in CHRONIC],
        *[F.col(c).cast("double").alias(c) for c in amts],
    )
    return out


def load_claims_raw(spark: SparkSession) -> DataFrame:
    ip = _read_csv(spark, "inpatient").withColumn("is_inpatient", F.lit(1))
    op = (
        _read_csv(spark, "outpatient")
        .withColumn("is_inpatient", F.lit(0))
        .withColumn("AdmissionDt", F.lit(None).cast("string"))
        .withColumn("DischargeDt", F.lit(None).cast("string"))
        .withColumn("DiagnosisGroupCode", F.lit(None).cast("string"))
    )
    claims = ip.unionByName(op)
    for c in ["ClaimStartDt", "ClaimEndDt", "AdmissionDt", "DischargeDt"]:
        claims = claims.withColumn(c, F.to_date(c))
    for c in ["InscClaimAmtReimbursed", "DeductibleAmtPaid"]:
        claims = claims.withColumn(c, F.col(c).cast("double"))
    return claims


def load_labels(spark: SparkSession) -> DataFrame:
    labels = _read_csv(spark, "labels").select(
        "Provider", (F.col("PotentialFraud") == "Yes").cast("int").alias("label")
    )
    if config.SMOKE:  # deterministic provider sample; every claim of a kept provider is kept
        labels = labels.where(F.abs(F.xxhash64("Provider")) % 100 < config.SMOKE_PROVIDER_PCT)
    return labels


def _count_non_null(cols):
    return sum(F.when(F.col(c).isNotNull(), 1).otherwise(0) for c in cols)


def engineer(claims: DataFrame) -> DataFrame:
    duration = F.datediff("ClaimEndDt", "ClaimStartDt")
    phys = F.array_distinct(F.array_compact(F.array("AttendingPhysician", "OperatingPhysician", "OtherPhysician")))
    df = (
        claims
        .withColumn("claim_duration_days", duration.cast("double"))
        .withColumn("admission_days", F.coalesce(F.datediff("DischargeDt", "AdmissionDt"), F.lit(0)).cast("double"))
        .withColumn("age_at_claim", F.datediff("ClaimStartDt", "DOB") / 365.25)
        .withColumn("is_dead", F.col("DOD").isNotNull().cast("int"))
        .withColumn("n_diagnosis_codes", _count_non_null(DIAG).cast("double"))
        .withColumn("n_procedure_codes", _count_non_null(PROC).cast("double"))
        .withColumn("n_physicians", F.size(phys).cast("double"))
        .withColumn("n_chronic_conditions", sum(F.col(c) for c in CHRONIC).cast("double"))
        .withColumn("total_claim_cost", F.col("InscClaimAmtReimbursed") + F.coalesce(F.col("DeductibleAmtPaid"), F.lit(0.0)))
        .withColumn("annual_reimb_total", F.col("IPAnnualReimbursementAmt") + F.col("OPAnnualReimbursementAmt"))
        .withColumn("annual_deduct_total", F.col("IPAnnualDeductibleAmt") + F.col("OPAnnualDeductibleAmt"))
        .withColumn("same_attending_operating", (F.col("AttendingPhysician").isNotNull() & (F.col("AttendingPhysician") == F.col("OperatingPhysician"))).cast("int"))
        .withColumn("reimb_per_day", F.col("InscClaimAmtReimbursed") / (duration + 1))
        .withColumn("has_operating_physician", F.col("OperatingPhysician").isNotNull().cast("int"))
        .withColumn("has_other_physician", F.col("OtherPhysician").isNotNull().cast("int"))
        .withColumn("has_admit_diag", F.col("ClmAdmitDiagnosisCode").isNotNull().cast("int"))
        .withColumn("has_drg_code", F.col("DiagnosisGroupCode").isNotNull().cast("int"))
    )
    return df


def build_claims(spark: SparkSession) -> DataFrame:
    claims = load_claims_raw(spark)
    bene = load_beneficiary(spark)
    labels = load_labels(spark)
    df = claims.join(bene, "BeneID", "left").join(labels, "Provider", "inner")
    df = engineer(df)
    # Missing-value handling: deductible is the only numeric with real gaps; codes stay null.
    df = df.fillna({"DeductibleAmtPaid": 0.0})
    return df


# Columns the claims network needs (graph features and the deployment batch layer).
GRAPH_COLS = ["ClaimID", "Provider", "BeneID", "AttendingPhysician", "OperatingPhysician", "OtherPhysician", "ClaimStartDt"]


def build_unlabeled_claims(spark: SparkSession) -> DataFrame:
    """Kaggle Test-split claims. They have NO fraud labels and are never trained or evaluated on; they only
    add label-free network context (87.5 % of them share a beneficiary or physician with the Train split)."""
    ip = _read_csv(spark, "test_inpatient").select(*GRAPH_COLS)
    op = _read_csv(spark, "test_outpatient").select(*GRAPH_COLS)
    df = ip.unionByName(op).withColumn("ClaimStartDt", F.to_date("ClaimStartDt"))
    if config.SMOKE:
        df = df.where(F.abs(F.xxhash64("Provider")) % 100 < config.SMOKE_PROVIDER_PCT)
    return df


def provider_aggregates(claims: DataFrame) -> DataFrame:
    """Provider-level profile (Baseline 1 aggregates the claim table to one row per provider)."""
    mean_cols = ENGINEERED + ["is_male", "renal_disease", "NoOfMonths_PartACov", "NoOfMonths_PartBCov",
                              "has_operating_physician", "has_other_physician"] + CHRONIC
    aggs = [
        F.count("*").alias("n_claims"),
        F.sum("is_inpatient").alias("n_inpatient_claims"),
        F.avg("is_inpatient").alias("frac_inpatient"),
        F.countDistinct("BeneID").alias("n_benes"),
        F.countDistinct("AttendingPhysician").alias("n_attending"),
        F.countDistinct("OperatingPhysician").alias("n_operating"),
        F.countDistinct("OtherPhysician").alias("n_other_phys"),
        F.countDistinct("State").alias("n_states"),
        F.countDistinct("County").alias("n_counties"),
        F.countDistinct("DiagnosisGroupCode").alias("n_drg_codes"),
        F.countDistinct("ClmAdmitDiagnosisCode").alias("n_admit_diag"),
        F.countDistinct("ClmDiagnosisCode_1").alias("n_primary_diag"),
        F.sum("InscClaimAmtReimbursed").alias("sum_reimbursed"),
        F.max("InscClaimAmtReimbursed").alias("max_reimbursed"),
        F.stddev("InscClaimAmtReimbursed").alias("std_reimbursed"),
        F.sum("DeductibleAmtPaid").alias("sum_deductible"),
        F.avg("InscClaimAmtReimbursed").alias("mean_reimbursed"),
        F.avg("DeductibleAmtPaid").alias("mean_deductible"),
        F.max("claim_duration_days").alias("max_claim_duration"),
        *[F.avg(c).alias(f"mean_{c}") for c in mean_cols],
        F.first("label").alias("label"),
    ]
    prov = claims.groupBy("Provider").agg(*aggs)
    prov = (
        prov.withColumn("claims_per_bene", F.col("n_claims") / F.col("n_benes"))
        .withColumn("claims_per_attending", F.col("n_claims") / F.greatest(F.col("n_attending"), F.lit(1)))
        .withColumn("reimb_per_bene", F.col("sum_reimbursed") / F.col("n_benes"))
    )
    return prov


def main():
    spark = get_spark("fraud-etl")
    t0 = time.time()
    claims = build_claims(spark)
    claims.repartition(8).write.mode("overwrite").parquet(config.parquet("claims"))
    claims = spark.read.parquet(config.parquet("claims"))
    prov = provider_aggregates(claims)
    prov.coalesce(1).write.mode("overwrite").parquet(config.parquet("provider_features"))
    build_unlabeled_claims(spark).repartition(4).write.mode("overwrite").parquet(config.parquet("claims_unlabeled"))
    u = spark.read.parquet(config.parquet("claims_unlabeled"))
    print(f"unlabeled (Kaggle Test) claims={u.count():,} from {u.select('Provider').distinct().count():,} providers "
          f"(network context only)")

    n = claims.count()
    pos = claims.agg(F.avg("label")).first()[0]
    p = spark.read.parquet(config.parquet("provider_features"))
    print(f"claims rows={n:,}  claim-level fraud share={pos:.3f}")
    print(f"providers={p.count():,}  provider fraud share={p.agg(F.avg('label')).first()[0]:.4f}")
    print(f"provider feature columns={len(p.columns) - 2}")
    print(f"ETL done in {time.time() - t0:.1f}s -> {config.PARQUET_DIR}")
    spark.stop()


if __name__ == "__main__":
    main()
