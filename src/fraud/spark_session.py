import os
import shutil
import tempfile
from pathlib import Path

from pyspark.sql import SparkSession

from . import config


def _package_zip() -> str:
    """Zip the `fraud` package so executors on a real cluster can import it."""
    pkg_dir = Path(__file__).resolve().parent
    out = Path(tempfile.gettempdir()) / f"fraud_pkg_{os.getpid()}"
    return shutil.make_archive(str(out), "zip", root_dir=pkg_dir.parent, base_dir=pkg_dir.name)


def get_spark(app: str, graphframes: bool = False, extra_conf: dict | None = None) -> SparkSession:
    b = (
        SparkSession.builder.appName(app)
        .master(config.SPARK_MASTER)
        .config("spark.driver.memory", config.SPARK_DRIVER_MEMORY)
        .config("spark.sql.shuffle.partitions", "16")
        .config("spark.sql.execution.arrow.pyspark.enabled", "true")
        .config("spark.sql.adaptive.enabled", "true")
        .config("spark.ui.showConsoleProgress", "false")
        .config("spark.python.worker.reuse", "true")
    )
    if graphframes:
        b = b.config("spark.jars.packages", config.GRAPHFRAMES_PACKAGE)
    if os.environ.get("FRAUD_IVY_DIR"):  # optional Maven/Ivy jar cache location
        b = b.config("spark.jars.ivy", os.environ["FRAUD_IVY_DIR"])
    for k, v in (extra_conf or {}).items():
        b = b.config(k, v)
    spark = b.getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    spark.sparkContext.setCheckpointDir(config.CHECKPOINT_DIR)
    if not config.SPARK_MASTER.startswith("local"):
        spark.sparkContext.addPyFile(_package_zip())
    return spark
