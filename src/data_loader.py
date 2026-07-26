"""
Downloads and loads the IBM Transactions for Anti Money Laundering (AML) dataset.

Kaggle dataset: ealtman2019/ibm-transactions-for-anti-money-laundering-aml

The dataset ships multiple size/illicit-ratio variants. We use HI-Small
(High Illicit ratio, Small size) because it has enough positive (laundering)
examples to train on, and is small enough to iterate on quickly during
a hackathon.

Usage:
    python src/data_loader.py            # downloads (if needed) + prints a summary
"""

import os
import subprocess
import zipfile
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

load_dotenv()

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
KAGGLE_DATASET = "ealtman2019/ibm-transactions-for-anti-money-laundering-aml"

# The file name inside the dataset for the variant we want.
# If Kaggle's internal naming differs slightly, check DATA_DIR after download
# and update this constant.
TRANSACTIONS_FILENAME = "HI-Small_Trans.csv"


def _ensure_kaggle_credentials():
    """
    The kaggle CLI expects credentials either in ~/.kaggle/kaggle.json
    or in the KAGGLE_USERNAME / KAGGLE_KEY environment variables.
    We support both — if env vars are set (via .env), we export them
    for the kaggle CLI subprocess to pick up.
    """
    username = os.getenv("KAGGLE_USERNAME")
    key = os.getenv("KAGGLE_KEY")
    if username and key:
        os.environ["KAGGLE_USERNAME"] = username
        os.environ["KAGGLE_KEY"] = key
        return

    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    if not kaggle_json.exists():
        raise RuntimeError(
            "No Kaggle credentials found. Either:\n"
            "  1) Set KAGGLE_USERNAME and KAGGLE_KEY in your .env file, or\n"
            "  2) Place your kaggle.json at ~/.kaggle/kaggle.json\n"
        )


def download_dataset(force: bool = False):
    """Downloads and unzips the dataset into DATA_DIR, unless already present."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    target_csv = DATA_DIR / TRANSACTIONS_FILENAME

    if target_csv.exists() and not force:
        print(f"Dataset already present at {target_csv}, skipping download.")
        return target_csv

    _ensure_kaggle_credentials()

    print(f"Downloading {KAGGLE_DATASET} from Kaggle ...")
    subprocess.run(
        [
            "kaggle", "datasets", "download",
            "-d", KAGGLE_DATASET,
            "-p", str(DATA_DIR),
        ],
        check=True,
    )

    # Unzip whatever came down
    for zip_path in DATA_DIR.glob("*.zip"):
        print(f"Extracting {zip_path.name} ...")
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(DATA_DIR)
        zip_path.unlink()  # remove the zip after extracting

    if not target_csv.exists():
        available = list(DATA_DIR.glob("*"))
        raise FileNotFoundError(
            f"Expected {TRANSACTIONS_FILENAME} not found after download.\n"
            f"Files actually present in {DATA_DIR}: {[f.name for f in available]}\n"
            f"Update TRANSACTIONS_FILENAME in data_loader.py to match the real filename."
        )

    return target_csv


def load_transactions(force_download: bool = False) -> pd.DataFrame:
    """Downloads (if needed) and loads the transactions CSV into a DataFrame."""
    csv_path = download_dataset(force=force_download)
    df = pd.read_csv(csv_path)
    return df


if __name__ == "__main__":
    df = load_transactions()
    print("\n--- Dataset summary ---")
    print(f"Shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    if "Is Laundering" in df.columns:
        print(f"Laundering rate: {df['Is Laundering'].mean():.4%}")
    print("\nFirst 3 rows:")
    print(df.head(3))
