"""
Feature engineering for AML detection, built against the real IBM AML
HI-Small schema:

Timestamp | From Bank | Account | To Bank | Account.1 | Amount Received |
Receiving Currency | Amount Paid | Payment Currency | Payment Format |
Is Laundering

Note: 'Account' is the sender account, 'Account.1' is the receiver account
(that's just how this dataset names the two columns — no typo).

Features built here, per transaction, based on the SENDER account's history:
  1. Velocity   — transaction count & amount sum in the trailing 24h window
  2. Structuring — is this amount suspiciously just under a round threshold
                   (classic way to dodge reporting limits)?
  3. Rapid cash-out — did this account receive a similar amount shortly
                       before sending it out again? (layering behavior)

These are combined into a single feature matrix used later by both the
Isolation Forest (unsupervised) and the optional classifier (supervised).
"""

from pathlib import Path

import numpy as np
import pandas as pd

# Round-number thresholds commonly used to test for "structuring"
# (staying just under a reporting limit). Adjust/add if your dataset's
# amounts cluster around different values — check with df['Amount Paid'].describe()
STRUCTURING_THRESHOLDS = [10_000, 5_000, 3_000]
STRUCTURING_BAND = 0.10  # "just under" = within 10% below the threshold

# Rolling window for velocity features
VELOCITY_WINDOW = "24h"

# Max gap between receiving money and sending it back out, to count as
# "rapid cash-out" (a layering red flag)
RAPID_CASHOUT_MAX_HOURS = 24
RAPID_CASHOUT_AMOUNT_TOLERANCE = 0.05  # amounts within 5% of each other


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """Parses timestamp and sorts — required before any time-based features."""
    df = df.copy()
    df["Timestamp"] = pd.to_datetime(df["Timestamp"])
    df = df.sort_values("Timestamp").reset_index(drop=True)
    return df


def add_velocity_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    For each transaction, computes how many transactions the SENDER account
    made, and how much money it moved, in the trailing 24h window.

    High velocity (many transactions, high total, in a short window) is a
    classic red flag for structuring/smurfing.
    """
    df = df.copy()
    df["txn_count_24h"] = 0
    df["txn_amount_sum_24h"] = 0.0

    # Rolling time-window aggregation must be done per account, on a
    # DatetimeIndex sorted ascending.
    for account, group in df.groupby("Account", sort=False):
        g = group.set_index("Timestamp").sort_index()
        rolling_count = g["Amount Paid"].rolling(VELOCITY_WINDOW).count()
        rolling_sum = g["Amount Paid"].rolling(VELOCITY_WINDOW).sum()
        df.loc[group.index, "txn_count_24h"] = rolling_count.values
        df.loc[group.index, "txn_amount_sum_24h"] = rolling_sum.values

    return df


def add_structuring_flag(df: pd.DataFrame) -> pd.DataFrame:
    """
    Flags transactions whose amount sits just under a round reporting
    threshold (e.g. $9,200 when the threshold is $10,000) — a classic
    structuring tactic to dodge automatic reporting.
    """
    df = df.copy()
    df["structuring_flag"] = 0

    for threshold in STRUCTURING_THRESHOLDS:
        lower_bound = threshold * (1 - STRUCTURING_BAND)
        is_in_band = df["Amount Paid"].between(lower_bound, threshold, inclusive="left")
        df["structuring_flag"] = df["structuring_flag"] | is_in_band.astype(int)

    return df


def add_rapid_cashout_flag(df: pd.DataFrame) -> pd.DataFrame:
    """
    Flags transactions where the SENDER account had previously RECEIVED a
    similar amount within the last RAPID_CASHOUT_MAX_HOURS — i.e. money came
    in and went straight back out. This is a hallmark of layering.

    Implementation: for each account, build its "received" events and
    "sent" events as separate time series, then use merge_asof to find,
    for each sent transaction, the most recent received transaction within
    the allowed time window.
    """
    df = df.copy()
    df["rapid_cashout_flag"] = 0

    received = df[["Timestamp", "Account.1", "Amount Received"]].rename(
        columns={"Account.1": "Account", "Amount Received": "received_amount"}
    )
    received = received.sort_values("Timestamp")

    sent = df[["Timestamp", "Account", "Amount Paid"]].copy()
    sent = sent.sort_values("Timestamp")
    sent["orig_index"] = df.sort_values("Timestamp").index

    flagged_indices = []

    for account, sent_group in sent.groupby("Account", sort=False):
        recv_group = received[received["Account"] == account]
        if recv_group.empty:
            continue

        merged = pd.merge_asof(
            sent_group.sort_values("Timestamp"),
            recv_group.sort_values("Timestamp"),
            on="Timestamp",
            direction="backward",
            tolerance=pd.Timedelta(hours=RAPID_CASHOUT_MAX_HOURS),
            suffixes=("", "_recv"),
        )

        amount_matches = (
            (merged["received_amount"] - merged["Amount Paid"]).abs()
            <= merged["Amount Paid"] * RAPID_CASHOUT_AMOUNT_TOLERANCE
        )
        has_recent_receipt = merged["received_amount"].notna()

        matched = merged.loc[has_recent_receipt & amount_matches, "orig_index"]
        flagged_indices.extend(matched.tolist())

    df.loc[flagged_indices, "rapid_cashout_flag"] = 1
    return df


def build_feature_matrix(df: pd.DataFrame, sample_size: int | None = None) -> pd.DataFrame:
    """
    Runs the full feature engineering pipeline.

    Args:
        df: raw transactions dataframe (as returned by data_loader.load_transactions)
        sample_size: if set, randomly samples this many rows FIRST for fast
                      iteration during development. Set to None to run on
                      the full dataset. NOTE: the rapid-cashout and velocity
                      features are account-history-based, so sampling will
                      make them less accurate — use sample_size only for
                      quick pipeline testing, not final results.

    Returns:
        DataFrame with all original columns plus:
            txn_count_24h, txn_amount_sum_24h,
            structuring_flag, rapid_cashout_flag
    """
    if sample_size is not None:
        df = df.sample(n=min(sample_size, len(df)), random_state=42)

    df = preprocess(df)
    df = add_velocity_features(df)
    df = add_structuring_flag(df)
    df = add_rapid_cashout_flag(df)
    return df


if __name__ == "__main__":
    from data_loader import load_transactions

    print("Loading transactions...")
    raw = load_transactions()

    print("Building features on a 50,000-row sample for a quick test run...")
    features = build_feature_matrix(raw, sample_size=50_000)

    print("\n--- Feature summary ---")
    print(features[["txn_count_24h", "txn_amount_sum_24h",
                     "structuring_flag", "rapid_cashout_flag", "Is Laundering"]].describe())

    print("\nFlag rates:")
    print(f"  structuring_flag rate:   {features['structuring_flag'].mean():.4%}")
    print(f"  rapid_cashout_flag rate: {features['rapid_cashout_flag'].mean():.4%}")

    print("\nSample of flagged rows:")
    flagged = features[(features["structuring_flag"] == 1) | (features["rapid_cashout_flag"] == 1)]
    print(flagged.head(5)[["Timestamp", "Account", "Amount Paid",
                            "structuring_flag", "rapid_cashout_flag", "Is Laundering"]])
