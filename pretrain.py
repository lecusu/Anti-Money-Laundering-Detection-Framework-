"""
Guardian-Sleuth: Pre-Training Script
======================================
Run ONCE before demo to:
  1. Load PaySim + NCUA data into DuckDB
  2. Mine overlapping-window AML hyperedges (funnels, chains, k-cores)
  3. Train FLHR-MCL (Transformer+BiLSTM + Directed GNN + HGNN + HGBT classifier)
  4. Score every account in the loaded dataset
  5. Save model artifacts to data/artifacts/ for instant app startup

Usage:
    python3 pretrain.py

Takes ~3-8 minutes depending on machine. Run once; the app then loads in <5s.
"""

import json
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))

from core.data_manager import DataManager, PAYSIM_PATH, _STAT_FEATURE_NAMES
from core.models import AMLPipeline, generate_flags
from core.topology import build_hyperedges

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

ARTIFACT_DIR  = "data/artifacts"
PAYSIM_CSV    = PAYSIM_PATH          # data/paysim.csv
MAX_ROWS      = 60_000               # rows from PaySim — fast demo pre-training
TRAIN_ACCTS   = 2_000               # accounts fed to the graph branches
SCORE_ACCTS   = 6_000               # accounts to score and write to DuckDB
EPOCHS        = 30                  # contrastive pre-training epochs (fast for demo)


def load_paysim_stratified(csv_path: str, max_rows: int) -> pd.DataFrame:
    """
    Load PaySim keeping ALL fraud rows + a random sample of non-fraud
    so the classifier sees enough positive examples.
    """
    log.info("Reading PaySim CSV (this may take ~30s for the full 6M-row file)…")
    df = pd.read_csv(csv_path)

    fraud  = df[df["isFraud"] == 1]
    normal = df[df["isFraud"] == 0].sample(
        n=min(max_rows - len(fraud), max_rows),
        random_state=42,
    )
    out = pd.concat([fraud, normal], ignore_index=True).sample(frac=1, random_state=42)
    log.info("Loaded %d rows (%d fraud, %d normal)", len(out), len(fraud), len(normal))
    return out


def main() -> None:
    t0 = time.time()
    os.makedirs("data/artifacts", exist_ok=True)

    # ------------------------------------------------------------------
    # 1. Load data
    # ------------------------------------------------------------------
    log.info("=== Step 1/5: Loading data ===")
    dm = DataManager()

    raw_df = load_paysim_stratified(PAYSIM_CSV, MAX_ROWS)

    # Rename PaySim columns to schema
    raw_df = raw_df.rename(columns={
        "type": "tx_type",
        "nameOrig": "account_from",
        "nameDest": "account_to",
        "isFraud": "is_fraud",
    })
    from core.data_manager import _steps_to_timestamps
    raw_df["timestamp"] = _steps_to_timestamps(raw_df["step"])
    raw_df["tx_id"] = [f"TX{i:08d}" for i in range(len(raw_df))]
    raw_df["is_fraud"] = raw_df["is_fraud"].astype(bool)

    keep = ["tx_id", "account_from", "account_to", "timestamp", "amount", "tx_type", "is_fraud"]
    tx_df = raw_df[[c for c in keep if c in raw_df.columns]].copy()

    dm.con.execute("DELETE FROM transactions")
    dm.con.execute("INSERT INTO transactions SELECT * FROM tx_df")
    count = dm.con.execute("SELECT COUNT(*) FROM transactions").fetchone()[0]
    log.info("Loaded %d transactions into DuckDB", count)

    dm.load_macro()
    log.info("NCUA macro data loaded")

    # ------------------------------------------------------------------
    # 2. Build hyperedges
    # ------------------------------------------------------------------
    log.info("=== Step 2/5: Mining AML topologies ===")
    hyperedges_by_account, all_hyperedges = build_hyperedges(tx_df)

    # Persist hyperedges to DuckDB
    dm.con.execute("DELETE FROM cliques")
    if all_hyperedges:
        rows = [
            (
                edge["hyperedge_id"],
                edge["window_start"],
                edge["window_end"],
                json.dumps(edge["members"]),
                edge["size"],
            )
            for edge in all_hyperedges
        ]
        dm.con.executemany("INSERT INTO cliques VALUES (?, ?, ?, ?, ?)", rows)
    log.info("Persisted %d hyperedges to DuckDB", len(all_hyperedges))

    # ------------------------------------------------------------------
    # 3. Build feature matrices for training accounts
    # ------------------------------------------------------------------
    log.info("=== Step 3/5: Building features ===")

    # Prioritise: fraud accounts + topology members + random sample
    fraud_accounts = list(tx_df[tx_df["is_fraud"]]["account_from"].unique())
    all_accounts = list(set(tx_df["account_from"].tolist() + tx_df["account_to"].tolist()))

    # Build balanced training set: up to half fraud, rest normal
    np.random.seed(42)
    n_fraud = min(len(fraud_accounts), TRAIN_ACCTS // 2)
    fraud_sample = list(np.random.choice(fraud_accounts, n_fraud, replace=False))
    fraud_sample_set = set(fraud_sample)
    n_normal = TRAIN_ACCTS - n_fraud
    normal_candidates = [a for a in all_accounts if a not in fraud_sample_set]
    np.random.shuffle(normal_candidates)
    normal_sample = normal_candidates[:n_normal]
    train_accounts = fraud_sample + normal_sample
    np.random.shuffle(train_accounts)
    log.info("Training on %d accounts (%d fraud, %d normal)",
             len(train_accounts), n_fraud, len(normal_sample))

    # Only the *initiating* sender is the fraudster — receivers are often innocent merchants
    fraud_set = set(tx_df.loc[tx_df["is_fraud"], "account_from"].unique())

    log.info("  Batch-fetching features for %d accounts…", len(train_accounts))
    bundles = dm.build_node_features_batch(train_accounts)

    stat_rows, temp_rows, tx_counts, labels = [], [], [], []
    for aid in train_accounts:
        b = bundles[aid]
        stat_rows.append(np.array(
            [b["stat_features"].get(f, 0.0) for f in _STAT_FEATURE_NAMES], dtype=np.float32
        ))
        temp_rows.append(b["temporal_seq"])
        tx_counts.append(b["tx_count"])
        labels.append(int(aid in fraud_set))

    stat_matrix   = np.vstack(stat_rows)
    temporal_seqs = np.stack(temp_rows, axis=0)
    tx_count_arr  = np.array(tx_counts, dtype=np.float32)
    labels_arr    = np.array(labels, dtype=np.int32)

    train_account_set = set(train_accounts)
    flat_hyperedges = [
        edge for edge in all_hyperedges
        if train_account_set.intersection(edge["members"])
    ]
    log.info("Labels: %d fraud / %d normal", labels_arr.sum(), (labels_arr == 0).sum())

    # ------------------------------------------------------------------
    # 4. Train
    # ------------------------------------------------------------------
    log.info("=== Step 4/5: Training FLHR-MCL (%d epochs) ===", EPOCHS)
    pipeline = AMLPipeline(device="cpu", epochs=EPOCHS, hidden_dim=64, lr=0.1)
    metrics = pipeline.fit(
        account_ids=train_accounts,
        stat_matrix=stat_matrix,
        temporal_seqs=temporal_seqs,
        tx_counts=tx_count_arr,
        tx_df=tx_df,
        hyperedges=flat_hyperedges,
        labels=labels_arr,
    )
    log.info("Training complete. CV F1=%.4f  |  Test(20%%) Acc=%.4f  F1=%.4f  AUC=%.4f",
             metrics.get("train_cv_f1", metrics.get("avg_f1", 0)),
             metrics.get("test_accuracy", 0),
             metrics.get("test_f1", 0),
             metrics.get("test_auc", 0))

    # ------------------------------------------------------------------
    # 5. Score all accounts + persist
    # ------------------------------------------------------------------
    log.info("=== Step 5/5: Scoring accounts ===")

    # Score a balanced mix: all fraud + random sample of normal accounts
    np.random.seed(123)
    normal_pool = [a for a in all_accounts if a not in fraud_set]
    np.random.shuffle(normal_pool)
    n_score_fraud = min(len(fraud_accounts), SCORE_ACCTS // 3)
    n_score_normal = SCORE_ACCTS - n_score_fraud
    score_accounts = list(np.random.choice(fraud_accounts, n_score_fraud, replace=False)) + \
                     normal_pool[:n_score_normal]
    np.random.shuffle(score_accounts)
    log.info("Scoring %d accounts…", len(score_accounts))

    # Batch feature fetch for scoring (2 queries instead of 20 000+)
    log.info("  Batch-fetching features for %d accounts…", len(score_accounts))
    score_bundles = dm.build_node_features_batch(score_accounts)

    valid_score_accounts = [a for a in score_accounts if score_bundles[a]["tx_count"] > 0]
    s_stat = np.vstack([
        np.array([score_bundles[a]["stat_features"].get(f, 0.0) for f in _STAT_FEATURE_NAMES],
                 dtype=np.float32)
        for a in valid_score_accounts
    ])
    s_temp = np.stack([score_bundles[a]["temporal_seq"] for a in valid_score_accounts], axis=0)
    s_txc  = np.array([score_bundles[a]["tx_count"] for a in valid_score_accounts], dtype=np.float32)

    score_hyperedges = [
        edge for edge in all_hyperedges
        if set(valid_score_accounts).intersection(edge["members"])
    ]
    scores = pipeline.predict(
        account_ids=valid_score_accounts,
        stat_matrix=s_stat,
        temporal_seqs=s_temp,
        tx_counts=s_txc,
        tx_df=tx_df,
        hyperedges=score_hyperedges,
    ) 

    stat_for_flags = dm.build_stat_features_batch(valid_score_accounts)
    total_scored = max(len(valid_score_accounts), 1)
    for idx, (aid, score) in enumerate(zip(valid_score_accounts, scores), start=1):
        if idx == 1 or idx % 500 == 0 or idx == total_scored:
            log.info("Scoring accounts... %d/%d", idx, total_scored)
        acct_edges = hyperedges_by_account.get(aid, [])
        flags = generate_flags(
            aid,
            float(score),
            stat_for_flags.get(aid, {}),
            acct_edges,
            pd.DataFrame(),
            None,
        )
        dm.write_risk_score(aid, float(score), flags, None)

    n_scored = dm.con.execute("SELECT COUNT(*) FROM risk_scores").fetchone()[0]
    n_high   = dm.con.execute("SELECT COUNT(*) FROM risk_scores WHERE risk_label='HIGH'").fetchone()[0]
    log.info("Scored %d accounts — %d HIGH RISK", n_scored, n_high)

    # Save model artifacts
    pipeline.save_artifacts(ARTIFACT_DIR)

    # Export a parquet snapshot so Streamlit can read risk scores without
    # needing a live DuckDB write connection (avoids lock conflicts).
    log.info("Exporting parquet snapshots for Streamlit…")
    dm.con.execute("""
        COPY risk_scores TO 'data/risk_scores.parquet' (FORMAT PARQUET)
    """)
    dm.con.execute("""
        COPY (SELECT window_id, window_start, window_end, clique_members, clique_size
              FROM cliques) TO 'data/cliques.parquet' (FORMAT PARQUET)
    """)
    dm.con.execute("""
        COPY transactions TO 'data/transactions.parquet' (FORMAT PARQUET)
    """)
    dm.con.execute("""
        COPY macro_data TO 'data/macro_data.parquet' (FORMAT PARQUET)
    """)
    log.info("Parquet snapshots written to data/")

    # Print some demo accounts for the pitch
    log.info("")
    log.info("=== DEMO ACCOUNTS FOR PITCH ===")
    log.info("HIGH RISK (fraud ring members):")
    high_rows = dm.con.execute("""
        SELECT account_id, risk_score FROM risk_scores
        WHERE risk_label = 'HIGH'
        ORDER BY risk_score DESC LIMIT 5
    """).fetchall()
    for aid, score in high_rows:
        log.info("  %s  →  %.3f", aid, score)

    log.info("LOW RISK (clean accounts):")
    low_rows = dm.con.execute("""
        SELECT account_id, risk_score FROM risk_scores
        WHERE risk_label = 'LOW'
        ORDER BY risk_score ASC LIMIT 3
    """).fetchall()
    for aid, score in low_rows:
        log.info("  %s  →  %.3f", aid, score)

    elapsed = time.time() - t0
    log.info("")
    log.info("Pre-training complete in %.1f minutes", elapsed / 60)
    log.info("Run:  streamlit run main.py")


if __name__ == "__main__":
    main()
