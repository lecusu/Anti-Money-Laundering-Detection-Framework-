# Guardian-Sleuth: Anti-Money Laundering Detection Framework

A Streamlit-based AML intelligence platform that detects money laundering syndicates using a multi-branch deep learning pipeline, graph neural networks, and hypergraph topology analysis.

---

## Overview

Guardian-Sleuth ingests financial transaction data, mines AML-specific network structures (funnels, chains, k-cores), and scores every account using a fusion model called **FLHR-MCL** (Fusion of LSTM, Hypergraph, Relational-GNN, and Macro Context Learned representations).

Analysts interact with a live dashboard to search accounts, inspect risk scores, view transaction graphs, and receive explainable AI flags.

---

## Architecture

```
Transaction CSV
      │
      ▼
 DataManager (DuckDB)
      │
      ├─► Topology Engine ──► Hyperedge mining (funnels, chains, k-cores)
      │
      ├─► Temporal Branch ──► Transformer + BiLSTM + Attention pooling
      │
      ├─► Graph Branch ────► Directed, relation-aware GNN
      │
      ├─► Hypergraph Branch ► HGNN on AML topology structures
      │
      └─► Macro Context ───► NCUA macro features (static)
                │
                ▼
         HGBT Classifier (HistGradientBoosting)
                │
                ▼
         Risk Score + SHAP Flags → Analyst Dashboard
```

---

## Features

- **Multi-branch fusion model** — Transformer+BiLSTM temporal encoder, directed GNN, hypergraph neural network, and macro-economic context fused via gradient boosting
- **AML topology mining** — detects funnel accounts, layering chains, and k-core dense clusters from transaction graphs
- **DuckDB-backed data layer** — fast columnar storage and SQL queries over millions of transactions
- **Explainable flags** — SHAP-based local explanations for every risk score surfaced to analysts
- **Analyst dashboard** — 4-panel Streamlit UI: account summary, transaction timeline, network graph (PyVis), and risk breakdown
- **Upload & train** — upload any PaySim-format CSV to retrain models in-browser; artifacts cached for instant reload
- **C++ clique engine** — Pybind11-compiled clique detection engine for performance-critical graph operations

---

## Setup

### Prerequisites

- Python 3.11+
- macOS: `brew install libomp` (required for LightGBM, optional)

### Install

```bash
git clone https://github.com/lecusu/Anti-Money-Laundering-Detection-Framework-.git
cd Anti-Money-Laundering-Detection-Framework-
pip install -r requirements.txt
```

### Build the C++ clique engine (optional, pre-compiled binary included for macOS)

```bash
python setup.py build_ext --inplace
```

---

## Usage

### Step 1 — Pre-train (run once)

Loads PaySim data into DuckDB, mines AML hyperedges, trains all model branches, scores accounts, and saves artifacts:

```bash
python3 pretrain.py
```

Takes ~3–8 minutes depending on hardware. Artifacts are saved to `data/artifacts/`. Subsequent app starts load in under 5 seconds.

### Step 2 — Run the app

```bash
streamlit run main.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

---

## Data

The app is designed for **PaySim**-format transaction CSVs with these columns:

| Column | Description |
|--------|-------------|
| `step` | Simulation time step |
| `type` | Transaction type (TRANSFER, CASH_OUT, etc.) |
| `amount` | Transaction amount |
| `nameOrig` | Sender account ID |
| `nameDest` | Receiver account ID |
| `isFraud` | Ground truth fraud label (0/1) |

A 100,000-row stratified sample is included at `data/PS_20174392719_1491204439457_log_sample_100000_stratified.csv` for quick testing.

> **Note:** Full PaySim CSVs and DuckDB files are excluded from the repository (see `.gitignore`). Place `paysim.csv` in the `data/` directory before running `pretrain.py`.

---

## Project Structure

```
guardian_sleuth/
├── main.py                     # Streamlit app entry point
├── pretrain.py                 # One-time model pre-training script
├── requirements.txt
├── setup.py                    # C++ clique engine build
├── clique_engine.cpython-*.so  # Pre-compiled clique detection binary
├── core/
│   ├── data_manager.py         # DuckDB data layer & feature engineering
│   ├── models.py               # FLHR-MCL model stack (Transformer, GNN, HGNN, HGBT)
│   ├── topology.py             # AML hyperedge mining (funnels, chains, k-cores)
│   └── clique_engine.cpp       # C++ clique detection source
├── views/
│   └── analyst_dashboard.py    # 4-panel Streamlit analyst UI
├── data/
│   └── artifacts/              # Saved model weights & encoders (git-ignored)
└── .streamlit/
    └── config.toml             # Streamlit theme config
```

---

## Model Details

### FLHR-MCL Pipeline

| Branch | Architecture | Input |
|--------|-------------|-------|
| Temporal | Transformer encoder + BiLSTM + attention pool | Per-account transaction sequence |
| Graph | Directed relational GNN (message passing) | Account ego-network |
| Hypergraph | HGNN with incidence matrix | AML topology hyperedges |
| Macro | Static feature vector | NCUA macro-economic indicators |
| Fusion | HistGradientBoostingClassifier | Concatenated branch embeddings |

### AML Topology Types

- **Funnels** — many senders converging to one receiver within a time window
- **Chains** — sequential layering paths (A → B → C → ...) exceeding a depth threshold
- **K-cores** — densely connected account clusters with degree ≥ k

---

## Tech Stack

- [Streamlit](https://streamlit.io/) — interactive web UI
- [PyTorch](https://pytorch.org/) — deep learning (Transformer, BiLSTM, GNN, HGNN)
- [DuckDB](https://duckdb.org/) — embedded analytical database
- [Plotly](https://plotly.com/) — interactive charts
- [PyVis](https://pyvis.readthedocs.io/) — network graph visualization
- [SHAP](https://shap.readthedocs.io/) — model explainability
- [scikit-learn](https://scikit-learn.org/) — preprocessing & evaluation
- [Pybind11](https://pybind11.readthedocs.io/) — C++ extension for clique detection

---

## License

MIT
