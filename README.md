# NetTwin AI — Network Digital Twin Terminal Replication Pipeline

A modular, reproducible terminal-based research replication framework implementing the methodology of:

> **John Sengendo and Fabrizio Granelli (2026)**, *"From prediction to protection: A network digital twin framework for traffic monitoring and anomaly detection"*, *Computer Networks*, Vol. 282, 112250.

This pipeline executes completely from the command line (no web dashboard), printing structured metrics, original paper comparisons, anomaly detection results, and out-of-distribution (OOD) inference outputs directly to the terminal while saving trained models, experiment logs, Parquet caches, and CSV/PDF research reports.

---

## Pipeline Workflow  (Phases 1–7 in `run_pipeline.py`)

```text
CSV Traffic Data
  └─> Phase 1: Chunked Loading & Automatic Schema Inspection
        └─> Phase 2: Protocol-Aware Target Engineering & Leakage-Free Preprocessing
              └─> Phase 3: Multi-Output Model Training & Test Forecasting Evaluation
                    └─> Phase 4: Original Research Paper Comparison (Sengendo & Granelli, 2026)
                          └─> Phase 5: Synthetic Anomaly Injection & Residual Detection
                                └─> Phase 6: Blind OOD Inference on Unseen Traffic (Optional)
                                      └─> Phase 7: Reproducible Experiment Logging & CSV/PDF Reports
```

---

## Project Structure

```text
Project/
├── run_pipeline.py               # Main CLI entry point (Phases 1–7 in terminal)
├── requirements.txt              # Python dependencies
├── pyproject.toml                # Pytest configuration
├── README.md                     # Pipeline documentation & usage guide
├── data/
│   ├── raw/                      # Place your real CSV datasets here
│   ├── processed/                # Cached chronological Parquet datasets
│   └── demo/                     # Explicitly-labeled synthetic demo CSVs
│       ├── demo_cesnet_synthetic.csv   # 2,400 x 10-min intervals, 18 cols
│       ├── demo_flow_synthetic.csv     # 6,000 flow records w/ protocol col
│       └── demo_iot23_synthetic.csv    # 800 intervals w/ labeled attack bursts
├── models/                       # Saved model weights/objects, scalers & configs
├── experiments/                  # Reproducible registry.json & experiments_log.csv
├── reports/                      # Exported CSV & ReportLab PDF research reports
├── src/
│   ├── config.py                 # Paths, defaults, supported datasets/models
│   ├── data/
│   │   ├── schema.py             # Auto-detection, role classification, validation
│   │   ├── loader.py             # Chunked CSV reader, Parquet I/O, target builder
│   │   ├── preprocessing.py      # Chrono split, train-only scaling, windows, causal stats
│   │   └── demo_generator.py     # Synthetic demonstration dataset generators
│   ├── models/
│   │   ├── neural.py             # PyTorch LSTM, GRU, CNN-LSTM, AegisNet
│   │   ├── classical.py          # Persistence, Random Forest, Gradient Boosting
│   │   └── trainer.py            # Adam + MSE + EarlyStopping + bundle persistence
│   ├── anomaly/
│   │   ├── injection.py          # Spike, Drop, Noise, Gradual Drift, Oscillation
│   │   └── detection.py          # Residuals + 5 thresholding strategies
│   ├── evaluation/
│   │   ├── metrics.py            # RMSE, MAE, MAPE, R2, DirAcc, F1, ROC-AUC, FPR
│   │   └── paper_benchmarks.py   # Reference tables & comparability checks
│   ├── inference/
│   │   └── predictor.py          # Blind inference on unseen CSVs without retraining
│   ├── experiments/
│   │   └── tracker.py            # JSON & CSV experiment tracking
│   └── reporting/
│       └── exporter.py           # CSV & ReportLab PDF report generation
└── tests/
    └── test_nettwin_pipeline.py  # 14 automated unit & end-to-end pytest tests
```

---

## Installation & Verification (Windows 11, 8 GB RAM)

1. **Install dependencies** (recommended inside a Python virtual environment):
   ```powershell
   pip install -r requirements.txt
   ```
2. **Run the automated test suite**:
   ```powershell
   pytest -v
   ```
   All 14 tests verify chunked CSV/Parquet I/O, schema mapping, protocol aggregation, leakage-free train-only scaling, model training/persistence, all 5 anomaly types and 5 detectors, zero-denominator MAPE handling, paper benchmark integrity, experiment logging, CSV/PDF export, and the end-to-end CLI pipeline.

### Windows Virtual Environment Setup

    Create and activate a virtual environment before installing project dependencies:

    py -m venv .venv
    .venv\Scripts\activate
    python -m pip install -r requirements.txt

---

## Running the Pipeline in Terminal


## Executing the Pipeline Through Terminal

### 1. Run Using Sample Data with Additional OOD Testing

To execute the pipeline with the provided synthetic datasets, use the following command in PowerShell:

```powershell
python run_pipeline.py --data data/demo/demo_cesnet_synthetic.csv --ood-data data/demo/demo_iot23_synthetic.csv --epochs 15
```

```


### 2. Using Your Own Dataset (Suitable for 8 GB RAM Systems)

You don't need to download extremely large dataset archives, such as the complete 40 GB CESNET collection. The original research used a smaller 10-minute sample containing 30,836 records. For laptops with 8 GB RAM, it is recommended to use smaller CSV subsets placed inside `data/raw/`.

Supported dataset options include:

- **CESNET-TimeSeries24:** Use 1–2 CSV files representing individual institutions or subnets, approximately 2–10 MB each.
- **UNSW-NB15:** Use the training file (~15 MB) or testing file (~32 MB).
- **CIC-IDS2017:** Select a single day's traffic data, such as the Friday DDoS CSV (~70 MB).
- **IoT-23:** Use an individual scenario capture CSV when providing data through `--ood-data`.


Then execute:
```powershell
python run_pipeline.py --data data/raw/your_dataset.csv --models Persistence "Random Forest" LSTM GRU CNN-LSTM --epochs 30 --window 24 --horizon 1 --max-rows 50000
```

To also run blind OOD evaluation on an unseen labeled CSV without retraining:
```powershell
python run_pipeline.py --data data/raw/your_train_dataset.csv --ood-data data/raw/your_ood_dataset.csv
```

### 3. CLI Options Reference

| Flag | Default | Description |
|---|---|---|
| `--data` | `data/demo/demo_cesnet_synthetic.csv` | Path to primary training/evaluation CSV |
| `--ood-data` | `None` | Optional unseen CSV for blind OOD inference (Phase 6) |
| `--dataset-name` | Auto-detected | Custom dataset label for logs & reports |
| `--models` | `Persistence "Random Forest" LSTM GRU CNN-LSTM` | Models to run (also supports `AegisNet`, `"Gradient Boosting"`) |
| `--window` | `24` | Observation window length `L` |
| `--horizon` | `1` | Prediction horizon `H` steps ahead |
| `--epochs` | `25` | Max neural training epochs (with early stopping patience=10) |
| `--batch-size` | `32` | Mini-batch size for PyTorch DataLoader |
| `--lr` | `0.001` | Adam optimizer learning rate |
| `--hidden-size` | `64` | Recurrent/conv hidden dimension (kept lightweight for 8 GB RAM) |
| `--scaler` | `minmax` | `minmax`, `standard`, or `none` (fitted strictly on Train split) |
| `--agg-interval` | `10min` | Chronological binning interval (`1min`, `5min`, `10min`) for flow CSVs |
| `--max-rows` | `50000` | Chunked CSV row cap (`0` loads all rows) |
| `--seed` | `42` | Global random seed for reproducibility |
| `--inject-anomaly` | `all` | `Spike`, `Drop`, `Noise Injection`, `Gradual Drift`, `Periodic Oscillation`, or `all` |
| `--threshold-method` | `Statistical Rolling` | `Percentile`, `Statistical Rolling`, `Adaptive Rolling (EWMA)`, `Hysteresis Stabilization`, or `Ensemble Rule` |
| `--no-reports` | `False` | Skip writing CSV and PDF reports to `reports/` |

---

## Methodology & Research Integrity Guarantees

1. **Protocol-Aware Dual Targets**:
   - Computes `tcp_udp_ratio_packets = tcp_packets / (tcp_packets + udp_packets + 1e-8)` and `tcp_udp_ratio_bytes = tcp_bytes / (tcp_bytes + udp_bytes + 1e-8)` from pre-computed ratios, explicit protocol counters, or chronological binning over an actual `protocol` column (`TCP=6`, `UDP=17`).
   - Forward/backward packet counts are **never** misinterpreted as TCP/UDP counts. When protocol fields are absent (e.g., IoT-23 `orig_pkts`/`resp_pkts`), the pipeline applies the paper's Section 3.2.3 directional proxy formulation and prints an explicit limitation warning.
2. **Zero Data Leakage**:
   - Data is sorted chronologically and split `70% Train / 15% Validation / 15% Test`.
   - Scalers (`MinMaxScaler`, `StandardScaler`) are fitted **exclusively** on the training partition.
   - Sequence windows $X_t \in \mathbb{R}^{L \times F}$ end at $t - H$ when predicting target $y_t$, and rolling statistical features (`roll_mean`, `roll_std`, `roll_max`, `roll_min`, `last`, `diff1`) are strictly causal.
3. **Honest Benchmark Comparison**:
   - Reference metrics from Sengendo & Granelli (2026, Table 6 & Figs. 11–12) are stored separately in [paper_benchmarks.py](file:///c:/Users/Mubashra%20Afzal/OneDrive/Desktop/Semester7/NextGen/Project/src/evaluation/paper_benchmarks.py).
   - Untrained models display `Not Available` (no invented scores).
   - Non-CESNET or synthetic demonstration datasets trigger an explicit comparability warning.
4. **Generated Outputs**:
   - **Models**: `models/<model>_<timestamp>/` (`model_weights.pt` or `model_obj.joblib`, `scalers.joblib`, `preprocessing_config.json`, `model_meta.json`).
   - **Experiments**: `experiments/registry.json` and `experiments/experiments_log.csv`.
   - **Reports**: `reports/report_<dataset>_<timestamp>.csv` and `.pdf`.
