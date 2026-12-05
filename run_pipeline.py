"""Terminal CLI replication pipeline for:
'From Prediction to Protection: A Network Digital Twin Framework for Traffic Monitoring and Anomaly Detection'
(Sengendo & Granelli, Computer Networks 282, 2026).

Runs end-to-end in the terminal without any web dashboard:
1. Chunked CSV loading & automatic schema inspection
2. Protocol-aware TCP/UDP ratio target engineering & Parquet caching
3. Leakage-free chronological splitting & train-only scaling
4. Multi-output model training (Persistence, Random Forest, LSTM, GRU, CNN-LSTM, etc.)
5. Forecasting evaluation & Original Paper comparison
6. Synthetic anomaly injection (all 5 types) & residual-based anomaly detection
7. Optional Out-of-Distribution (OOD) blind inference on unseen labeled traffic
8. Experiment logging (JSON/CSV) & CSV/PDF report export
"""

import argparse
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from src.anomaly import (
    ANOMALY_TYPES,
    AnomalyInjectionConfig,
    DetectionConfig,
    compute_residuals,
    detect_anomalies,
    inject_anomalies,
)
from src.config import DEMO_DATA_DIR, REPORTS_DIR
from src.data import (
    PreprocessingConfig,
    build_target_dataframe,
    inspect_dataframe,
    load_csv_chunked,
    prepare_dataset,
    save_parquet,
    validate_mapping,
)
from src.evaluation import (
    build_anomaly_comparison_df,
    build_forecasting_comparison_df,
    check_paper_comparability,
    compute_anomaly_detection_metrics,
    compute_dual_target_forecasting_metrics,
)
from src.experiments import ExperimentRecord, save_experiment
from src.inference import run_unseen_inference
from src.models import TrainingConfig, save_trained_bundle, train_model
from src.reporting import export_report_csv, export_report_pdf


def _print_section(title: str) -> None:
    bar = "=" * 78
    print(f"\n{bar}\n{title}\n{bar}")


def _format_cell(val: Any) -> str:
    if val is None:
        return "N/A"
    if isinstance(val, str):
        return "N/A" if val == "Not Available" else val
    if isinstance(val, (float, np.floating)):
        return f"{float(val):.4f}"
    return str(val)


def _print_table(df: pd.DataFrame, title: Optional[str] = None) -> None:
    """Render a clean bordered ASCII table that fits comfortably in terminal windows."""
    if title:
        print(f"\n{title}")
    if df.empty:
        print("(empty)")
        return

    formatted = df.copy()
    for col in formatted.columns:
        formatted[col] = formatted[col].map(_format_cell)

    headers = [str(c) for c in formatted.columns]
    rows = formatted.values.tolist()
    widths = [
        max(len(headers[i]), max((len(str(r[i])) for r in rows), default=0))
        for i in range(len(headers))
    ]

    sep = "+-" + "-+-".join("-" * w for w in widths) + "-+"
    header_line = "| " + " | ".join(headers[i].ljust(widths[i]) for i in range(len(headers))) + " |"
    print(sep)
    print(header_line)
    print(sep.replace("-", "="))
    for r in rows:
        print("| " + " | ".join(str(r[i]).ljust(widths[i]) for i in range(len(headers))) + " |")
    print(sep)


def run_cli_pipeline(
    data_path: Path,
    ood_path: Optional[Path] = None,
    dataset_name: Optional[str] = None,
    models: Optional[List[str]] = None,
    window: int = 24,
    horizon: int = 1,
    epochs: int = 25,
    batch_size: int = 32,
    learning_rate: float = 1e-3,
    hidden_size: int = 64,
    scaler_type: str = "minmax",
    agg_interval: str = "10min",
    max_rows: Optional[int] = 50_000,
    seed: int = 42,
    inject_mode: str = "all",
    threshold_method: str = "Statistical Rolling",
    percentile: float = 95.0,
    k_sigma: float = 2.5,
    save_reports: bool = True,
) -> Dict[str, Any]:
    """Execute the full Network Digital Twin pipeline and print all results to stdout."""
    data_path = Path(data_path)
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {data_path}")

    is_demo = DEMO_DATA_DIR.resolve() in data_path.resolve().parents
    eff_models = models or ["Persistence", "Random Forest", "LSTM", "GRU", "CNN-LSTM"]

    # 1. Load & Inspect
    _print_section("PHASE 1: DATASET LOADING & SCHEMA INSPECTION")
    df_raw = load_csv_chunked(data_path, max_rows=max_rows if (max_rows and max_rows > 0) else None)
    insp = inspect_dataframe(df_raw)
    eff_name = dataset_name or f"{data_path.stem} ({insp.detected_profile})"

    print(f"File             : {data_path}")
    print(f"Dataset Name     : {eff_name}")
    print(f"Demonstration    : {'YES (Synthetic)' if is_demo else 'NO (User/Real CSV)'}")
    print(f"Shape            : {insp.n_rows:,} rows x {insp.n_cols} columns ({insp.memory_mb:.2f} MB)")
    print(f"Duplicate Rows   : {insp.duplicate_rows:,}")
    print(f"Detected Profile : {insp.detected_profile}")
    print(f"Target Mode      : {insp.target_mode}")
    for w in insp.warnings:
        print(f"[WARNING] {w}")

    mapping = insp.suggested_mapping
    mapping.aggregation_interval = agg_interval
    ok, errs, _ = validate_mapping(df_raw, mapping)
    if not ok:
        raise ValueError("Schema validation failed: " + " | ".join(errs))

    # 2. Target Formulation & Preprocessing
    _print_section("PHASE 2: TARGET ENGINEERING & LEAKAGE-FREE PREPROCESSING")
    target_res = build_target_dataframe(df_raw, mapping)
    pq_path = save_parquet(target_res.df, data_path.stem)
    print(f"Formulation Note : {target_res.formulation_note}")
    print(f"Chrono Rows      : {len(target_res.df):,}")
    print(f"Features ({len(target_res.feature_columns)})   : {target_res.feature_columns}")
    print(f"Parquet Cached   : {pq_path}")

    prep_cfg = PreprocessingConfig(
        observation_window=window,
        prediction_horizon=horizon,
        scaler_type=scaler_type,
        feature_columns=target_res.feature_columns,
        target_mode=target_res.target_mode,
        is_exact_tcp_udp=target_res.is_exact_tcp_udp,
        formulation_note=target_res.formulation_note,
        dataset_name=eff_name,
        dataset_source=str(data_path),
    )
    prepared = prepare_dataset(
        target_res.df, prep_cfg, attack_labels_series=target_res.attack_labels_series
    )
    print(
        f"Chrono Splits    : Train={len(prepared.train.y_raw):,} | "
        f"Val={len(prepared.val.y_raw):,} | Test={len(prepared.test.y_raw):,} "
        f"(Window L={window}, Horizon H={horizon}, Scaler={scaler_type} fitted on Train ONLY)"
    )

    # 3. Model Training & Forecasting Evaluation
    _print_section("PHASE 3: MULTI-OUTPUT MODEL TRAINING & FORECASTING EVALUATION")
    trained_results = {}
    metrics_by_model = {}
    training_summary = []

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    for m_name in eff_models:
        t_cfg = TrainingConfig(
            model_name=m_name,
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            hidden_size=hidden_size,
            random_seed=seed,
        )
        print(f"-> Training {m_name} ...", flush=True)
        res = train_model(prepared, t_cfg)
        fm = compute_dual_target_forecasting_metrics(prepared.test.y_raw, res.test_pred_raw)

        bundle_id = f"{m_name.lower().replace(' ', '_')}_{stamp}"
        save_trained_bundle(res, prepared, bundle_id)

        save_experiment(
            ExperimentRecord(
                dataset_name=eff_name,
                dataset_source=str(data_path),
                is_demonstration_data=is_demo,
                target_mode=target_res.target_mode,
                is_exact_tcp_udp=target_res.is_exact_tcp_udp,
                selected_features=target_res.feature_columns,
                train_val_test_split={"train": 0.70, "val": 0.15, "test": 0.15},
                observation_window=window,
                prediction_horizon=horizon,
                model_architecture=res.model_name,
                hyperparameters=t_cfg.to_dict(),
                random_seed=seed,
                training_duration_sec=res.training_duration_sec,
                forecasting_metrics=fm,
            )
        )

        trained_results[res.model_name] = res
        metrics_by_model[res.model_name] = fm
        training_summary.append(
            {
                "Model": res.model_name,
                "Type": res.model_type,
                "Best Epoch": res.best_epoch if res.model_type == "neural" else "-",
                "Time (s)": res.training_duration_sec,
                "Pkt MAE": fm["packets"]["mae"],
                "Pkt RMSE": fm["packets"]["rmse"],
                "Pkt R2": fm["packets"]["r2"],
                "Pkt DirAcc%": fm["packets"]["directional_accuracy"],
                "Byt MAE": fm["bytes"]["mae"],
                "Byt RMSE": fm["bytes"]["rmse"],
                "Byt R2": fm["bytes"]["r2"],
                "Byt DirAcc%": fm["bytes"]["directional_accuracy"],
            }
        )

    sum_df = pd.DataFrame(training_summary)
    _print_table(
        sum_df[["Model", "Type", "Best Epoch", "Time (s)", "Pkt MAE", "Pkt RMSE", "Byt MAE", "Byt RMSE"]],
        title="Forecasting Error Summary (Unseen Test Split):",
    )
    _print_table(
        sum_df[["Model", "Pkt R2", "Byt R2", "Pkt DirAcc%", "Byt DirAcc%"]],
        title="Forecasting Variance & Directional Accuracy (Unseen Test Split):",
    )

    # Select best model by lowest average MAE
    best_model_name = min(
        metrics_by_model.keys(),
        key=lambda m: metrics_by_model[m]["average"]["mae"] or float("inf"),
    )
    best_res = trained_results[best_model_name]
    print(f"\nBest Forecasting Model (Avg MAE): {best_model_name}")

    # 4. Original Paper Comparison
    _print_section("PHASE 4: ORIGINAL RESEARCH PAPER COMPARISON (Sengendo & Granelli, 2026)")
    _, warn_msg = check_paper_comparability(eff_name, target_res.is_exact_tcp_udp, is_demo)
    print(f"[COMPARABILITY] {warn_msg}")
    print("[NOTE] N/A = Not Available (model not in paper Table 6 or not trained in this run).")
    cmp_df = build_forecasting_comparison_df(metrics_by_model)

    mae_view = cmp_df[
        [
            "Model",
            "Our Status",
            "Paper Packet MAE",
            "Our Packet MAE",
            "Paper Byte MAE",
            "Our Byte MAE",
            "Our Pkt MAE Imp vs Pers (%)",
            "Our Byt MAE Imp vs Pers (%)",
        ]
    ].rename(
        columns={
            "Our Status": "Status",
            "Paper Packet MAE": "Paper Pkt MAE",
            "Our Packet MAE": "Our Pkt MAE",
            "Paper Byte MAE": "Paper Byt MAE",
            "Our Byte MAE": "Our Byt MAE",
            "Our Pkt MAE Imp vs Pers (%)": "Our Pkt Imp%",
            "Our Byt MAE Imp vs Pers (%)": "Our Byt Imp%",
        }
    )
    _print_table(mae_view, title="4A. MAE Comparison (Original Paper vs Our Results) & Improvement vs Persistence:")

    rmse_view = cmp_df[
        [
            "Model",
            "Paper Packet RMSE",
            "Our Packet RMSE",
            "Paper Byte RMSE",
            "Our Byte RMSE",
            "Paper Pkt MAE Imp vs Pers (%)",
        ]
    ].rename(
        columns={
            "Paper Packet RMSE": "Paper Pkt RMSE",
            "Our Packet RMSE": "Our Pkt RMSE",
            "Paper Byte RMSE": "Paper Byt RMSE",
            "Our Byte RMSE": "Our Byt RMSE",
            "Paper Pkt MAE Imp vs Pers (%)": "Paper Pkt Imp%",
        }
    )
    _print_table(rmse_view, title="4B. RMSE Comparison (Original Paper vs Our Results):")

    r2_view = cmp_df[
        [
            "Model",
            "Our Packet R2",
            "Our Byte R2",
            "Our Packet DirAcc (%)",
            "Our Byte DirAcc (%)",
        ]
    ].rename(
        columns={
            "Our Packet R2": "Our Pkt R2",
            "Our Byte R2": "Our Byt R2",
            "Our Packet DirAcc (%)": "Our Pkt DirAcc%",
            "Our Byte DirAcc (%)": "Our Byt DirAcc%",
        }
    )
    _print_table(r2_view, title="4C. R2 & Directional Accuracy (Our Experimental Results):")

    # 5. Anomaly Injection & Detection
    _print_section(f"PHASE 5: ANOMALY INJECTION & DETECTION (Model: {best_model_name})")
    y_test = prepared.test.y_raw
    y_pred = best_res.test_pred_raw
    n_test = len(y_test)
    _, _, val_res_max = compute_residuals(prepared.val.y_raw, best_res.val_pred_raw)

    if inject_mode.lower() == "all":
        types_to_test = list(ANOMALY_TYPES)
    else:
        types_to_test = [inject_mode]

    anom_rows = []
    latest_anom_metrics = None
    det_cfg = DetectionConfig(
        method=threshold_method,
        percentile=percentile,
        k_sigma=k_sigma,
        rolling_window=min(25, max(5, n_test // 4)),
    )

    start_pos = max(5, n_test // 4)
    duration = max(5, min(40, n_test // 3))

    for atype in types_to_test:
        inj = inject_anomalies(
            y_test,
            AnomalyInjectionConfig(
                anomaly_type=atype,
                start_pos=start_pos,
                duration=duration,
                intensity=1.3,
                target_feature="both",
                random_seed=seed,
            ),
        )
        det = detect_anomalies(inj.modified, y_pred, det_cfg, baseline_residuals=val_res_max)
        am = compute_anomaly_detection_metrics(
            inj.labels, det.predicted_anomalies, residual_scores=det.residual_combined
        )
        latest_anom_metrics = am
        anom_rows.append(
            {
                "Anomaly Type": atype,
                "Detector": threshold_method,
                "Precision": am["precision"],
                "Recall / DR": am["recall"],
                "F1-Score": am["f1_score"],
                "ROC-AUC": am["roc_auc"],
                "Accuracy": am["accuracy"],
                "FPR": am["false_positive_rate"],
                "TP/FP/FN/TN": f"{am['tp']}/{am['fp']}/{am['fn']}/{am['tn']}",
            }
        )

    _print_table(pd.DataFrame(anom_rows), title="Synthetic Anomaly Detection Results:")

    # Also evaluate real ground-truth labels if present in test split
    if prepared.test.gt_anomaly is not None and len(np.unique(prepared.test.gt_anomaly)) > 1:
        real_det = detect_anomalies(y_test, y_pred, det_cfg, baseline_residuals=val_res_max)
        real_am = compute_anomaly_detection_metrics(
            prepared.test.gt_anomaly,
            real_det.predicted_anomalies,
            residual_scores=real_det.residual_combined,
        )
        _print_table(
            pd.DataFrame([real_am])[
                ["accuracy", "precision", "recall", "f1_score", "roc_auc", "false_positive_rate"]
            ],
            title="Real Ground-Truth Attack Detection Results (Natural Dataset Labels):",
        )

    # 6. Optional OOD Inference (e.g., IoT-23)
    per_attack_all = {}
    if ood_path is not None:
        ood_path = Path(ood_path)
        _print_section(f"PHASE 6: BLIND OOD INFERENCE ON {ood_path.name} (NO RETRAINING)")
        df_ood = load_csv_chunked(ood_path, max_rows=max_rows if (max_rows and max_rows > 0) else None)
        ood_out = run_unseen_inference(
            df_ood,
            bundle_dir=best_res.bundle_path,
            detection_config=det_cfg,
            calibrate_threshold_on_holdout=True,
        )
        for w in ood_out.aligned_warnings:
            print(f"[NOTE] {w}")
        print(
            f"OOD Forecasting -> Packet MAE: {ood_out.forecasting_metrics['packets']['mae']:.4f} | "
            f"Byte MAE: {ood_out.forecasting_metrics['bytes']['mae']:.4f}"
        )
        if ood_out.anomaly_metrics:
            _print_table(
                pd.DataFrame([ood_out.anomaly_metrics])[
                    ["accuracy", "precision", "recall", "f1_score", "roc_auc", "false_positive_rate"]
                ],
                title="OOD Overall Detection Metrics:",
            )
        if ood_out.per_attack_rates:
            per_attack_all[best_model_name] = ood_out.per_attack_rates
            _print_table(
                build_anomaly_comparison_df(per_attack_all),
                title="OOD Per-Attack Detection Rates vs Original Paper:",
            )

    # 7. Export Research Reports
    if save_reports:
        _print_section("PHASE 7: SAVING REPRODUCIBLE REPORTS")
        ds_info = {
            "dataset_name": eff_name,
            "dataset_source": str(data_path),
            "is_demonstration_data": is_demo,
            "n_rows": len(target_res.df),
            "n_cols": len(target_res.feature_columns),
            "formulation_note": target_res.formulation_note,
        }
        csv_bytes = export_report_csv(ds_info, cmp_df, latest_anom_metrics)
        pdf_bytes = export_report_pdf(
            dataset_info=ds_info,
            exp_config={
                "window": window,
                "horizon": horizon,
                "epochs": epochs,
                "batch_size": batch_size,
                "scaler": scaler_type,
                "seed": seed,
            },
            training_summary=training_summary,
            comparison_df=cmp_df,
            anomaly_summary=latest_anom_metrics,
            comparability_warning=warn_msg,
            y_actual=y_test,
            y_pred=y_pred,
            best_model_name=best_model_name,
        )
        csv_out = REPORTS_DIR / f"report_{data_path.stem}_{stamp}.csv"
        pdf_out = REPORTS_DIR / f"report_{data_path.stem}_{stamp}.pdf"
        csv_out.write_bytes(csv_bytes)
        pdf_out.write_bytes(pdf_bytes)
        print(f"CSV Report Saved : {csv_out}")
        print(f"PDF Report Saved : {pdf_out}")

    return {
        "best_model": best_model_name,
        "metrics_by_model": metrics_by_model,
        "comparison_df": cmp_df,
        "anomaly_results": anom_rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="NetTwin AI — Terminal Pipeline for Network Digital Twin Replication"
    )
    parser.add_argument(
        "--data",
        type=str,
        default=str(DEMO_DATA_DIR / "demo_cesnet_synthetic.csv"),
        help="Path to primary CSV dataset (default: data/demo/demo_cesnet_synthetic.csv)",
    )
    parser.add_argument(
        "--ood-data",
        type=str,
        default=None,
        help="Optional path to unseen OOD CSV dataset (e.g., IoT-23 capture)",
    )
    parser.add_argument("--dataset-name", type=str, default=None, help="Custom dataset label")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["Persistence", "Random Forest", "LSTM", "GRU", "CNN-LSTM"],
        help="Models to train and evaluate",
    )
    parser.add_argument("--window", type=int, default=24, help="Observation window L")
    parser.add_argument("--horizon", type=int, default=1, help="Prediction horizon H")
    parser.add_argument("--epochs", type=int, default=25, help="Max epochs for neural models")
    parser.add_argument("--batch-size", type=int, default=32, help="Training batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Adam learning rate")
    parser.add_argument("--hidden-size", type=int, default=64, help="Neural hidden units")
    parser.add_argument(
        "--scaler", choices=["minmax", "standard", "none"], default="minmax", help="Normalization"
    )
    parser.add_argument(
        "--agg-interval", choices=["1min", "5min", "10min"], default="10min", help="Flow binning interval"
    )
    parser.add_argument(
        "--max-rows", type=int, default=50_000, help="Row cap for 8GB RAM (0 = load all rows)"
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--inject-anomaly",
        type=str,
        default="all",
        help="Anomaly type ('Spike', 'Drop', 'Noise Injection', 'Gradual Drift', 'Periodic Oscillation', or 'all')",
    )
    parser.add_argument(
        "--threshold-method",
        type=str,
        default="Statistical Rolling",
        help="Detection strategy (Percentile, Statistical Rolling, Adaptive Rolling (EWMA), Hysteresis Stabilization, Ensemble Rule)",
    )
    parser.add_argument("--no-reports", action="store_true", help="Skip saving CSV/PDF reports")

    args = parser.parse_args()
    run_cli_pipeline(
        data_path=Path(args.data),
        ood_path=Path(args.ood_data) if args.ood_data else None,
        dataset_name=args.dataset_name,
        models=args.models,
        window=args.window,
        horizon=args.horizon,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        hidden_size=args.hidden_size,
        scaler_type=args.scaler,
        agg_interval=args.agg_interval,
        max_rows=args.max_rows,
        seed=args.seed,
        inject_mode=args.inject_anomaly,
        threshold_method=args.threshold_method,
        save_reports=not args.no_reports,
    )


if __name__ == "__main__":
    main()
