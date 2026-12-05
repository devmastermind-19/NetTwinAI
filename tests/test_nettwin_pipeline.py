"""Comprehensive end-to-end tests for NetTwin AI."""

import io
import numpy as np
import pandas as pd
import pytest

from src.anomaly import (
    ANOMALY_TYPES,
    THRESHOLD_METHODS,
    AnomalyInjectionConfig,
    DetectionConfig,
    detect_anomalies,
    inject_anomalies,
)
from src.data import (
    ColumnMapping,
    build_target_dataframe,
    generate_demo_cesnet_timeseries,
    generate_demo_flow_dataset,
    generate_demo_iot23_dataset,
    inspect_dataframe,
    load_csv_chunked,
    load_parquet,
    save_parquet,
    validate_mapping,
)
from src.data.preprocessing import (
    PreprocessingConfig,
    prepare_dataset,
)
from src.evaluation import (
    build_forecasting_comparison_df,
    check_paper_comparability,
    compute_anomaly_detection_metrics,
    compute_dual_target_forecasting_metrics,
)
from src.experiments import ExperimentRecord, load_experiments, save_experiment
from src.inference import run_unseen_inference
from src.models import TrainingConfig, save_trained_bundle, train_model
from src.reporting import export_report_csv, export_report_pdf


def test_chunked_csv_and_parquet_roundtrip(tmp_path):
    df = generate_demo_cesnet_timeseries(n_samples=160, seed=7)
    csv_path = tmp_path / "cesnet_sample.csv"
    df.to_csv(csv_path, index=False)

    loaded = load_csv_chunked(csv_path, max_rows=120, chunksize=50)
    assert len(loaded) == 120
    assert list(loaded.columns) == list(df.columns)

    pq_path = save_parquet(loaded, "test_cesnet_pq")
    reloaded = load_parquet(pq_path)
    assert len(reloaded) == 120


def test_schema_detection_mapping_and_protocol_aggregation():
    flow_df = generate_demo_flow_dataset(n_flows=1500, seed=11)
    insp = inspect_dataframe(flow_df)
    assert insp.n_rows == 1500
    assert insp.suggested_mapping.protocol_col == "protocol"
    assert insp.suggested_mapping.determine_target_mode() == "protocol_aggregation"

    res = build_target_dataframe(flow_df, insp.suggested_mapping)
    assert res.is_exact_tcp_udp is True
    assert "tcp_udp_ratio_packets" in res.df.columns
    assert "tcp_udp_ratio_bytes" in res.df.columns
    assert res.has_ground_truth_labels is True
    assert (res.df["tcp_udp_ratio_packets"].between(0.0, 1.0)).all()


def test_invalid_mapping_raises_clear_error():
    bad_df = pd.DataFrame({"foo": [1, 2, 3], "bar": [4, 5, 6]})
    insp = inspect_dataframe(bad_df)
    ok, errs, _ = validate_mapping(bad_df, insp.suggested_mapping)
    assert not ok
    assert len(errs) >= 1
    with pytest.raises(ValueError, match="Invalid feature mapping"):
        build_target_dataframe(bad_df, insp.suggested_mapping)


def test_proxy_formulation_warns_explicitly_without_misinterpreting_fwd_bwd():
    iot_df = generate_demo_iot23_dataset(n_samples=150, seed=5)
    insp = inspect_dataframe(iot_df)
    assert insp.detected_profile == "IoT-23"
    assert insp.suggested_mapping.determine_target_mode() == "proxy_directional"

    res = build_target_dataframe(iot_df, insp.suggested_mapping)
    assert res.is_exact_tcp_udp is False
    assert "Proxy Target Formulation" in res.formulation_note


def test_leakage_free_preprocessing_fits_scalers_only_on_train():
    df = generate_demo_cesnet_timeseries(n_samples=300, seed=42)
    # Inject a huge spike ONLY in the final test segment to verify scaler never sees test range
    df.loc[280:, "n_packets"] = 9_999_999.0

    insp = inspect_dataframe(df)
    res = build_target_dataframe(df, insp.suggested_mapping)
    prep_cfg = PreprocessingConfig(
        observation_window=12,
        prediction_horizon=2,
        train_ratio=0.70,
        val_ratio=0.15,
        test_ratio=0.15,
        scaler_type="minmax",
        feature_columns=res.feature_columns,
    )
    prepared = prepare_dataset(res.df, prep_cfg)
    train_end = prepared.split_indices["train"][1]
    pkt_col_idx = prepared.config.feature_columns.index("n_packets")

    # Scaler max must match training max, NOT 9,999,999
    assert prepared.feature_scaler.data_max_[pkt_col_idx] < 100_000.0
    assert np.isclose(
        prepared.feature_scaler.data_max_[pkt_col_idx],
        res.df["n_packets"].iloc[:train_end].max(),
        rtol=1e-4,
    )
    assert prepared.train.X_seq.shape[1:] == (12, len(res.feature_columns))
    assert prepared.test.y_raw.shape[1] == 2


@pytest.mark.parametrize("model_name", ["Persistence", "Random Forest", "LSTM", "GRU", "CNN-LSTM"])
def test_all_models_train_predict_and_evaluate(model_name, tmp_path):
    df = generate_demo_cesnet_timeseries(n_samples=260, seed=42)
    insp = inspect_dataframe(df)
    res_df = build_target_dataframe(df, insp.suggested_mapping)
    prep_cfg = PreprocessingConfig(
        observation_window=10,
        prediction_horizon=1,
        scaler_type="minmax",
        feature_columns=res_df.feature_columns,
        dataset_name="Demo CESNET",
    )
    prepared = prepare_dataset(res_df.df, prep_cfg)

    t_cfg = TrainingConfig(
        model_name=model_name,
        epochs=3,
        batch_size=32,
        hidden_size=16,
        num_layers=1,
        n_estimators=15,
        max_depth=6,
    )
    trained = train_model(prepared, t_cfg)
    assert trained.test_pred_raw.shape == prepared.test.y_raw.shape

    metrics = compute_dual_target_forecasting_metrics(prepared.test.y_raw, trained.test_pred_raw)
    assert metrics["packets"]["rmse"] >= 0.0
    assert metrics["bytes"]["mae"] >= 0.0
    assert metrics["packets"]["mape"] is not None

    if model_name in {"Persistence", "LSTM"}:
        bundle_dir = save_trained_bundle(trained, prepared, f"test_{model_name.lower()}")
        # Test unseen inference including missing auxiliary column resilience
        unseen_df = generate_demo_cesnet_timeseries(n_samples=120, seed=99).drop(columns=["active_ports"])
        inf_out = run_unseen_inference(
            unseen_df,
            bundle_dir=bundle_dir,
            detection_config=DetectionConfig(method="Percentile", percentile=95.0),
        )
        assert len(inf_out.y_pred) > 0
        assert len(inf_out.aligned_warnings) >= 1


def test_five_anomaly_injections_and_all_threshold_detectors():
    rng = np.random.default_rng(12)
    y_clean = np.clip(0.55 + 0.05 * rng.normal(size=(150, 2)), 0.1, 0.9).astype(np.float32)
    y_pred = np.full_like(y_clean, 0.55)

    for atype in ANOMALY_TYPES:
        inj = inject_anomalies(
            y_clean,
            AnomalyInjectionConfig(
                anomaly_type=atype,
                start_pos=50,
                duration=35,
                intensity=1.4,
                target_feature="both",
                random_seed=42,
            ),
        )
        # Original must remain untouched
        assert np.allclose(inj.original, y_clean)
        assert int(np.sum(inj.labels)) == 35
        assert not np.allclose(inj.modified[50:85], y_clean[50:85])

        for method in THRESHOLD_METHODS:
            det = detect_anomalies(
                inj.modified,
                y_pred,
                DetectionConfig(method=method, percentile=92.0, k_sigma=2.0, rolling_window=20),
            )
            assert det.predicted_anomalies.shape == (150,)
            m = compute_anomaly_detection_metrics(inj.labels, det.predicted_anomalies, det.residual_combined)
            assert 0.0 <= m["precision"] <= 1.0
            assert 0.0 <= m["recall"] <= 1.0
            assert 0.0 <= m["f1_score"] <= 1.0


def test_mape_zero_denominator_and_paper_comparison_no_fabrication():
    y_true = np.array([[0.0, 0.5], [0.0, 0.0]], dtype=np.float64)
    y_pred = np.array([[0.1, 0.4], [0.1, 0.1]], dtype=np.float64)
    fm = compute_dual_target_forecasting_metrics(y_true, y_pred)
    assert fm["packets"]["mape"] is None  # all zeros in packet target handled safely

    cmp_df = build_forecasting_comparison_df({"Persistence": fm})
    lstm_row = cmp_df[cmp_df["Model"] == "LSTM"].iloc[0]
    assert lstm_row["Our Status"] == "Not Available"
    assert lstm_row["Our Packet MAE"] == "Not Available"

    is_comp, warn = check_paper_comparability("Demo CESNET", True, is_demonstration_data=True)
    assert is_comp is False
    assert "synthetic demonstration" in warn.lower()


def test_experiment_logging_and_csv_pdf_export(tmp_path):
    reg_json = tmp_path / "reg.json"
    reg_csv = tmp_path / "reg.csv"
    rec = ExperimentRecord(
        dataset_name="Demo CESNET",
        dataset_source="Built-in Demo",
        is_demonstration_data=True,
        target_mode="precomputed",
        is_exact_tcp_udp=True,
        selected_features=["tcp_udp_ratio_packets", "tcp_udp_ratio_bytes"],
        train_val_test_split={"train": 0.7, "val": 0.15, "test": 0.15},
        observation_window=24,
        prediction_horizon=1,
        model_architecture="LSTM",
        hyperparameters={"epochs": 10},
        random_seed=42,
        training_duration_sec=1.25,
        forecasting_metrics={"packets": {"mae": 0.05, "rmse": 0.07, "r2": 0.4}, "bytes": {"mae": 0.06, "rmse": 0.08, "r2": 0.35}},
    )
    save_experiment(rec, registry_path=reg_json, csv_path=reg_csv)
    loaded = load_experiments(reg_json)
    assert len(loaded) == 1
    assert reg_csv.exists()

    cmp_df = build_forecasting_comparison_df({})
    csv_bytes = export_report_csv({"dataset_name": "Demo", "is_demonstration_data": True}, cmp_df)
    assert b"NetTwin AI" in csv_bytes

    pdf_bytes = export_report_pdf(
        dataset_info={"dataset_name": "Demo", "dataset_source": "UnitTest", "is_demonstration_data": True, "n_rows": 100, "n_cols": 5, "formulation_note": "Test"},
        exp_config={"observation_window": 24, "prediction_horizon": 1},
        training_summary=[{"Model": "LSTM", "Type": "neural", "Best Epoch": 3, "Duration (s)": 1.2, "Packet MAE": 0.05, "Byte MAE": 0.06}],
        comparison_df=cmp_df,
        anomaly_summary={"precision": 0.9, "recall": 0.85, "f1_score": 0.87},
        comparability_warning="Demonstration test only.",
        y_actual=np.random.rand(40, 2),
        y_pred=np.random.rand(40, 2),
    )
    assert pdf_bytes.startswith(b"%PDF-")


def test_cli_end_to_end_pipeline(tmp_path):
    from run_pipeline import run_cli_pipeline

    cesnet_csv = tmp_path / "mini_cesnet.csv"
    iot_csv = tmp_path / "mini_iot23.csv"
    generate_demo_cesnet_timeseries(n_samples=220, seed=7).to_csv(cesnet_csv, index=False)
    generate_demo_iot23_dataset(n_samples=160, seed=19).to_csv(iot_csv, index=False)

    out = run_cli_pipeline(
        data_path=cesnet_csv,
        ood_path=iot_csv,
        models=["Persistence", "LSTM"],
        window=12,
        horizon=1,
        epochs=2,
        hidden_size=16,
        inject_mode="Spike",
        save_reports=False,
    )
    assert out["best_model"] in {"Persistence", "LSTM"}
    assert "Persistence" in out["metrics_by_model"]
    assert "LSTM" in out["metrics_by_model"]
    assert len(out["anomaly_results"]) == 1

