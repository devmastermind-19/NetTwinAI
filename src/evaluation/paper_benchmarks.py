"""Reference benchmark values from Sengendo & Granelli (2026) and honest comparison helpers."""

from typing import Any, Dict, List, Optional, Tuple
import pandas as pd


# Reference values reported in Sengendo & Granelli (Computer Networks 282, 2026, Table 6)
PAPER_FORECASTING_BENCHMARKS: Dict[str, Dict[str, Optional[float]]] = {
    "Persistence": {
        "packet_mae": 0.1005,
        "byte_mae": 0.1067,
        "packet_rmse": 0.1290,
        "byte_rmse": 0.1379,
        "packet_mape": 21.00,
        "byte_mape": 21.82,
        "packet_r2": -0.158,
        "byte_r2": -0.247,
        "packet_dir_acc": 35.12,
        "byte_dir_acc": 34.37,
    },
    "Random Forest": {
        "packet_mae": 0.0815,
        "byte_mae": 0.0850,
        "packet_rmse": 0.1038,
        "byte_rmse": 0.1088,
        "packet_mape": 17.18,
        "byte_mape": 17.50,
        "packet_r2": 0.2502,
        "byte_r2": 0.2237,
        "packet_dir_acc": 39.22,
        "byte_dir_acc": 39.37,
    },
    "LSTM": {
        "packet_mae": 0.0796,
        "byte_mae": 0.0822,
        "packet_rmse": 0.1028,
        "byte_rmse": 0.1064,
        "packet_mape": 16.25,
        "byte_mape": 16.60,
        "packet_r2": 0.2675,
        "byte_r2": 0.2567,
        "packet_dir_acc": 29.58,
        "byte_dir_acc": 29.58,
    },
    "CNN-LSTM": {
        "packet_mae": 0.0801,
        "byte_mae": 0.0846,
        "packet_rmse": 0.1027,
        "byte_rmse": 0.1083,
        "packet_mape": 16.59,
        "byte_mape": 17.85,
        "packet_r2": 0.2804,
        "byte_r2": 0.2311,
        "packet_dir_acc": 30.66,
        "byte_dir_acc": 30.66,
    },
    "GRU": {
        "packet_mae": None,
        "byte_mae": None,
        "packet_rmse": None,
        "byte_rmse": None,
        "packet_mape": None,
        "byte_mape": None,
        "packet_r2": None,
        "byte_r2": None,
        "packet_dir_acc": None,
        "byte_dir_acc": None,
    },
}

# Reference OOD IoT-23 detection rates reported in Figs. 11 & 12 of the paper
PAPER_ANOMALY_BENCHMARKS: Dict[str, Dict[str, float]] = {
    "DDoS": {"AegisNet": 89.0, "LSTM": 83.4},
    "ProxMirai / PortScan": {"AegisNet": 80.8, "LSTM": 79.2},
    "Okiru": {"AegisNet": 29.4, "LSTM": 38.1},
    "C&C + Heartbeat": {"AegisNet": 71.4, "LSTM": 57.1},
}


def check_paper_comparability(
    dataset_name: str,
    is_exact_tcp_udp: bool,
    is_demonstration_data: bool = False,
) -> Tuple[bool, str]:
    """Return whether conditions match the original paper and an explicit scientific warning if not."""
    ds_low = (dataset_name or "").lower()
    if is_demonstration_data:
        return (
            False,
            "Non-Comparable Conditions (Demonstration Data): The current experiment uses synthetic "
            "demonstration data rather than the real CESNET-TimeSeries24 (30,836 samples) or IoT-23 captures "
            "from Sengendo & Granelli (2026). Side-by-side comparison is illustrative only.",
        )
    if "cesnet" not in ds_low or not is_exact_tcp_udp:
        return (
            False,
            f"Non-Comparable Conditions: Current dataset ('{dataset_name or 'Unknown'}') or target "
            "formulation differs from the original paper's CESNET-TimeSeries24 10-minute dataset and exact "
            "TCP/UDP ratios. Absolute metrics are not directly comparable under identical conditions.",
        )
    return (
        True,
        "Dataset matches CESNET-TimeSeries24 schema with exact TCP/UDP targets. Check split lengths and "
        "observation window settings when comparing absolute metrics.",
    )


def compute_improvement_over_persistence(
    value: Optional[float],
    persistence_value: Optional[float],
    lower_is_better: bool = True,
) -> Optional[float]:
    """Compute percentage improvement over the Persistence baseline."""
    if value is None or persistence_value is None or abs(persistence_value) < 1e-12:
        return None
    if lower_is_better:
        return round(((persistence_value - value) / abs(persistence_value)) * 100.0, 2)
    return round(((value - persistence_value) / abs(persistence_value)) * 100.0, 2)


def build_forecasting_comparison_df(
    our_metrics_by_model: Dict[str, Dict[str, Dict[str, Optional[float]]]],
    models_to_include: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Build a unified comparison table separating Original Paper and Our Experimental results.

    Never fabricates missing results: untrained models display 'Not Available'.
    """
    if models_to_include is None:
        models_to_include = ["Persistence", "Random Forest", "LSTM", "GRU", "CNN-LSTM", "AegisNet", "Gradient Boosting"]

    our_pers = our_metrics_by_model.get("Persistence")
    paper_pers = PAPER_FORECASTING_BENCHMARKS.get("Persistence", {})

    rows = []
    for model_name in models_to_include:
        paper_ref = PAPER_FORECASTING_BENCHMARKS.get(model_name, {})
        ours = our_metrics_by_model.get(model_name)

        p_pkt_mae = paper_ref.get("packet_mae")
        p_byt_mae = paper_ref.get("byte_mae")
        p_pkt_rmse = paper_ref.get("packet_rmse")
        p_byt_rmse = paper_ref.get("byte_rmse")

        if ours is not None:
            o_pkt_mae = ours["packets"].get("mae")
            o_byt_mae = ours["bytes"].get("mae")
            o_pkt_rmse = ours["packets"].get("rmse")
            o_byt_rmse = ours["bytes"].get("rmse")
            o_pkt_r2 = ours["packets"].get("r2")
            o_byt_r2 = ours["bytes"].get("r2")
            o_pkt_dir = ours["packets"].get("directional_accuracy")
            o_byt_dir = ours["bytes"].get("directional_accuracy")
            o_imp_pkt_mae = (
                compute_improvement_over_persistence(o_pkt_mae, our_pers["packets"]["mae"])
                if our_pers and model_name != "Persistence"
                else None
            )
            o_imp_byt_mae = (
                compute_improvement_over_persistence(o_byt_mae, our_pers["bytes"]["mae"])
                if our_pers and model_name != "Persistence"
                else None
            )
            status = "Trained"
        else:
            o_pkt_mae = o_byt_mae = o_pkt_rmse = o_byt_rmse = None
            o_pkt_r2 = o_byt_r2 = o_pkt_dir = o_byt_dir = None
            o_imp_pkt_mae = o_imp_byt_mae = None
            status = "Not Available"

        p_imp_pkt_mae = (
            compute_improvement_over_persistence(p_pkt_mae, paper_pers.get("packet_mae"))
            if model_name != "Persistence"
            else None
        )

        rows.append(
            {
                "Model": model_name,
                "Our Status": status,
                "Paper Packet MAE": p_pkt_mae if p_pkt_mae is not None else "Not Available",
                "Our Packet MAE": o_pkt_mae if o_pkt_mae is not None else "Not Available",
                "Paper Byte MAE": p_byt_mae if p_byt_mae is not None else "Not Available",
                "Our Byte MAE": o_byt_mae if o_byt_mae is not None else "Not Available",
                "Paper Packet RMSE": p_pkt_rmse if p_pkt_rmse is not None else "Not Available",
                "Our Packet RMSE": o_pkt_rmse if o_pkt_rmse is not None else "Not Available",
                "Paper Byte RMSE": p_byt_rmse if p_byt_rmse is not None else "Not Available",
                "Our Byte RMSE": o_byt_rmse if o_byt_rmse is not None else "Not Available",
                "Our Packet R2": o_pkt_r2 if o_pkt_r2 is not None else "Not Available",
                "Our Byte R2": o_byt_r2 if o_byt_r2 is not None else "Not Available",
                "Our Packet DirAcc (%)": o_pkt_dir if o_pkt_dir is not None else "Not Available",
                "Our Byte DirAcc (%)": o_byt_dir if o_byt_dir is not None else "Not Available",
                "Paper Pkt MAE Imp vs Pers (%)": p_imp_pkt_mae if p_imp_pkt_mae is not None else "Not Available",
                "Our Pkt MAE Imp vs Pers (%)": o_imp_pkt_mae if o_imp_pkt_mae is not None else "Not Available",
                "Our Byt MAE Imp vs Pers (%)": o_imp_byt_mae if o_imp_byt_mae is not None else "Not Available",
            }
        )
    return pd.DataFrame(rows)


def build_anomaly_comparison_df(
    our_per_attack_by_model: Optional[Dict[str, Dict[str, Dict[str, float]]]] = None,
) -> pd.DataFrame:
    """Compare original paper IoT-23 attack detection rates with our observed OOD detection rates."""
    rows = []
    our_map = our_per_attack_by_model or {}

    def _lookup_attack(model_rates: Dict[str, Dict[str, float]], attack_key: str) -> Any:
        if not model_rates:
            return "Not Available"
        ak_low = attack_key.lower()
        for k, v in model_rates.items():
            kl = k.lower()
            if ak_low == "ddos" and "ddos" in kl:
                return v.get("detection_rate_pct", "Not Available")
            if "portscan" in ak_low and ("portscan" in kl or "mirai" in kl):
                return v.get("detection_rate_pct", "Not Available")
            if "okiru" in ak_low and "okiru" in kl:
                return v.get("detection_rate_pct", "Not Available")
            if "heartbeat" in ak_low and ("heartbeat" in kl or "c&c" in kl):
                return v.get("detection_rate_pct", "Not Available")
        return "Not Available"

    for attack_name, refs in PAPER_ANOMALY_BENCHMARKS.items():
        row: Dict[str, Any] = {
            "Attack Category": attack_name,
            "Paper AegisNet (%)": refs["AegisNet"],
            "Paper LSTM (%)": refs["LSTM"],
        }
        for model_name, rates in our_map.items():
            row[f"Our {model_name} (%)"] = _lookup_attack(rates, attack_name)
        rows.append(row)
    return pd.DataFrame(rows)
