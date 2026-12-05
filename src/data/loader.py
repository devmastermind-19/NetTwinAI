"""Memory-efficient CSV loading, Parquet caching, and protocol-aware target engineering."""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import io

import numpy as np
import pandas as pd

from src.config import EPSILON, PROCESSED_DATA_DIR, TARGET_COLUMNS
from src.data.schema import ColumnMapping, validate_mapping


BENIGN_LABEL_TOKENS = {"benign", "normal", "background", "legitimate", "0", "false", "no"}


@dataclass
class TargetBuildResult:
    """Processed chronological dataframe ready for sequence/tabular splitting."""

    df: pd.DataFrame
    target_mode: str
    is_exact_tcp_udp: bool
    formulation_note: str
    feature_columns: List[str]
    has_ground_truth_labels: bool
    attack_labels_series: Optional[pd.Series] = None


def load_csv_chunked(
    source: Union[str, Path, io.BytesIO, io.StringIO],
    max_rows: Optional[int] = None,
    chunksize: int = 50_000,
) -> pd.DataFrame:
    """Load a CSV file in chunks to stay well within an 8 GB RAM budget."""
    chunks: List[pd.DataFrame] = []
    rows_read = 0

    if hasattr(source, "seek"):
        source.seek(0)

    reader = pd.read_csv(source, chunksize=chunksize, low_memory=False)
    for chunk in reader:
        # Clean leading/trailing whitespace common in CIC-IDS2017 headers
        chunk.columns = [str(c).strip() for c in chunk.columns]
        if max_rows is not None and rows_read + len(chunk) > max_rows:
            needed = max_rows - rows_read
            if needed > 0:
                chunks.append(chunk.iloc[:needed].copy())
                rows_read += needed
            break
        chunks.append(chunk)
        rows_read += len(chunk)
        if max_rows is not None and rows_read >= max_rows:
            break

    if not chunks:
        return pd.DataFrame()
    return pd.concat(chunks, ignore_index=True)


def save_parquet(df: pd.DataFrame, name: str) -> Path:
    """Persist processed dataframe in Parquet format for fast, low-memory reloads."""
    safe_name = "".join(c if c.isalnum() or c in "-_" else "_" for c in name)
    path = PROCESSED_DATA_DIR / f"{safe_name}.parquet"
    df.to_parquet(path, index=False, engine="pyarrow")
    return path


def load_parquet(path: Union[str, Path]) -> pd.DataFrame:
    """Load a cached Parquet file."""
    return pd.read_parquet(Path(path), engine="pyarrow")


def encode_binary_anomaly_label(series: pd.Series) -> pd.Series:
    """Convert raw dataset labels into binary anomaly indicators (0=benign, 1=attack)."""
    if pd.api.types.is_numeric_dtype(series):
        return (pd.to_numeric(series, errors="coerce").fillna(0) != 0).astype(int)
    normalized = series.astype(str).str.strip().str.lower()
    return (~normalized.isin(BENIGN_LABEL_TOKENS)).astype(int)


def _is_tcp_protocol(series: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce") == 6
    s = series.astype(str).str.strip().str.lower()
    return s.isin({"tcp", "6", "6.0"})


def _is_udp_protocol(series: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce") == 17
    s = series.astype(str).str.strip().str.lower()
    return s.isin({"udp", "17", "17.0"})


def _parse_and_sort_timestamp(
    df: pd.DataFrame, timestamp_col: Optional[str]
) -> Tuple[pd.DataFrame, Optional[str]]:
    """Parse timestamps cleanly and sort chronologically."""
    out = df.copy()
    if timestamp_col and timestamp_col in out.columns:
        ts_raw = out[timestamp_col]
        if pd.api.types.is_numeric_dtype(ts_raw):
            # Detect epoch seconds vs milliseconds
            median_val = float(pd.to_numeric(ts_raw, errors="coerce").dropna().median() or 0.0)
            unit = "ms" if median_val > 1e11 else "s"
            parsed = pd.to_datetime(ts_raw, unit=unit, errors="coerce")
        else:
            parsed = pd.to_datetime(ts_raw, errors="coerce")

        valid_mask = parsed.notna()
        if valid_mask.sum() >= max(2, int(0.5 * len(out))):
            out = out.loc[valid_mask].copy()
            out["_ndt_timestamp"] = parsed.loc[valid_mask]
            out = out.sort_values("_ndt_timestamp", kind="mergesort").reset_index(drop=True)
            return out, "_ndt_timestamp"

    # Fallback synthetic index if timestamps absent or unparseable
    out["_ndt_timestamp"] = pd.date_range("2025-01-01", periods=len(out), freq="10min")
    return out, "_ndt_timestamp"


def _aggregate_flows_by_protocol(
    df: pd.DataFrame,
    mapping: ColumnMapping,
    ts_col: str,
) -> Tuple[pd.DataFrame, Optional[pd.Series]]:
    """Aggregate flow-level records chronologically into time bins using the actual protocol column."""
    work = df.copy()
    proto = work[mapping.protocol_col]
    is_tcp = _is_tcp_protocol(proto)
    is_udp = _is_udp_protocol(proto)

    if mapping.total_packets_col:
        pkts = pd.to_numeric(work[mapping.total_packets_col], errors="coerce").fillna(0.0).clip(lower=0.0)
    else:
        pkts = (
            pd.to_numeric(work[mapping.orig_packets_col], errors="coerce").fillna(0.0).clip(lower=0.0)
            + pd.to_numeric(work[mapping.resp_packets_col], errors="coerce").fillna(0.0).clip(lower=0.0)
        )

    if mapping.total_bytes_col:
        byt = pd.to_numeric(work[mapping.total_bytes_col], errors="coerce").fillna(0.0).clip(lower=0.0)
    else:
        byt = (
            pd.to_numeric(work[mapping.orig_bytes_col], errors="coerce").fillna(0.0).clip(lower=0.0)
            + pd.to_numeric(work[mapping.resp_bytes_col], errors="coerce").fillna(0.0).clip(lower=0.0)
        )

    work["_tcp_pkts"] = np.where(is_tcp, pkts, 0.0)
    work["_udp_pkts"] = np.where(is_udp, pkts, 0.0)
    work["_tcp_bytes"] = np.where(is_tcp, byt, 0.0)
    work["_udp_bytes"] = np.where(is_udp, byt, 0.0)
    work["_total_pkts"] = pkts
    work["_total_bytes"] = byt
    work["_flow_count"] = 1.0

    if mapping.label_col and mapping.label_col in work.columns:
        work["_is_attack"] = encode_binary_anomaly_label(work[mapping.label_col])
        work["_attack_cat"] = work[mapping.label_col].astype(str)

    aux_numeric = [
        c
        for c in mapping.auxiliary_cols
        if c in work.columns and pd.api.types.is_numeric_dtype(work[c])
    ]
    # Keep top informative auxiliary columns bounded for memory safety
    aux_numeric = aux_numeric[:12]

    work = work.set_index(ts_col)
    freq = mapping.aggregation_interval or "10min"

    agg_dict: Dict[str, str] = {
        "_tcp_pkts": "sum",
        "_udp_pkts": "sum",
        "_tcp_bytes": "sum",
        "_udp_bytes": "sum",
        "_total_pkts": "sum",
        "_total_bytes": "sum",
        "_flow_count": "sum",
    }
    for c in aux_numeric:
        agg_dict[c] = "mean"

    if "_is_attack" in work.columns:
        agg_dict["_is_attack"] = "max"

    binned = work.resample(freq).agg(agg_dict)
    # Keep only intervals with observed traffic flows
    binned = binned[binned["_flow_count"] > 0].copy()

    attack_cats = None
    if "_attack_cat" in work.columns:
        def _dominant_attack(s: pd.Series) -> str:
            non_benign = [v for v in s if str(v).strip().lower() not in BENIGN_LABEL_TOKENS]
            if not non_benign:
                return "Benign"
            return pd.Series(non_benign).mode().iloc[0]

        attack_cats = (
            work["_attack_cat"]
            .resample(freq)
            .apply(_dominant_attack)
            .loc[binned.index]
            .reset_index(drop=True)
        )

    binned = binned.reset_index().rename(columns={ts_col: "timestamp"})
    binned["tcp_packets"] = binned.pop("_tcp_pkts")
    binned["udp_packets"] = binned.pop("_udp_pkts")
    binned["tcp_bytes"] = binned.pop("_tcp_bytes")
    binned["udp_bytes"] = binned.pop("_udp_bytes")
    binned["n_packets"] = binned.pop("_total_pkts")
    binned["n_bytes"] = binned.pop("_total_bytes")
    binned["n_flows"] = binned.pop("_flow_count")

    binned[TARGET_COLUMNS[0]] = binned["tcp_packets"] / (
        binned["tcp_packets"] + binned["udp_packets"] + EPSILON
    )
    binned[TARGET_COLUMNS[1]] = binned["tcp_bytes"] / (
        binned["tcp_bytes"] + binned["udp_bytes"] + EPSILON
    )

    if "_is_attack" in binned.columns:
        binned["ground_truth_anomaly"] = binned.pop("_is_attack").astype(int)

    return binned, attack_cats


def build_target_dataframe(
    df: pd.DataFrame,
    mapping: ColumnMapping,
    drop_duplicates: bool = True,
    missing_strategy: str = "ffill_median",
) -> TargetBuildResult:
    """Clean raw data, enforce chronological ordering, and construct dual TCP/UDP ratio targets."""
    is_valid, errors, _ = validate_mapping(df, mapping)
    if not is_valid:
        raise ValueError("Invalid feature mapping: " + " | ".join(errors))

    work = df.copy()
    if drop_duplicates:
        work = work.drop_duplicates().reset_index(drop=True)

    work, ts_col = _parse_and_sort_timestamp(work, mapping.timestamp_col)
    mode = mapping.determine_target_mode()
    attack_cats: Optional[pd.Series] = None

    if mode == "protocol_aggregation":
        out, attack_cats = _aggregate_flows_by_protocol(work, mapping, ts_col)
        is_exact = True
        note = (
            f"Flow-level records aggregated into {mapping.aggregation_interval} chronological bins "
            f"using actual protocol column '{mapping.protocol_col}' (TCP=6 vs UDP=17)."
        )
    else:
        out = work.copy()
        if ts_col != "timestamp" and "timestamp" in out.columns:
            out = out.drop(columns=["timestamp"])
        out = out.rename(columns={ts_col: "timestamp"})
        if mode == "precomputed":
            out[TARGET_COLUMNS[0]] = pd.to_numeric(out[mapping.packet_ratio_col], errors="coerce")
            out[TARGET_COLUMNS[1]] = pd.to_numeric(out[mapping.byte_ratio_col], errors="coerce")
            is_exact = True
            note = (
                f"Using pre-computed TCP/UDP ratios ('{mapping.packet_ratio_col}', "
                f"'{mapping.byte_ratio_col}')."
            )
        elif mode == "protocol_counts":
            tcp_p = pd.to_numeric(out[mapping.tcp_packets_col], errors="coerce").fillna(0.0).clip(lower=0.0)
            udp_p = pd.to_numeric(out[mapping.udp_packets_col], errors="coerce").fillna(0.0).clip(lower=0.0)
            tcp_b = pd.to_numeric(out[mapping.tcp_bytes_col], errors="coerce").fillna(0.0).clip(lower=0.0)
            udp_b = pd.to_numeric(out[mapping.udp_bytes_col], errors="coerce").fillna(0.0).clip(lower=0.0)
            out[TARGET_COLUMNS[0]] = tcp_p / (tcp_p + udp_p + EPSILON)
            out[TARGET_COLUMNS[1]] = tcp_b / (tcp_b + udp_b + EPSILON)
            is_exact = True
            note = (
                "Computed exact TCP/UDP packet and byte ratios from protocol-specific counts "
                f"('{mapping.tcp_packets_col}', '{mapping.udp_packets_col}', "
                f"'{mapping.tcp_bytes_col}', '{mapping.udp_bytes_col}')."
            )
        else:
            # Documented proxy formulation (Paper Section 3.2.3)
            op = pd.to_numeric(out[mapping.orig_packets_col], errors="coerce").fillna(0.0).clip(lower=0.0)
            rp = pd.to_numeric(out[mapping.resp_packets_col], errors="coerce").fillna(0.0).clip(lower=0.0)
            ob = pd.to_numeric(out[mapping.orig_bytes_col], errors="coerce").fillna(0.0).clip(lower=0.0)
            rb = pd.to_numeric(out[mapping.resp_bytes_col], errors="coerce").fillna(0.0).clip(lower=0.0)
            out[TARGET_COLUMNS[0]] = op / (op + rp + EPSILON)
            out[TARGET_COLUMNS[1]] = ob / (ob + rb + EPSILON)
            is_exact = False
            note = (
                "LIMITATION — Proxy Target Formulation (Paper Section 3.2.3): Dataset lacks protocol-specific "
                "TCP/UDP counters and protocol column. Computing directional proxy ratios "
                f"orig/(orig+resp) from ('{mapping.orig_packets_col}', '{mapping.resp_packets_col}') and "
                f"('{mapping.orig_bytes_col}', '{mapping.resp_bytes_col}'). Results are NOT directly "
                "equivalent to true TCP/UDP ratios."
            )

        if mapping.label_col and mapping.label_col in out.columns:
            out["ground_truth_anomaly"] = encode_binary_anomaly_label(out[mapping.label_col])
            attack_cats = out[mapping.label_col].astype(str).reset_index(drop=True)

    # Select numeric model input features: targets first, followed by auxiliary numeric features
    candidate_aux = [
        c
        for c in out.columns
        if c not in {"timestamp", "ground_truth_anomaly", mapping.label_col}
        and c not in TARGET_COLUMNS
        and pd.api.types.is_numeric_dtype(out[c])
    ]
    if mapping.auxiliary_cols:
        requested = [c for c in mapping.auxiliary_cols if c in candidate_aux]
        # Include engineered protocol totals if created during aggregation
        engineered = [
            c
            for c in ["tcp_packets", "udp_packets", "tcp_bytes", "udp_bytes", "n_packets", "n_bytes", "n_flows"]
            if c in candidate_aux and c not in requested
        ]
        aux_features = requested + engineered
    else:
        aux_features = candidate_aux

    # Bound feature count gently to protect 8GB RAM laptops while keeping rich signals
    feature_columns = TARGET_COLUMNS + aux_features[:15]

    keep_cols = ["timestamp"] + feature_columns
    has_gt = "ground_truth_anomaly" in out.columns
    if has_gt:
        keep_cols.append("ground_truth_anomaly")

    result_df = out[keep_cols].copy()

    # Handle missing values cleanly
    for col in feature_columns:
        result_df[col] = pd.to_numeric(result_df[col], errors="coerce")
        result_df[col] = result_df[col].replace([np.inf, -np.inf], np.nan)

    if missing_strategy == "drop":
        valid_idx = result_df[feature_columns].notna().all(axis=1)
        result_df = result_df.loc[valid_idx].reset_index(drop=True)
        if attack_cats is not None:
            attack_cats = attack_cats.loc[valid_idx].reset_index(drop=True)
    elif missing_strategy == "zero":
        result_df[feature_columns] = result_df[feature_columns].fillna(0.0)
    else:
        # ffill then bfill then 0.0 (no future leakage when applied causally per column, bfill only for initial NaN)
        result_df[feature_columns] = result_df[feature_columns].ffill().bfill().fillna(0.0)

    # Clamp ratios into [0, 1]
    for t_col in TARGET_COLUMNS:
        result_df[t_col] = result_df[t_col].clip(0.0, 1.0)

    result_df = result_df.reset_index(drop=True)
    return TargetBuildResult(
        df=result_df,
        target_mode=mode,
        is_exact_tcp_udp=is_exact,
        formulation_note=note,
        feature_columns=feature_columns,
        has_ground_truth_labels=has_gt,
        attack_labels_series=attack_cats,
    )
