"""Automatic CSV schema detection, feature classification, and column mapping validation."""

from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Tuple
import re

import numpy as np
import pandas as pd


@dataclass
class ColumnMapping:
    """Maps dataset columns to canonical Network Digital Twin roles."""

    timestamp_col: Optional[str] = None
    packet_ratio_col: Optional[str] = None
    byte_ratio_col: Optional[str] = None
    tcp_packets_col: Optional[str] = None
    udp_packets_col: Optional[str] = None
    tcp_bytes_col: Optional[str] = None
    udp_bytes_col: Optional[str] = None
    protocol_col: Optional[str] = None
    total_packets_col: Optional[str] = None
    total_bytes_col: Optional[str] = None
    orig_packets_col: Optional[str] = None
    resp_packets_col: Optional[str] = None
    orig_bytes_col: Optional[str] = None
    resp_bytes_col: Optional[str] = None
    duration_col: Optional[str] = None
    label_col: Optional[str] = None
    auxiliary_cols: List[str] = field(default_factory=list)
    aggregation_interval: str = "10min"

    def to_dict(self) -> Dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict) -> "ColumnMapping":
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid)

    def determine_target_mode(self) -> str:
        """Identify how TCP/UDP packet and byte ratios will be derived."""
        if self.packet_ratio_col and self.byte_ratio_col:
            return "precomputed"
        if (
            self.tcp_packets_col
            and self.udp_packets_col
            and self.tcp_bytes_col
            and self.udp_bytes_col
        ):
            return "protocol_counts"
        if self.protocol_col and (
            (self.total_packets_col or (self.orig_packets_col and self.resp_packets_col))
            and (self.total_bytes_col or (self.orig_bytes_col and self.resp_bytes_col))
        ):
            return "protocol_aggregation"
        if (
            self.orig_packets_col
            and self.resp_packets_col
            and self.orig_bytes_col
            and self.resp_bytes_col
        ):
            return "proxy_directional"
        return "invalid"


@dataclass
class DatasetInspection:
    """Summary diagnostics produced when inspecting a dataset."""

    n_rows: int
    n_cols: int
    detected_profile: str
    columns: List[str]
    numeric_columns: List[str]
    categorical_columns: List[str]
    detected_features: Dict[str, List[str]]
    missing_counts: Dict[str, int]
    missing_pct: Dict[str, float]
    duplicate_rows: int
    memory_mb: float
    summary_stats: pd.DataFrame
    suggested_mapping: ColumnMapping
    target_mode: str
    warnings: List[str] = field(default_factory=list)


def _match_columns(columns: List[str], patterns: List[str]) -> List[str]:
    matched = []
    for col in columns:
        norm = re.sub(r"[^a-z0-9_]", "_", col.strip().lower())
        if any(re.search(pat, norm) for pat in patterns):
            matched.append(col)
    return matched


def _detect_dataset_profile(columns: List[str]) -> str:
    lower_set = {c.strip().lower() for c in columns}
    if "tcp_udp_ratio_packets" in lower_set and "tcp_udp_ratio_bytes" in lower_set:
        return "CESNET-TimeSeries24"
    if {"orig_pkts", "resp_pkts", "orig_bytes", "resp_bytes"}.issubset(lower_set):
        return "IoT-23"
    if any("total fwd packets" in c or "flow duration" in c or "fwd packet" in c for c in lower_set):
        return "CIC-IDS2017"
    if {"spkts", "dpkts", "sbytes", "dbytes", "proto"}.issubset(lower_set):
        return "UNSW-NB15"
    return "Custom CSV"


def suggest_column_mapping(df: pd.DataFrame) -> ColumnMapping:
    """Heuristically map dataset columns without assuming fixed column names."""
    cols = list(df.columns)
    lower_map = {c.strip().lower(): c for c in cols}

    def pick_exact(candidates: List[str]) -> Optional[str]:
        for cand in candidates:
            if cand in lower_map:
                return lower_map[cand]
        return None

    def pick_pattern(patterns: List[str], exclude: Optional[List[str]] = None) -> Optional[str]:
        excl = set(exclude or [])
        for col in _match_columns(cols, patterns):
            if col not in excl:
                return col
        return None

    timestamp_col = pick_exact(
        ["timestamp", "time", "id_time", "ts", "datetime", "date", "stime", "start_time"]
    ) or pick_pattern([r"time", r"date", r"^ts$"])

    packet_ratio_col = pick_exact(["tcp_udp_ratio_packets", "packet_ratio", "ratio_packets"])
    byte_ratio_col = pick_exact(["tcp_udp_ratio_bytes", "byte_ratio", "ratio_bytes"])

    tcp_packets_col = pick_exact(["tcp_packets", "tcp_pkts", "n_tcp_packets"]) or pick_pattern(
        [r"tcp.*(pkt|packet)", r"(pkt|packet).*tcp"]
    )
    udp_packets_col = pick_exact(["udp_packets", "udp_pkts", "n_udp_packets"]) or pick_pattern(
        [r"udp.*(pkt|packet)", r"(pkt|packet).*udp"]
    )
    tcp_bytes_col = pick_exact(["tcp_bytes", "n_tcp_bytes"]) or pick_pattern(
        [r"tcp.*byte", r"byte.*tcp"]
    )
    udp_bytes_col = pick_exact(["udp_bytes", "n_udp_bytes"]) or pick_pattern(
        [r"udp.*byte", r"byte.*udp"]
    )

    protocol_col = pick_exact(["protocol", "proto", "l4_proto"]) or pick_pattern(
        [r"^proto", r"protocol"]
    )

    total_packets_col = pick_exact(
        ["n_packets", "total_packets", "packets", "pkts", "tot_pkts"]
    ) or pick_pattern(
        [r"^(n_|tot_|total_)?(pkts|packets)$", r"packet_count"],
        exclude=[x for x in [tcp_packets_col, udp_packets_col] if x],
    )
    total_bytes_col = pick_exact(
        ["n_bytes", "total_bytes", "bytes", "tot_bytes"]
    ) or pick_pattern(
        [r"^(n_|tot_|total_)?bytes$", r"byte_count"],
        exclude=[x for x in [tcp_bytes_col, udp_bytes_col] if x],
    )

    orig_packets_col = pick_exact(
        ["orig_pkts", "spkts", "total fwd packets", "tot_fwd_pkts", "fwd_packets"]
    ) or pick_pattern([r"orig.*pkt", r"fwd.*packet", r"^spkts$"])
    resp_packets_col = pick_exact(
        ["resp_pkts", "dpkts", "total backward packets", "tot_bwd_pkts", "bwd_packets"]
    ) or pick_pattern([r"resp.*pkt", r"(bwd|backward).*packet", r"^dpkts$"])

    orig_bytes_col = pick_exact(
        ["orig_bytes", "sbytes", "total length of fwd packets", "fwd_bytes"]
    ) or pick_pattern([r"orig.*byte", r"fwd.*byte", r"^sbytes$"])
    resp_bytes_col = pick_exact(
        ["resp_bytes", "dbytes", "total length of bwd packets", "bwd_bytes"]
    ) or pick_pattern([r"resp.*byte", r"(bwd|backward).*byte", r"^dbytes$"])

    duration_col = pick_exact(["duration", "flow duration", "dur"]) or pick_pattern(
        [r"duration", r"^dur$"]
    )
    label_col = pick_exact(
        ["label", "attack_cat", "attack", "is_anomaly", "anomaly", "class"]
    ) or pick_pattern([r"^label$", r"attack", r"anomal"])

    mapped_core = {
        x
        for x in [
            timestamp_col,
            packet_ratio_col,
            byte_ratio_col,
            tcp_packets_col,
            udp_packets_col,
            tcp_bytes_col,
            udp_bytes_col,
            protocol_col,
            label_col,
        ]
        if x is not None
    }
    numeric_cols = list(df.select_dtypes(include=[np.number]).columns)
    auxiliary_cols = [c for c in numeric_cols if c not in mapped_core]

    return ColumnMapping(
        timestamp_col=timestamp_col,
        packet_ratio_col=packet_ratio_col,
        byte_ratio_col=byte_ratio_col,
        tcp_packets_col=tcp_packets_col,
        udp_packets_col=udp_packets_col,
        tcp_bytes_col=tcp_bytes_col,
        udp_bytes_col=udp_bytes_col,
        protocol_col=protocol_col,
        total_packets_col=total_packets_col,
        total_bytes_col=total_bytes_col,
        orig_packets_col=orig_packets_col,
        resp_packets_col=resp_packets_col,
        orig_bytes_col=orig_bytes_col,
        resp_bytes_col=resp_bytes_col,
        duration_col=duration_col,
        label_col=label_col,
        auxiliary_cols=auxiliary_cols,
    )


def validate_mapping(df: pd.DataFrame, mapping: ColumnMapping) -> Tuple[bool, List[str], List[str]]:
    """Validate that required features exist before preprocessing or training.

    Returns:
        (is_valid, errors, warnings)
    """
    errors: List[str] = []
    warnings: List[str] = []
    cols = set(df.columns)

    def check_exists(col_name: Optional[str], role: str) -> None:
        if col_name is not None and col_name not in cols:
            errors.append(f"Mapped {role} column '{col_name}' does not exist in dataset.")

    for col_val, role in [
        (mapping.timestamp_col, "timestamp"),
        (mapping.packet_ratio_col, "packet ratio"),
        (mapping.byte_ratio_col, "byte ratio"),
        (mapping.tcp_packets_col, "TCP packets"),
        (mapping.udp_packets_col, "UDP packets"),
        (mapping.tcp_bytes_col, "TCP bytes"),
        (mapping.udp_bytes_col, "UDP bytes"),
        (mapping.protocol_col, "protocol"),
        (mapping.total_packets_col, "total packets"),
        (mapping.total_bytes_col, "total bytes"),
        (mapping.orig_packets_col, "orig/fwd packets"),
        (mapping.resp_packets_col, "resp/bwd packets"),
        (mapping.orig_bytes_col, "orig/fwd bytes"),
        (mapping.resp_bytes_col, "resp/bwd bytes"),
        (mapping.duration_col, "duration"),
        (mapping.label_col, "label"),
    ]:
        check_exists(col_val, role)

    mode = mapping.determine_target_mode()
    if mode == "invalid":
        errors.append(
            "Cannot formulate dual targets (TCP/UDP packet ratio and byte ratio). "
            "Map either: (1) pre-computed packet & byte ratio columns, "
            "(2) explicit TCP & UDP packet and byte count columns, "
            "(3) a protocol column alongside packet & byte counts for chronological aggregation, or "
            "(4) directional packet/byte columns (orig/resp) as a documented proxy formulation."
        )
    elif mode == "protocol_aggregation":
        if not mapping.timestamp_col:
            errors.append(
                "Flow-level protocol aggregation requires a timestamp column to bin traffic chronologically."
            )
    elif mode == "proxy_directional":
        warnings.append(
            "Exact TCP/UDP protocol counts or protocol column are unavailable. "
            "Using directional proxy ratio orig/(orig+resp) as documented in Sengendo & Granelli (2026) Section 3.2.3 "
            "instead of true TCP/UDP protocol ratios; forward/backward counts are NOT misinterpreted as TCP/UDP."
        )

    if not mapping.timestamp_col:
        warnings.append(
            "No timestamp column mapped. Preserving original row order as chronological sequence."
        )

    return len(errors) == 0, errors, warnings


def inspect_dataframe(df: pd.DataFrame) -> DatasetInspection:
    """Inspect a dataframe for dimensions, feature types, missing values, duplicates, and mapping."""
    cols = list(df.columns)
    numeric_cols = list(df.select_dtypes(include=[np.number]).columns)
    cat_cols = [c for c in cols if c not in numeric_cols]

    detected_features = {
        "packet": _match_columns(cols, [r"pkt", r"packet"]),
        "byte": _match_columns(cols, [r"byte"]),
        "duration": _match_columns(cols, [r"dur", r"duration"]),
        "protocol": _match_columns(cols, [r"proto"]),
        "timestamp": _match_columns(cols, [r"time", r"date", r"^ts$"]),
        "label": _match_columns(cols, [r"label", r"attack", r"anomal", r"class"]),
    }

    missing_series = df.isna().sum()
    missing_counts = {str(k): int(v) for k, v in missing_series.items()}
    n_rows = len(df)
    missing_pct = {
        str(k): round((int(v) / n_rows) * 100.0, 2) if n_rows > 0 else 0.0
        for k, v in missing_series.items()
    }
    duplicate_rows = int(df.duplicated().sum()) if n_rows > 0 else 0
    memory_mb = round(float(df.memory_usage(deep=True).sum()) / (1024.0 * 1024.0), 3)

    if numeric_cols:
        summary_stats = df[numeric_cols].describe().T.reset_index().rename(columns={"index": "feature"})
    else:
        summary_stats = pd.DataFrame(columns=["feature", "count", "mean", "std", "min", "max"])

    suggested = suggest_column_mapping(df)
    mode = suggested.determine_target_mode()
    _, _, warnings = validate_mapping(df, suggested)

    return DatasetInspection(
        n_rows=n_rows,
        n_cols=len(cols),
        detected_profile=_detect_dataset_profile(cols),
        columns=cols,
        numeric_columns=numeric_cols,
        categorical_columns=cat_cols,
        detected_features=detected_features,
        missing_counts=missing_counts,
        missing_pct=missing_pct,
        duplicate_rows=duplicate_rows,
        memory_mb=memory_mb,
        summary_stats=summary_stats,
        suggested_mapping=suggested,
        target_mode=mode,
        warnings=warnings,
    )
