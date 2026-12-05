"""Explicitly-labeled synthetic demonstration datasets for offline verification and UI demos.

NOTE: These generators produce synthetic traffic patterns ONLY for demonstration and testing
when real CESNET-TimeSeries24, CIC-IDS2017, UNSW-NB15, or IoT-23 CSV files are not locally present.
They must always be labeled as Demonstration Data and never reported as original benchmark captures.
"""

from pathlib import Path
import numpy as np
import pandas as pd

from src.config import DEMO_DATA_DIR, EPSILON


def generate_demo_cesnet_timeseries(
    n_samples: int = 2400,
    freq: str = "10min",
    seed: int = 42,
) -> pd.DataFrame:
    """Generate a synthetic CESNET-like 10-minute interval traffic dataset with 17 features."""
    rng = np.random.default_rng(seed)
    t = np.arange(n_samples, dtype=float)
    timestamps = pd.date_range("2025-01-01", periods=n_samples, freq=freq)

    # Diurnal + weekly cycles + AR(1) autocorrelated fluctuations (typical of backbone links)
    daily = np.sin(2 * np.pi * t / 144.0)
    half_daily = 0.45 * np.cos(2 * np.pi * t / 72.0 + 0.4)
    weekly = 0.25 * np.sin(2 * np.pi * t / (144.0 * 7.0))

    ar_pkt = np.zeros(n_samples)
    ar_byt = np.zeros(n_samples)
    for i in range(1, n_samples):
        ar_pkt[i] = 0.72 * ar_pkt[i - 1] + rng.normal(0.0, 0.045)
        ar_byt[i] = 0.76 * ar_byt[i - 1] + 0.35 * ar_pkt[i] + rng.normal(0.0, 0.035)

    tcp_packets = np.clip(1800 + 650 * daily + 260 * half_daily + 180 * weekly + 900 * ar_pkt + rng.normal(0, 80, n_samples), 80, None)
    udp_packets = np.clip(950 - 280 * daily + 180 * np.sin(2 * np.pi * t / 48.0) - 350 * ar_pkt + rng.normal(0, 65, n_samples), 40, None)

    avg_tcp_pkt_size = np.clip(720 + 90 * daily + rng.normal(0, 25, n_samples), 200, 1450)
    avg_udp_pkt_size = np.clip(380 + 45 * half_daily + rng.normal(0, 20, n_samples), 100, 1200)

    tcp_bytes = tcp_packets * avg_tcp_pkt_size * (1.0 + 0.15 * ar_byt)
    udp_bytes = udp_packets * avg_udp_pkt_size * (1.0 - 0.10 * ar_byt)
    tcp_bytes = np.clip(tcp_bytes, 1000, None)
    udp_bytes = np.clip(udp_bytes, 500, None)

    n_packets = tcp_packets + udp_packets
    n_bytes = tcp_bytes + udp_bytes
    n_flows = np.clip(0.18 * n_packets + rng.normal(0, 25, n_samples), 10, None)
    duration = np.clip(14.5 + 3.2 * daily + rng.normal(0, 1.1, n_samples), 0.5, None)
    ttl = np.clip(54.0 + 3.0 * np.sin(2 * np.pi * t / 144.0) + rng.normal(0, 1.5, n_samples), 20, 128)
    bytes_per_packet = n_bytes / (n_packets + EPSILON)
    packets_per_flow = n_packets / (n_flows + EPSILON)
    syn_rate = np.clip(0.12 + 0.03 * daily + rng.normal(0, 0.015, n_samples), 0.01, 0.6)
    ack_rate = np.clip(0.68 + 0.05 * daily + rng.normal(0, 0.02, n_samples), 0.1, 0.95)
    active_ips = np.clip(420 + 160 * daily + 50 * weekly + rng.normal(0, 22, n_samples), 20, None)
    active_ports = np.clip(95 + 35 * half_daily + rng.normal(0, 8, n_samples), 10, None)

    tcp_udp_ratio_packets = tcp_packets / (tcp_packets + udp_packets + EPSILON)
    tcp_udp_ratio_bytes = tcp_bytes / (tcp_bytes + udp_bytes + EPSILON)

    return pd.DataFrame(
        {
            "timestamp": timestamps,
            "tcp_udp_ratio_packets": np.round(tcp_udp_ratio_packets, 6),
            "tcp_udp_ratio_bytes": np.round(tcp_udp_ratio_bytes, 6),
            "tcp_packets": np.round(tcp_packets, 2),
            "udp_packets": np.round(udp_packets, 2),
            "tcp_bytes": np.round(tcp_bytes, 2),
            "udp_bytes": np.round(udp_bytes, 2),
            "n_flows": np.round(n_flows, 2),
            "n_packets": np.round(n_packets, 2),
            "n_bytes": np.round(n_bytes, 2),
            "duration": np.round(duration, 3),
            "ttl": np.round(ttl, 2),
            "bytes_per_packet": np.round(bytes_per_packet, 2),
            "packets_per_flow": np.round(packets_per_flow, 2),
            "syn_rate": np.round(syn_rate, 4),
            "ack_rate": np.round(ack_rate, 4),
            "active_ips": np.round(active_ips, 1),
            "active_ports": np.round(active_ports, 1),
        }
    )


def generate_demo_iot23_dataset(n_samples: int = 800, seed: int = 101) -> pd.DataFrame:
    """Generate a synthetic IoT-23-schema dataset with labeled attack segments for OOD testing."""
    rng = np.random.default_rng(seed)
    timestamps = pd.date_range("2025-02-01", periods=n_samples, freq="10min")
    t = np.arange(n_samples, dtype=float)

    daily = np.sin(2 * np.pi * t / 144.0)
    orig_pkts = np.clip(900 + 300 * daily + rng.normal(0, 60, n_samples), 20, None)
    resp_pkts = np.clip(520 - 110 * daily + rng.normal(0, 45, n_samples), 20, None)
    orig_bytes = orig_pkts * rng.uniform(500, 650, n_samples)
    resp_bytes = resp_pkts * rng.uniform(350, 480, n_samples)
    duration = np.clip(8.5 + 1.8 * daily + rng.normal(0, 0.8, n_samples), 0.2, None)
    missed_bytes = np.clip(rng.normal(12, 4, n_samples), 0, None)

    labels = np.array(["Benign"] * n_samples, dtype=object)

    # Inject labeled attack bursts proportionally to n_samples
    def _scaled_slice(frac_start: float, frac_end: float) -> slice:
        s = max(0, min(n_samples, int(round(frac_start * n_samples))))
        e = max(s, min(n_samples, int(round(frac_end * n_samples))))
        return slice(s, e)

    # 1. DDoS burst (high orig_pkts & orig_bytes spike)
    ddos_sl = _scaled_slice(0.25, 0.325)
    if ddos_sl.stop > ddos_sl.start:
        orig_pkts[ddos_sl] *= 4.2
        orig_bytes[ddos_sl] *= 3.8
        labels[ddos_sl] = "DDoS"

    # 2. PortScan burst (many small packets, low bytes per packet)
    ps_sl = _scaled_slice(0.45, 0.525)
    if ps_sl.stop > ps_sl.start:
        orig_pkts[ps_sl] *= 3.0
        resp_pkts[ps_sl] *= 0.25
        labels[ps_sl] = "PartOfAHorizontalPortScan"

    # 3. C&C-Heartbeat (periodic oscillation)
    cc_sl = _scaled_slice(0.65, 0.7125)
    cc_len = cc_sl.stop - cc_sl.start
    if cc_len > 0:
        osc = 1.0 + 0.85 * np.sin(2 * np.pi * np.arange(cc_len) / 5.0)
        orig_pkts[cc_sl] *= osc
        orig_bytes[cc_sl] *= osc
        labels[cc_sl] = "C&C-HeartBeat"

    # 4. Okiru (subtle low-rate shift)
    ok_sl = _scaled_slice(0.8125, 0.875)
    if ok_sl.stop > ok_sl.start:
        orig_pkts[ok_sl] *= 1.35
        orig_bytes[ok_sl] *= 1.30
        labels[ok_sl] = "Okiru"

    orig_ip_bytes = orig_bytes + orig_pkts * 40.0
    resp_ip_bytes = resp_bytes + resp_pkts * 40.0

    return pd.DataFrame(
        {
            "timestamp": timestamps,
            "duration": np.round(duration, 3),
            "orig_bytes": np.round(orig_bytes, 2),
            "resp_bytes": np.round(resp_bytes, 2),
            "orig_pkts": np.round(orig_pkts, 1),
            "resp_pkts": np.round(resp_pkts, 1),
            "orig_ip_bytes": np.round(orig_ip_bytes, 2),
            "resp_ip_bytes": np.round(resp_ip_bytes, 2),
            "missed_bytes": np.round(missed_bytes, 2),
            "label": labels,
        }
    )


def generate_demo_flow_dataset(n_flows: int = 6000, seed: int = 77) -> pd.DataFrame:
    """Generate synthetic flow-level records (with protocol column) to test chronological binning."""
    rng = np.random.default_rng(seed)
    start = pd.Timestamp("2025-03-01 00:00:00")
    offsets = np.sort(rng.integers(0, 3600 * 24, size=n_flows))
    timestamps = start + pd.to_timedelta(offsets, unit="s")

    protocols = rng.choice(["TCP", "UDP"], size=n_flows, p=[0.68, 0.32])
    pkts = rng.integers(2, 120, size=n_flows).astype(float)
    pkt_size = np.where(protocols == "TCP", rng.uniform(400, 1200, n_flows), rng.uniform(120, 600, n_flows))
    byt = pkts * pkt_size
    duration = rng.uniform(0.05, 12.0, size=n_flows)
    labels = np.array(["BENIGN"] * n_flows, dtype=object)
    # Mark a DDoS window in the last quarter
    attack_mask = offsets > (3600 * 18)
    attack_subset = attack_mask & (rng.random(n_flows) < 0.6)
    labels[attack_subset] = "DDoS"
    pkts[attack_subset] *= 4.0
    byt[attack_subset] *= 3.5

    return pd.DataFrame(
        {
            "timestamp": timestamps,
            "protocol": protocols,
            "total_packets": np.round(pkts, 0),
            "total_bytes": np.round(byt, 0),
            "flow_duration": np.round(duration, 3),
            "label": labels,
        }
    )


def materialize_demo_csvs(output_dir: Path = DEMO_DATA_DIR) -> dict:
    """Write explicitly-labeled synthetic demonstration CSV files to data/demo/."""
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "cesnet_demo": output_dir / "demo_cesnet_synthetic.csv",
        "flow_demo": output_dir / "demo_flow_synthetic.csv",
        "iot23_demo": output_dir / "demo_iot23_synthetic.csv",
    }
    generate_demo_cesnet_timeseries(n_samples=2400, seed=42).to_csv(paths["cesnet_demo"], index=False)
    generate_demo_flow_dataset(n_flows=6000, seed=77).to_csv(paths["flow_demo"], index=False)
    generate_demo_iot23_dataset(n_samples=800, seed=101).to_csv(paths["iot23_demo"], index=False)
    return paths

