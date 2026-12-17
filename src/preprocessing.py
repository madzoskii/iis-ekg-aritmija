"""Signal filtering, R-peak heartbeat segmentation, and feature extraction for MIT-BIH.

Extracts:
  1. Filtered & record-normalized 1D ECG heartbeat segments (length 216 samples @ 360 Hz).
  2. Temporal RR-interval context features (8 features, crucial for S vs. N separation).
  3. Compact morphological + spectral feature vector (36 features) for classical ML baselines.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy.signal import butter, sosfiltfilt
from scipy.stats import kurtosis, skew
import wfdb

from src.config import (
    AAMI_MAP,
    BANDPASS_HIGH,
    BANDPASS_LOW,
    BANDPASS_ORDER,
    BEAT_LEN,
    CLASS_NAMES,
    CLASS_TO_IDX,
    DATA_PROCESSED_DIR,
    DATA_RAW_DIR,
    DS1_RECORDS,
    DS2_RECORDS,
    FS,
    WIN_AFTER,
    WIN_BEFORE,
)


def bandpass_filter(signal: np.ndarray, fs: int = FS) -> np.ndarray:
    """Zero-phase Butterworth bandpass filter (0.5-40 Hz) removing wander and HF noise."""
    sos = butter(
        BANDPASS_ORDER,
        [BANDPASS_LOW / (0.5 * fs), BANDPASS_HIGH / (0.5 * fs)],
        btype="bandpass",
        output="sos",
    )
    return sosfiltfilt(sos, signal).astype(np.float32)


def extract_morphological_features(beats: np.ndarray) -> np.ndarray:
    """Compute handcrafted morphological & spectral features per heartbeat (N, 28)."""
    n = beats.shape[0]
    feats = np.zeros((n, 28), dtype=np.float32)

    # Sub-windows around R-peak (index WIN_BEFORE = 90):
    # P-region: [15:65], QRS-region: [72:108], ST-T region: [108:195]
    p_seg = beats[:, 15:65]
    qrs_seg = beats[:, 72:108]
    t_seg = beats[:, 108:195]

    # Global beat statistics (6)
    feats[:, 0] = beats.mean(axis=1)
    feats[:, 1] = beats.std(axis=1)
    feats[:, 2] = beats.min(axis=1)
    feats[:, 3] = beats.max(axis=1)
    feats[:, 4] = np.sqrt(np.mean(beats ** 2, axis=1))
    feats[:, 5] = np.percentile(beats, 95, axis=1) - np.percentile(beats, 5, axis=1)

    # Higher-order moments (2)
    feats[:, 6] = np.nan_to_num(skew(beats, axis=1), nan=0.0, posinf=0.0, neginf=0.0)
    feats[:, 7] = np.nan_to_num(kurtosis(beats, axis=1), nan=0.0, posinf=0.0, neginf=0.0)

    # P-wave region stats (4)
    feats[:, 8] = p_seg.mean(axis=1)
    feats[:, 9] = p_seg.std(axis=1)
    feats[:, 10] = p_seg.max(axis=1)
    feats[:, 11] = p_seg.min(axis=1)

    # QRS complex stats (6)
    feats[:, 12] = beats[:, WIN_BEFORE]  # R-peak amplitude
    feats[:, 13] = qrs_seg.max(axis=1) - qrs_seg.min(axis=1)  # QRS peak-to-peak
    feats[:, 14] = np.sqrt(np.mean(qrs_seg ** 2, axis=1))  # QRS RMS energy
    feats[:, 15] = np.sum(np.abs(np.diff(qrs_seg, axis=1)), axis=1)  # QRS curve length
    feats[:, 16] = np.argmax(qrs_seg, axis=1) / float(qrs_seg.shape[1])
    feats[:, 17] = np.argmin(qrs_seg, axis=1) / float(qrs_seg.shape[1])

    # ST-T wave region stats (4)
    feats[:, 18] = t_seg.mean(axis=1)
    feats[:, 19] = t_seg.std(axis=1)
    feats[:, 20] = t_seg.max(axis=1)
    feats[:, 21] = t_seg.min(axis=1)

    # Spectral band power ratios via rFFT (6)
    spec = np.abs(np.fft.rfft(beats, axis=1)) ** 2
    freqs = np.fft.rfftfreq(BEAT_LEN, d=1.0 / FS)
    total_pow = np.sum(spec, axis=1) + 1e-8
    bands = [(0.5, 5.0), (5.0, 10.0), (10.0, 15.0), (15.0, 25.0), (25.0, 40.0)]
    for idx, (lo, hi) in enumerate(bands):
        mask = (freqs >= lo) & (freqs < hi)
        feats[:, 22 + idx] = np.sum(spec[:, mask], axis=1) / total_pow
    # Spectral centroid (normalized)
    feats[:, 27] = (np.sum(spec * freqs[None, :], axis=1) / total_pow) / 40.0

    return feats


def process_record(record_id: str, raw_dir: Path = DATA_RAW_DIR) -> Dict[str, np.ndarray]:
    """Read one MIT-BIH record, select MLII lead, filter, and extract beat windows + RR features."""
    rec_path = str(raw_dir / record_id)
    record = wfdb.read_record(rec_path)
    ann = wfdb.read_annotations(rec_path, "atr")

    # Select MLII lead by name (important e.g. for record 114 where MLII is channel 1)
    lead_idx = record.sig_name.index("MLII") if "MLII" in record.sig_name else 0
    raw_sig = record.p_signal[:, lead_idx].astype(np.float64)
    if np.isnan(raw_sig).any():
        nan_mask = np.isnan(raw_sig)
        raw_sig[nan_mask] = np.interp(
            np.flatnonzero(nan_mask), np.flatnonzero(~nan_mask), raw_sig[~nan_mask]
        )

    filt_sig = bandpass_filter(raw_sig, fs=record.fs)
    # Per-record robust standardization (median & IQR-scaled or mean/std clipped)
    sig_mean = float(np.mean(filt_sig))
    sig_std = float(np.std(filt_sig)) + 1e-8
    norm_sig = ((filt_sig - sig_mean) / sig_std).astype(np.float32)

    # Keep all beat-level annotations (including Q/paced for accurate RR intervals)
    valid_beat_symbols = set(AAMI_MAP.keys()) | {"Q", "/", "f"}
    beat_indices = [
        i for i, sym in enumerate(ann.symbol) if sym in valid_beat_symbols
    ]
    r_peaks = ann.sample[beat_indices]
    symbols = [ann.symbol[i] for i in beat_indices]

    if len(r_peaks) < 3:
        return {}

    # Compute RR intervals in seconds for every detected beat
    rr_all = np.diff(r_peaks).astype(np.float32) / float(record.fs)
    avg_rr = float(np.median(rr_all))
    avg_rr = max(avg_rr, 0.25)

    beats_list: List[np.ndarray] = []
    rr_feats_list: List[List[float]] = []
    labels_list: List[int] = []
    r_pos_list: List[int] = []

    sig_len = len(norm_sig)
    for k in range(1, len(r_peaks) - 1):
        sym = symbols[k]
        if sym not in AAMI_MAP:
            continue
        pos = int(r_peaks[k])
        if pos - WIN_BEFORE < 0 or pos + WIN_AFTER > sig_len:
            continue

        pre_rr = float(r_peaks[k] - r_peaks[k - 1]) / float(record.fs)
        post_rr = float(r_peaks[k + 1] - r_peaks[k]) / float(record.fs)
        # Local RR: mean of up to 10 preceding RR intervals
        lo_idx = max(0, k - 10)
        local_rr = float(np.mean(rr_all[lo_idx:k])) if k > lo_idx else avg_rr
        local_rr = max(local_rr, 0.25)
        # Previous pre-RR for rhythm acceleration context
        prev_pre_rr = float(rr_all[k - 2]) if k >= 2 else pre_rr

        beat_win = norm_sig[pos - WIN_BEFORE : pos + WIN_AFTER]
        beats_list.append(beat_win)
        rr_feats_list.append([
            pre_rr,
            post_rr,
            local_rr,
            avg_rr,
            pre_rr / local_rr,
            post_rr / local_rr,
            pre_rr / avg_rr,
            (post_rr - pre_rr) / local_rr,
            (pre_rr - prev_pre_rr) / local_rr,
            pre_rr / (post_rr + 1e-4),
        ])
        labels_list.append(CLASS_TO_IDX[AAMI_MAP[sym]])
        r_pos_list.append(pos)

    beats_arr = np.asarray(beats_list, dtype=np.float32)
    rr_arr = np.asarray(rr_feats_list, dtype=np.float32)
    morph_arr = extract_morphological_features(beats_arr)
    labels_arr = np.asarray(labels_list, dtype=np.int64)
    rec_arr = np.full(len(labels_arr), record_id, dtype="<U4")
    rpos_arr = np.asarray(r_pos_list, dtype=np.int64)

    return {
        "beats": beats_arr,
        "rr": rr_arr,
        "morph": morph_arr,
        "y": labels_arr,
        "record": rec_arr,
        "r_pos": rpos_arr,
    }


def build_split(records: List[str]) -> Dict[str, np.ndarray]:
    parts = [process_record(r) for r in records]
    parts = [p for p in parts if p]
    return {
        k: np.concatenate([p[k] for p in parts], axis=0)
        for k in parts[0].keys()
    }


def run_preprocessing() -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    print("Preprocessing DS1 (22 train records)...")
    ds1 = build_split(DS1_RECORDS)
    print("Preprocessing DS2 (22 test records)...")
    ds2 = build_split(DS2_RECORDS)

    np.savez_compressed(DATA_PROCESSED_DIR / "ds1.npz", **ds1)
    np.savez_compressed(DATA_PROCESSED_DIR / "ds2.npz", **ds2)

    stats = {"DS1": {}, "DS2": {}}
    for split_name, data in [("DS1", ds1), ("DS2", ds2)]:
        counts = {
            CLASS_NAMES[i]: int(np.sum(data["y"] == i))
            for i in range(len(CLASS_NAMES))
        }
        stats[split_name] = {
            "total_beats": int(len(data["y"])),
            "num_records": int(len(np.unique(data["record"]))),
            "class_counts": counts,
        }
        print(f"{split_name}: total={len(data['y'])}, counts={counts}")

    (DATA_PROCESSED_DIR / "dataset_stats.json").write_text(
        json.dumps(stats, indent=2), encoding="utf-8"
    )
    return ds1, ds2


if __name__ == "__main__":
    run_preprocessing()
