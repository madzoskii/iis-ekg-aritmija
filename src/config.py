"""Configuration constants for MIT-BIH Arrhythmia inter-patient classification.

Follows the AAMI EC57 standard and the inter-patient DS1/DS2 split defined by
de Chazal, O'Dwyer, and Reilly (IEEE Trans. Biomed. Eng., 2004).
"""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

RANDOM_SEED = 42
FS = 360  # MIT-BIH sampling frequency in Hz

# Beat window around R-peak: 90 samples (0.25 s) before + 126 samples (0.35 s) after = 216 samples (0.60 s)
WIN_BEFORE = 90
WIN_AFTER = 126
BEAT_LEN = WIN_BEFORE + WIN_AFTER

# Zero-phase Butterworth bandpass filter parameters (Hz)
BANDPASS_LOW = 0.5
BANDPASS_HIGH = 40.0
BANDPASS_ORDER = 4

# AAMI EC57 beat annotation mapping (4 primary clinical classes; Q has <16 beats across non-paced DS1+DS2)
AAMI_MAP = {
    "N": "N", "L": "N", "R": "N", "e": "N", "j": "N",
    "A": "S", "a": "S", "J": "S", "S": "S",
    "V": "V", "E": "V",
    "F": "F",
}
CLASS_NAMES = ["N", "S", "V", "F"]
CLASS_LABELS_MK = {
    "N": "Нормални (N)",
    "S": "Суправентрикуларни (S)",
    "V": "Вентрикуларни (V)",
    "F": "Фузиони (F)",
}
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASS_NAMES)}

# Official de Chazal et al. (2004) inter-patient split (44 non-paced records; excludes paced 102, 104, 107, 217)
DS1_RECORDS = [
    "101", "106", "108", "109", "112", "114", "115", "116", "118", "119", "122",
    "124", "201", "203", "205", "207", "208", "209", "215", "220", "223", "230",
]
DS2_RECORDS = [
    "100", "103", "105", "111", "113", "117", "121", "123", "200", "202", "210",
    "212", "213", "214", "219", "221", "222", "228", "231", "232", "233", "234",
]

# Patient-level validation subset carved strictly out of DS1 (never touches DS2)
# Selected to preserve representation of all four AAMI classes (N, S, V, F)
DS1_VAL_RECORDS = ["106", "114", "208", "209", "223"]
DS1_TRAIN_RECORDS = [r for r in DS1_RECORDS if r not in DS1_VAL_RECORDS]

ALL_RECORDS = sorted(DS1_RECORDS + DS2_RECORDS)
