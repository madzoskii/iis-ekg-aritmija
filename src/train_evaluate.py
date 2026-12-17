"""End-to-end training & strict inter-patient (DS1 -> DS2) evaluation script.

Evaluates 5 models on the MIT-BIH Arrhythmia Database under AAMI EC57:
  1. Logistic Regression (handcrafted RR + morphological features)
  2. Random Forest (handcrafted RR + morphological features)
  3. HistGradientBoosting (handcrafted RR + morphological features)
  4. 1D-CNN (raw filtered ECG waveform only)
  5. Dual-Branch 1D-CNN + RR Fusion (ECG waveform + RR rhythm context)
"""
from __future__ import annotations

import json
import random
import time
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from src.config import (
    CLASS_NAMES,
    DATA_PROCESSED_DIR,
    DS1_TRAIN_RECORDS,
    DS1_VAL_RECORDS,
    RANDOM_SEED,
    RESULTS_DIR,
)
from src.models import ECG1DCNN, ECGDualBranchCNN


def seed_everything(seed: int = RANDOM_SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class ECGDataset(Dataset):
    def __init__(self, beats: np.ndarray, rr: np.ndarray, y: np.ndarray, augment: bool = False):
        self.beats = beats.astype(np.float32)
        self.rr = rr.astype(np.float32)
        self.y = y.astype(np.int64)
        self.augment = augment

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int):
        b = self.beats[idx].copy()
        r = self.rr[idx].copy()
        if self.augment:
            # Mild physiological waveform augmentation (scale + shift + Gaussian noise)
            scale = np.random.uniform(0.90, 1.10)
            b = b * scale
            shift = np.random.randint(-4, 5)
            if shift != 0:
                b = np.roll(b, shift)
            b = b + np.random.normal(0.0, 0.03, size=b.shape).astype(np.float32)
            r = r + np.random.normal(0.0, 0.02, size=r.shape).astype(np.float32)
        return (
            torch.from_numpy(b[None, :]),
            torch.from_numpy(r),
            torch.tensor(self.y[idx], dtype=torch.long),
        )


def compute_class_weights(y: np.ndarray, num_classes: int = 4, power: float = 0.5) -> np.ndarray:
    counts = np.bincount(y, minlength=num_classes).astype(np.float64)
    inv = (len(y) / (num_classes * np.maximum(counts, 1.0))) ** power
    inv = inv / np.mean(inv)
    return inv.astype(np.float32)


def evaluate_predictions(y_true: np.ndarray, y_prob: np.ndarray) -> Dict:
    y_pred = np.argmax(y_prob, axis=1)
    acc = float(accuracy_score(y_true, y_pred))
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))

    prec, rec, f1, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(len(CLASS_NAMES))), zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(CLASS_NAMES))))

    # Macro OVR ROC-AUC and PR-AUC
    y_onehot = np.eye(len(CLASS_NAMES))[y_true]
    try:
        macro_roc_auc = float(roc_auc_score(y_onehot, y_prob, average="macro", multi_class="ovr"))
    except ValueError:
        macro_roc_auc = float("nan")
    try:
        macro_pr_auc = float(average_precision_score(y_onehot, y_prob, average="macro"))
    except ValueError:
        macro_pr_auc = float("nan")

    per_class = {}
    for i, cname in enumerate(CLASS_NAMES):
        per_class[cname] = {
            "precision": float(prec[i]),
            "recall": float(rec[i]),
            "f1": float(f1[i]),
            "support": int(sup[i]),
        }

    return {
        "accuracy": acc,
        "balanced_accuracy": bal_acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "macro_roc_auc": macro_roc_auc,
        "macro_pr_auc": macro_pr_auc,
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }


def train_torch_model(
    model: nn.Module,
    name: str,
    beats_tr: np.ndarray,
    rr_tr: np.ndarray,
    y_tr: np.ndarray,
    beats_va: np.ndarray,
    rr_va: np.ndarray,
    y_va: np.ndarray,
    beats_te: np.ndarray,
    rr_te: np.ndarray,
    epochs: int = 18,
    batch_size: int = 256,
    lr: float = 1e-3,
    weight_power: float = 0.5,
) -> Tuple[np.ndarray, Dict]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    weights = torch.tensor(compute_class_weights(y_tr, power=weight_power), device=device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    train_loader = DataLoader(
        ECGDataset(beats_tr, rr_tr, y_tr, augment=True),
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
    )
    val_loader = DataLoader(
        ECGDataset(beats_va, rr_va, y_va, augment=False),
        batch_size=512,
        shuffle=False,
        num_workers=0,
    )
    test_loader = DataLoader(
        ECGDataset(beats_te, rr_te, np.zeros(len(beats_te), dtype=np.int64), augment=False),
        batch_size=512,
        shuffle=False,
        num_workers=0,
    )

    history = {"train_loss": [], "val_loss": [], "val_macro_f1": []}
    best_val_f1 = -1.0
    best_state = None

    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        tr_loss_sum = 0.0
        n_tr = 0
        for xb, xr, yb in train_loader:
            xb, xr, yb = xb.to(device), xr.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb, xr)
            loss = criterion(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            tr_loss_sum += float(loss.item()) * len(yb)
            n_tr += len(yb)
        scheduler.step()

        # Validation on unseen DS1-val patients
        model.eval()
        va_loss_sum = 0.0
        n_va = 0
        va_preds = []
        with torch.no_grad():
            for xb, xr, yb in val_loader:
                xb, xr, yb = xb.to(device), xr.to(device), yb.to(device)
                logits = model(xb, xr)
                loss = criterion(logits, yb)
                va_loss_sum += float(loss.item()) * len(yb)
                n_va += len(yb)
                va_preds.append(logits.argmax(dim=1).cpu().numpy())
        va_pred_arr = np.concatenate(va_preds)
        va_macro_f1 = float(f1_score(y_va, va_pred_arr, average="macro", zero_division=0))

        tr_loss = tr_loss_sum / max(n_tr, 1)
        va_loss = va_loss_sum / max(n_va, 1)
        history["train_loss"].append(tr_loss)
        history["val_loss"].append(va_loss)
        history["val_macro_f1"].append(va_macro_f1)

        if va_macro_f1 > best_val_f1:
            best_val_f1 = va_macro_f1
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if ep % 3 == 0 or ep == 1 or ep == epochs:
            print(
                f"  [{name}] Ep {ep:02d}/{epochs} | tr_loss={tr_loss:.4f} "
                f"| val_loss={va_loss:.4f} | val_macro_f1={va_macro_f1:.4f} "
                f"| elapsed={time.time()-t0:.1f}s"
            )

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    probs_list = []
    with torch.no_grad():
        for xb, xr, _ in test_loader:
            xb, xr = xb.to(device), xr.to(device)
            logits = model(xb, xr)
            probs_list.append(torch.softmax(logits, dim=1).cpu().numpy())

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    info = {
        "best_val_macro_f1": best_val_f1,
        "train_time_sec": round(time.time() - t0, 1),
        "num_params": int(n_params),
        "history": history,
    }
    return np.concatenate(probs_list, axis=0), info


def main() -> None:
    seed_everything(RANDOM_SEED)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    ds1 = np.load(DATA_PROCESSED_DIR / "ds1.npz")
    ds2 = np.load(DATA_PROCESSED_DIR / "ds2.npz")

    # Split DS1 into patient-disjoint train (17 records) and val (5 records)
    rec1 = ds1["record"]
    tr_mask = np.isin(rec1, DS1_TRAIN_RECORDS)
    va_mask = np.isin(rec1, DS1_VAL_RECORDS)

    beats_tr, rr_tr, morph_tr, y_tr = ds1["beats"][tr_mask], ds1["rr"][tr_mask], ds1["morph"][tr_mask], ds1["y"][tr_mask]
    beats_va, rr_va, morph_va, y_va = ds1["beats"][va_mask], ds1["rr"][va_mask], ds1["morph"][va_mask], ds1["y"][va_mask]
    beats_full, rr_full, morph_full, y_full = ds1["beats"], ds1["rr"], ds1["morph"], ds1["y"]
    beats_te, rr_te, morph_te, y_te = ds2["beats"], ds2["rr"], ds2["morph"], ds2["y"]

    # Standardize handcrafted features (RR + Morph = 38 dims) using DS1 only
    X_full_raw = np.hstack([rr_full, morph_full])
    X_te_raw = np.hstack([rr_te, morph_te])
    feat_scaler = StandardScaler()
    X_full = np.clip(feat_scaler.fit_transform(X_full_raw), -8.0, 8.0)
    X_te = np.clip(feat_scaler.transform(X_te_raw), -8.0, 8.0)

    # Standardize RR features for deep dual-branch model using DS1-train only
    rr_scaler = StandardScaler()
    rr_tr_s = np.clip(rr_scaler.fit_transform(rr_tr), -6.0, 6.0).astype(np.float32)
    rr_va_s = np.clip(rr_scaler.transform(rr_va), -6.0, 6.0).astype(np.float32)
    rr_te_s = np.clip(rr_scaler.transform(rr_te), -6.0, 6.0).astype(np.float32)

    all_results: Dict[str, Dict] = {}
    histories: Dict[str, Dict] = {}

    # 1. Logistic Regression
    print("\n--- Training Logistic Regression (RR + Morph) ---")
    t0 = time.time()
    cw_ml = compute_class_weights(y_full, power=0.5)
    sample_w_full = cw_ml[y_full]
    lr_clf = LogisticRegression(
        max_iter=1000,
        C=0.5,
        class_weight={i: float(cw_ml[i]) for i in range(len(CLASS_NAMES))},
        random_state=RANDOM_SEED,
    )
    lr_clf.fit(X_full, y_full)
    lr_prob = lr_clf.predict_proba(X_te)
    all_results["Logistic Regression"] = evaluate_predictions(y_te, lr_prob)
    all_results["Logistic Regression"]["train_time_sec"] = round(time.time() - t0, 1)
    print(f"  Macro-F1={all_results['Logistic Regression']['macro_f1']:.4f}, Acc={all_results['Logistic Regression']['accuracy']:.4f}")

    # 2. Random Forest
    print("\n--- Training Random Forest (RR + Morph) ---")
    t0 = time.time()
    rf_clf = RandomForestClassifier(
        n_estimators=200,
        max_depth=18,
        min_samples_leaf=5,
        class_weight={i: float(cw_ml[i]) for i in range(len(CLASS_NAMES))},
        n_jobs=-1,
        random_state=RANDOM_SEED,
    )
    rf_clf.fit(X_full, y_full)
    rf_prob = rf_clf.predict_proba(X_te)
    all_results["Random Forest"] = evaluate_predictions(y_te, rf_prob)
    all_results["Random Forest"]["train_time_sec"] = round(time.time() - t0, 1)
    print(f"  Macro-F1={all_results['Random Forest']['macro_f1']:.4f}, Acc={all_results['Random Forest']['accuracy']:.4f}")

    # 3. HistGradientBoosting
    print("\n--- Training HistGradientBoosting (RR + Morph) ---")
    t0 = time.time()
    hgb_clf = HistGradientBoostingClassifier(
        max_iter=250,
        max_depth=7,
        learning_rate=0.05,
        min_samples_leaf=30,
        l2_regularization=1.0,
        random_state=RANDOM_SEED,
    )
    hgb_clf.fit(X_full, y_full, sample_weight=sample_w_full)
    hgb_prob = hgb_clf.predict_proba(X_te)
    all_results["HistGradientBoosting"] = evaluate_predictions(y_te, hgb_prob)
    all_results["HistGradientBoosting"]["train_time_sec"] = round(time.time() - t0, 1)
    print(f"  Macro-F1={all_results['HistGradientBoosting']['macro_f1']:.4f}, Acc={all_results['HistGradientBoosting']['accuracy']:.4f}")

    # 4. 1D-CNN (Morphology-Only)
    print("\n--- Training 1D-CNN (ECG Morphology Only) ---")
    seed_everything(RANDOM_SEED)
    cnn_model = ECG1DCNN(num_classes=len(CLASS_NAMES))
    cnn_prob, cnn_info = train_torch_model(
        cnn_model,
        "1D-CNN (Morph)",
        beats_tr, rr_tr_s, y_tr,
        beats_va, rr_va_s, y_va,
        beats_te, rr_te_s,
        epochs=16,
        batch_size=256,
        lr=1e-3,
        weight_power=0.5,
    )
    all_results["1D-CNN (Morphology)"] = evaluate_predictions(y_te, cnn_prob)
    all_results["1D-CNN (Morphology)"]["train_time_sec"] = cnn_info["train_time_sec"]
    all_results["1D-CNN (Morphology)"]["num_params"] = cnn_info["num_params"]
    all_results["1D-CNN (Morphology)"]["best_val_macro_f1"] = cnn_info["best_val_macro_f1"]
    histories["1D-CNN (Morphology)"] = cnn_info["history"]
    print(f"  DS2 Macro-F1={all_results['1D-CNN (Morphology)']['macro_f1']:.4f}, Acc={all_results['1D-CNN (Morphology)']['accuracy']:.4f}")

    # 5. Dual-Branch 1D-CNN + RR Fusion
    print("\n--- Training Dual-Branch 1D-CNN + RR Fusion ---")
    seed_everything(RANDOM_SEED)
    dual_model = ECGDualBranchCNN(rr_dim=rr_tr_s.shape[1], num_classes=len(CLASS_NAMES))
    dual_prob, dual_info = train_torch_model(
        dual_model,
        "1D-CNN + RR",
        beats_tr, rr_tr_s, y_tr,
        beats_va, rr_va_s, y_va,
        beats_te, rr_te_s,
        epochs=18,
        batch_size=256,
        lr=1e-3,
        weight_power=0.5,
    )
    all_results["1D-CNN + RR Fusion"] = evaluate_predictions(y_te, dual_prob)
    all_results["1D-CNN + RR Fusion"]["train_time_sec"] = dual_info["train_time_sec"]
    all_results["1D-CNN + RR Fusion"]["num_params"] = dual_info["num_params"]
    all_results["1D-CNN + RR Fusion"]["best_val_macro_f1"] = dual_info["best_val_macro_f1"]
    histories["1D-CNN + RR Fusion"] = dual_info["history"]
    print(f"  DS2 Macro-F1={all_results['1D-CNN + RR Fusion']['macro_f1']:.4f}, Acc={all_results['1D-CNN + RR Fusion']['accuracy']:.4f}")

    # Save full metrics & histories
    (RESULTS_DIR / "metrics_summary.json").write_text(
        json.dumps(all_results, indent=2), encoding="utf-8"
    )
    (RESULTS_DIR / "training_histories.json").write_text(
        json.dumps(histories, indent=2), encoding="utf-8"
    )

    # Save clean CSV summary tables
    rows = []
    per_class_rows = []
    for mname, res in all_results.items():
        rows.append({
            "Model": mname,
            "Accuracy": round(res["accuracy"] * 100, 2),
            "Balanced_Acc": round(res["balanced_accuracy"] * 100, 2),
            "Macro_F1": round(res["macro_f1"] * 100, 2),
            "Weighted_F1": round(res["weighted_f1"] * 100, 2),
            "Macro_ROC_AUC": round(res["macro_roc_auc"] * 100, 2),
            "Macro_PR_AUC": round(res["macro_pr_auc"] * 100, 2),
            "F1_N": round(res["per_class"]["N"]["f1"] * 100, 2),
            "F1_S": round(res["per_class"]["S"]["f1"] * 100, 2),
            "F1_V": round(res["per_class"]["V"]["f1"] * 100, 2),
            "F1_F": round(res["per_class"]["F"]["f1"] * 100, 2),
            "Train_Sec": res["train_time_sec"],
        })
        for cname in CLASS_NAMES:
            pc = res["per_class"][cname]
            per_class_rows.append({
                "Model": mname,
                "Class": cname,
                "Precision": round(pc["precision"] * 100, 2),
                "Recall": round(pc["recall"] * 100, 2),
                "F1": round(pc["f1"] * 100, 2),
                "Support": pc["support"],
            })

    summary_df = pd.DataFrame(rows)
    summary_df.to_csv(RESULTS_DIR / "metrics_summary.csv", index=False)
    pd.DataFrame(per_class_rows).to_csv(RESULTS_DIR / "per_class_metrics.csv", index=False)

    print("\n=== INTER-PATIENT DS2 EVALUATION SUMMARY (%) ===")
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
