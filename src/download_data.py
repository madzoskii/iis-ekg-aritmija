"""Download MIT-BIH Arrhythmia Database (v1.0.0) records from PhysioNet."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import time
import requests

from src.config import ALL_RECORDS, DATA_RAW_DIR

PHYSIONET_BASE = "https://physionet.org/files/mitdb/1.0.0"
EXTENSIONS = (".hea", ".dat", ".atr")


def download_record(record_id: str, out_dir: Path = DATA_RAW_DIR) -> str:
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in EXTENSIONS:
        target = out_dir / f"{record_id}{ext}"
        if target.exists() and target.stat().st_size > 0:
            continue
        url = f"{PHYSIONET_BASE}/{record_id}{ext}"
        for attempt in range(3):
            try:
                resp = requests.get(url, timeout=30)
                resp.raise_for_status()
                target.write_bytes(resp.content)
                break
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(1.5 * (attempt + 1))
    return record_id


def download_all(max_workers: int = 8) -> None:
    t0 = time.time()
    DATA_RAW_DIR.mkdir(parents=True, exist_ok=True)
    done = 0
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {pool.submit(download_record, r): r for r in ALL_RECORDS}
        for fut in as_completed(futures):
            rec = fut.result()
            done += 1
            if done % 11 == 0 or done == len(ALL_RECORDS):
                print(f"Downloaded {done}/{len(ALL_RECORDS)} records (latest: {rec})")
    print(f"All {len(ALL_RECORDS)} MIT-BIH records ready in {time.time() - t0:.1f}s -> {DATA_RAW_DIR}")


if __name__ == "__main__":
    download_all()
