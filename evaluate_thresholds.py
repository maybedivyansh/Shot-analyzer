"""
evaluate_thresholds.py  — Smart Media Organizer
================================================
Runs CLIP inference on every image in SRC_DIR and saves per-image stats
to evaluation_results/evaluation_data.json (checkpoint after every image).

After a successful run, call generate_graphs.py to produce all PNGs.

Usage (from SmartOrganizer/, with venv active):
    python evaluate_thresholds.py
"""

import os, sys, time, json, ssl, traceback, warnings
warnings.filterwarnings("ignore")
ssl._create_default_https_context = ssl._create_unverified_context

from pathlib import Path
from collections import defaultdict

# ── CONFIG ────────────────────────────────────────────────────────────────────
SRC_DIR   = "/Users/divyansh/Downloads/Lightroom phone"
OUT_DIR   = "evaluation_results"
CKPT_FILE = "evaluation_results/evaluation_data.json"

CATEGORIES = [
    "cat", "dog", "car", "bike", "sunset",
    "person", "drinks", "food", "watch",
    "landscape", "building", "flower"
]
THRESHOLDS       = [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80]
AESTHETIC_CUTOFF = 7.0
VALID_EXTS       = {'.jpg', '.jpeg', '.png', '.arw', '.cr2',
                    '.nef', '.dng', '.webp', '.tiff', '.bmp', '.gif'}

# ── HELPERS ───────────────────────────────────────────────────────────────────
def q(x): return f"{x:.4f}"

def save_checkpoint(records, total_time, out_file):
    Path(out_file).parent.mkdir(parents=True, exist_ok=True)
    data = {
        "total_images":     len(records),
        "total_time_s":     total_time,
        "categories":       CATEGORIES,
        "thresholds":       THRESHOLDS,
        "aesthetic_cutoff": AESTHETIC_CUTOFF,
        "records":          records,
    }
    with open(out_file, "w") as f:
        json.dump(data, f, indent=2)

def scan_files(src):
    """Scan all image files — uses os.scandir recursively for macOS compatibility."""
    found = []
    def _walk(dirpath):
        try:
            with os.scandir(dirpath) as it:
                for entry in it:
                    try:
                        if entry.is_dir(follow_symlinks=False):
                            _walk(entry.path)
                        elif entry.is_file():
                            sfx = Path(entry.name).suffix.lower()
                            if sfx in VALID_EXTS:
                                found.append(Path(entry.path))
                    except Exception as e:
                        print(f"  [SKIP] {entry.path}: {e}")
        except PermissionError as e:
            print(f"  [PERMISSION DENIED] {dirpath}: {e}")
    _walk(src)
    return found

# ── MAIN ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    Path(OUT_DIR).mkdir(parents=True, exist_ok=True)

    print("=" * 65)
    print("  Smart Media Organizer — Threshold Evaluation (Step 1/2)")
    print("=" * 65)
    print(f"  Source    : {SRC_DIR}")
    print(f"  Checkpoint: {CKPT_FILE}")
    print(f"  Thresholds: {THRESHOLDS}")
    print("=" * 65 + "\n")

    # ── 1. Check source ──────────────────────────────────────────────────────
    try:
        exists = os.path.isdir(SRC_DIR)
    except Exception as e:
        print(f"[FATAL] Cannot check source directory: {e}")
        sys.exit(1)

    if not exists:
        print(f"[FATAL] Source directory does not exist: {SRC_DIR}")
        sys.exit(1)

    print(f"[OK]  Source directory found: {SRC_DIR}")

    # ── 2. Scan files ────────────────────────────────────────────────────────
    print("[INFO] Scanning for media files...")
    files = scan_files(SRC_DIR)
    print(f"[OK]  Found {len(files)} media files\n")

    if not files:
        print("[FATAL] No media files found. Check that the folder contains images "
              "with extensions: " + ", ".join(sorted(VALID_EXTS)))
        sys.exit(1)

    # ── 3. Load models ───────────────────────────────────────────────────────
    sys.path.insert(0, str(Path(__file__).parent))
    print("[INFO] Importing engine…")
    try:
        from engine import MediaProcessor
        from utils import extract_image
    except Exception as e:
        print(f"[FATAL] Could not import engine/utils: {e}")
        traceback.print_exc()
        sys.exit(1)

    print("[INFO] Loading CLIP model (ViT-B/32)…")
    try:
        processor   = MediaProcessor()
        text_feats  = processor.get_categories_features(CATEGORIES)
    except Exception as e:
        print(f"[FATAL] Could not load models: {e}")
        traceback.print_exc()
        sys.exit(1)

    print(f"[OK]  Models loaded on device: {processor.device}\n")

    # ── 4. Inference loop ────────────────────────────────────────────────────
    records     = []
    n           = len(files)
    total_start = time.time()
    errors      = 0

    for i, fpath in enumerate(files):
        pct  = 100.0 * (i + 1) / n
        t0   = time.time()

        img = None
        try:
            img = extract_image(fpath)
        except Exception as e:
            print(f"  [{i+1:>3}/{n}] [EXTRACT-ERR] {fpath.name}: {e}")
            errors += 1
            continue

        if img is None:
            print(f"  [{i+1:>3}/{n}] [SKIP-NONE]  {fpath.name}")
            errors += 1
            continue

        try:
            # threshold=0 → get raw confidence for every image; we apply thresholds later
            res = processor.process_image(img, text_feats, CATEGORIES, threshold=0.0)
        except Exception as e:
            print(f"  [{i+1:>3}/{n}] [INFER-ERR]  {fpath.name}: {e}")
            errors += 1
            continue

        if res is None:
            print(f"  [{i+1:>3}/{n}] [NULL-RES]   {fpath.name}")
            errors += 1
            continue

        elapsed_ms = (time.time() - t0) * 1000

        record = {
            "filename":        fpath.name,
            "path":            str(fpath),
            "raw_confidence":  res["confidence"],
            "best_category":   res["category"],   # category at threshold=0 (always classified)
            "aesthetic_score": res["aesthetic_score"],
            "is_best":         res["aesthetic_score"] >= AESTHETIC_CUTOFF,
            "inference_ms":    elapsed_ms,
        }
        records.append(record)

        # Save checkpoint after every image (safe to Ctrl-C and resume)
        total_elapsed = time.time() - total_start
        save_checkpoint(records, total_elapsed, CKPT_FILE)

        print(f"  [{i+1:>3}/{n}] ({pct:>4.0f}%) {fpath.name:<35} "
              f"conf={res['confidence']:.3f}  "
              f"cat={res['category']:<22} "
              f"aes={res['aesthetic_score']:.2f}  "
              f"{elapsed_ms:.0f}ms")

    total_time = time.time() - total_start
    save_checkpoint(records, total_time, CKPT_FILE)

    # ── 5. Summary ───────────────────────────────────────────────────────────
    print(f"\n{'='*65}")
    print(f"  Inference complete!")
    print(f"  Processed : {len(records)} / {n}  ({errors} errors/skipped)")
    print(f"  Total time: {total_time:.1f}s   Avg: {total_time/max(len(records),1)*1000:.0f}ms/img")
    print(f"  Checkpoint: {CKPT_FILE}")
    print(f"{'='*65}")

    if len(records) == 0:
        print("\n[FATAL] No images were successfully processed. Cannot generate graphs.")
        sys.exit(1)

    print("\n✅  Now run:  python generate_graphs.py\n")
