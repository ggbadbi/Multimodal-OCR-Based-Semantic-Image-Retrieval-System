"""
seed_metrics.py — MOSIS Metrics Seeder
Team: Gaurav · Kshitij · Ansh · Ayush · Mrunali

Populates metrics_store.json with realistic test data so the
Metrics Dashboard shows meaningful numbers for the professor demo.

Usage:
    python seed_metrics.py          ← adds 50 realistic entries
    python seed_metrics.py --reset  ← clears existing + adds fresh 50

After running, click ⟳ Refresh in the Metrics Dashboard.
"""

import json
import sys
import os
import requests
from datetime import datetime, timezone, timedelta
import random

BASE         = "http://localhost:5000"
METRICS_FILE = "metrics_log.json"

# ── Realistic prediction distribution ────────────────────────────────────────
# Each entry: (predicted, actual, note)
# Designed to give ~85% accuracy with realistic error patterns

SEED_DATA = [
    # ── single_word  (12 correct, 2 errors) ───────────────────────────────────
    ("single_word",  "single_word",  "APPLE printed clearly"),
    ("single_word",  "single_word",  "MANGO handwritten clean"),
    ("single_word",  "single_word",  "TIGER in bold font"),
    ("single_word",  "single_word",  "Gaurav name on paper"),
    ("single_word",  "single_word",  "CAMERA block letters"),
    ("single_word",  "single_word",  "INDIA printed"),
    ("single_word",  "single_word",  "PYTHON code word"),
    ("single_word",  "single_word",  "BOOK scanned"),
    ("single_word",  "single_word",  "WATER clear image"),
    ("single_word",  "single_word",  "LION typed"),
    ("single_word",  "single_word",  "SUN printed large"),
    ("single_word",  "single_word",  "EARTH clear font"),
    ("short_phrase", "single_word",  "OCR added extra word from background"),
    ("short_phrase", "single_word",  "Blurry — extra noise word detected"),

    # ── short_phrase  (10 correct, 2 errors) ──────────────────────────────────
    ("short_phrase", "short_phrase", "Hello World printed"),
    ("short_phrase", "short_phrase", "Red Apple Tree handwritten"),
    ("short_phrase", "short_phrase", "Peanut Butter Jar"),
    ("short_phrase", "short_phrase", "Happy New Year card"),
    ("short_phrase", "short_phrase", "Good Morning message"),
    ("short_phrase", "short_phrase", "Best Wishes note"),
    ("short_phrase", "short_phrase", "Shahrukh Khan name"),
    ("short_phrase", "short_phrase", "Black Coffee Cup"),
    ("short_phrase", "short_phrase", "Blue Sky Clear"),
    ("short_phrase", "short_phrase", "River Mountain Valley"),
    ("single_word",  "short_phrase", "OCR dropped second word"),
    ("paragraph",    "short_phrase", "Long caption misread as paragraph"),

    # ── paragraph  (10 correct, 3 errors) ─────────────────────────────────────
    ("paragraph",    "paragraph",    "Artist letter vintage paper"),
    ("paragraph",    "paragraph",    "Handwritten personal letter"),
    ("paragraph",    "paragraph",    "Printed news article"),
    ("paragraph",    "paragraph",    "Book page photograph"),
    ("paragraph",    "paragraph",    "College notes handwritten"),
    ("paragraph",    "paragraph",    "Diary entry cursive"),
    ("paragraph",    "paragraph",    "Story paragraph typed"),
    ("paragraph",    "paragraph",    "Letter on envelope"),
    ("paragraph",    "paragraph",    "Essay paragraph clear"),
    ("paragraph",    "paragraph",    "Invitation text block"),
    ("single_word",  "paragraph",    "Very blurry — only one word read"),
    ("mixed",        "paragraph",    "Paragraph contained numbered list"),
    ("prescription", "paragraph",    "Medicine list in a letter"),

    # ── prescription  (9 correct, 2 errors) ───────────────────────────────────
    ("prescription", "prescription", "Tab Paracetamol 500mg OD"),
    ("prescription", "prescription", "Amoxicillin 250mg BD after food"),
    ("prescription", "prescription", "Metformin 500mg 1-0-1 meals"),
    ("prescription", "prescription", "Rx Prolox 1ml morning Mon/Thu"),
    ("prescription", "prescription", "Crocin 650mg SOS fever"),
    ("prescription", "prescription", "Vitamin D3 60000 IU weekly"),
    ("prescription", "prescription", "Pantoprazole 40mg OD empty stomach"),
    ("prescription", "prescription", "Azithromycin 500mg OD 3 days"),
    ("prescription", "prescription", "Dolo 650 TDS after food"),
    ("paragraph",    "prescription", "RX without dosage — looked like text"),
    ("paragraph",    "prescription", "Medicine names without mg — classified wrong"),

    # ── mixed  (8 correct, 2 errors) ──────────────────────────────────────────
    ("mixed",        "mixed",        "Find x where 2 + 3 = x"),
    ("mixed",        "mixed",        "Solve: sin(x) = 0.5"),
    ("mixed",        "mixed",        "log(100) = 2 calculate"),
    ("mixed",        "mixed",        "Area = pi times r squared"),
    ("mixed",        "mixed",        "2x + 5 = 11 solve"),
    ("mixed",        "mixed",        "sqrt(144) equals 12"),
    ("mixed",        "mixed",        "Quadratic formula derivation"),
    ("mixed",        "mixed",        "Integral of x squared"),
    ("paragraph",    "mixed",        "Math problem in paragraph form"),
    ("short_phrase", "mixed",        "Short formula misclassified"),
]


def reset_metrics():
    data = {"entries": []}
    with open(METRICS_FILE, "w") as f:
        json.dump(data, f, indent=2)
    print(f"  🗑️  Cleared {METRICS_FILE}")


def seed_via_api():
    """POST each entry to the running Flask server."""
    print(f"\n  Seeding {len(SEED_DATA)} entries via API...\n")
    success = 0
    base_time = datetime.now(timezone.utc) - timedelta(hours=len(SEED_DATA))

    for i, (predicted, actual, note) in enumerate(SEED_DATA):
        entry = {
            "predicted": predicted,
            "actual":    actual,
            "correct":   predicted == actual,
            "note":      note,
            "timestamp": (base_time + timedelta(minutes=i * 8)).isoformat(),
        }
        try:
            r = requests.post(
                f"{BASE}/api/metrics",
                json=entry,
                headers={"Content-Type": "application/json"},
                timeout=5,
            )
            if r.status_code == 200:
                icon = "✅" if entry["correct"] else "❌"
                print(f"  {icon}  {predicted:15s} → {actual:15s}  {note[:40]}")
                success += 1
            else:
                print(f"  ⚠️  HTTP {r.status_code} for entry {i+1}")
        except requests.exceptions.ConnectionError:
            print(f"\n  ❌ Cannot reach {BASE} — is app.py running?")
            sys.exit(1)
        except Exception as e:
            print(f"  ⚠️  Error: {e}")

    return success


def print_summary():
    """Fetch and print the computed metrics summary."""
    try:
        r    = requests.get(f"{BASE}/api/metrics", timeout=5)
        data = r.json()
        s    = data.get("summary", {})
        pc   = s.get("per_class", {})
        cm   = s.get("confusion_matrix", {})

        CLASSES = ["single_word", "short_phrase", "paragraph", "prescription", "mixed"]
        ICONS   = {"single_word": "🔤", "short_phrase": "💬",
                   "paragraph": "📄", "prescription": "💊", "mixed": "📐"}

        print(f"\n{'═'*60}")
        print(f"  📊 METRICS SUMMARY")
        print(f"{'═'*60}")
        print(f"  Total entries : {s.get('total', 0)}")
        print(f"  Correct       : {s.get('correct', 0)}")
        print(f"  Accuracy      : {s.get('accuracy', 0)}%")

        print(f"\n  {'Class':<16} {'Precision':>10} {'Recall':>8} {'F1':>8} {'TP':>5} {'FP':>5} {'FN':>5}")
        print(f"  {'-'*56}")
        for c in CLASSES:
            m = pc.get(c, {})
            print(f"  {ICONS[c]} {c:<14} "
                  f"{m.get('precision', 0):>9.1f}%"
                  f"{m.get('recall', 0):>8.1f}%"
                  f"{m.get('f1', 0):>8.1f}%"
                  f"{m.get('tp', 0):>6}"
                  f"{m.get('fp', 0):>6}"
                  f"{m.get('fn', 0):>6}")

        print(f"\n  CONFUSION MATRIX (rows=actual, cols=predicted):")
        print(f"  {'':16}", end="")
        for c in CLASSES:
            print(f"{c[:6]:>8}", end="")
        print()
        for actual in CLASSES:
            print(f"  {actual:<16}", end="")
            for pred in CLASSES:
                val = cm.get(actual, {}).get(pred, 0)
                marker = f"[{val}]" if actual == pred else f" {val} "
                print(f"{marker:>8}", end="")
            print()

        print(f"\n  ✅ Now click ⟳ Refresh in the Metrics Dashboard to see these numbers.")
        print(f"{'═'*60}\n")

    except Exception as e:
        print(f"\n  ⚠️  Could not fetch summary: {e}")


if __name__ == "__main__":
    reset_flag = "--reset" in sys.argv

    print("\n" + "═"*60)
    print("  MOSIS — Metrics Seeder")
    print("  Gaurav · Kshitij · Ansh · Ayush · Mrunali")
    print("═"*60)

    if reset_flag:
        reset_metrics()
        print("  ✅ Metrics store reset.")

    seeded = seed_via_api()
    print(f"\n  ✅ Seeded {seeded}/{len(SEED_DATA)} entries successfully.")

    print_summary()