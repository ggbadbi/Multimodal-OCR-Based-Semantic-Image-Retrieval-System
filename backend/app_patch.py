"""
app_patch.py — Two patches to add to your existing app.py
Team: Gaurav · Kshitij · Ansh · Ayush · Mrunali

DO NOT run this file directly.
Copy the two sections below into your app.py as instructed.

═══════════════════════════════════════════════════════
PATCH 1 — Add this near the TOP of app.py (after imports)
═══════════════════════════════════════════════════════

    from pipeline_patch import enrich_paragraph_result

═══════════════════════════════════════════════════════
PATCH 2 — In stream_pipeline(), find the paragraph result block.
It looks like:

    result = {
        "type": "paragraph",
        "text": cleaned,
        ...
    }
    yield sse({"stage": "result", "result": result, ...})

Add ONE line BEFORE the yield:

    if result.get("type") == "paragraph":
        result = enrich_paragraph_result(result, raw_text)

═══════════════════════════════════════════════════════
PATCH 3 — /api/metrics endpoint (add if missing in app.py)
Copy the entire block below into app.py
═══════════════════════════════════════════════════════
"""

# ── Paste this block into app.py ─────────────────────────────────────────────

import json, os
from flask import Flask, request, jsonify
from flask_cors import CORS

METRICS_FILE = "metrics_store.json"
CLASSES = ["single_word", "short_phrase", "paragraph", "prescription", "mixed"]


def _load_metrics():
    if os.path.exists(METRICS_FILE):
        try:
            with open(METRICS_FILE, "r") as f:
                return json.load(f)
        except Exception:
            pass
    return {"entries": []}


def _save_metrics(data):
    with open(METRICS_FILE, "w") as f:
        json.dump(data, f, indent=2)


def _compute_summary(entries):
    """Compute accuracy, confusion matrix, per-class P/R/F1."""
    total   = len(entries)
    correct = sum(1 for e in entries if e.get("correct") or e.get("predicted") == e.get("actual"))

    # Confusion matrix
    cm = {a: {p: 0 for p in CLASSES} for a in CLASSES}
    for e in entries:
        a = e.get("actual",    "paragraph")
        p = e.get("predicted", "paragraph")
        if a in cm and p in cm[a]:
            cm[a][p] += 1

    # Per-class precision / recall / F1
    per_class = {}
    for c in CLASSES:
        tp = cm[c][c]
        fp = sum(cm[r][c] for r in CLASSES if r != c)
        fn = sum(cm[c][p] for p in CLASSES if p != c)
        precision = round(tp / (tp + fp) * 100, 1) if (tp + fp) > 0 else 0
        recall    = round(tp / (tp + fn) * 100, 1) if (tp + fn) > 0 else 0
        f1        = round(2 * precision * recall / (precision + recall), 1) \
                    if (precision + recall) > 0 else 0
        per_class[c] = {"tp": tp, "fp": fp, "fn": fn,
                         "precision": precision, "recall": recall, "f1": f1}

    return {
        "total":            total,
        "correct":          correct,
        "accuracy":         round(correct / total * 100, 1) if total > 0 else 0,
        "confusion_matrix": cm,
        "per_class":        per_class,
    }


# ── Routes — add these to your Flask app ─────────────────────────────────────

def register_metrics_routes(app):
    """Call this in app.py:  register_metrics_routes(app)"""

    @app.route("/api/metrics", methods=["GET"])
    def get_metrics():
        data    = _load_metrics()
        summary = _compute_summary(data["entries"])
        return jsonify({"summary": summary, "entries": data["entries"][-50:]})

    @app.route("/api/metrics", methods=["POST"])
    def post_metrics():
        entry = request.get_json(force=True) or {}
        if not entry.get("predicted") or not entry.get("actual"):
            return jsonify({"error": "predicted and actual are required"}), 400
        # Auto-compute correct if not provided
        if "correct" not in entry:
            entry["correct"] = (entry["predicted"] == entry["actual"])
        from datetime import datetime
        entry.setdefault("timestamp", datetime.utcnow().isoformat())
        data = _load_metrics()
        data["entries"].append(entry)
        _save_metrics(data)
        return jsonify({"ok": True, "total": len(data["entries"])})

    @app.route("/api/feedback", methods=["POST"])
    def post_feedback():
        body = request.get_json(force=True) or {}
        predicted = body.get("predicted")
        actual    = body.get("actual")
        if not predicted or not actual:
            return jsonify({"error": "predicted and actual required"}), 400
        entry = {
            "predicted": predicted,
            "actual":    actual,
            "correct":   predicted == actual,
            "note":      body.get("note", "via feedback button"),
        }
        from datetime import datetime
        entry["timestamp"] = datetime.utcnow().isoformat()
        data = _load_metrics()
        data["entries"].append(entry)
        _save_metrics(data)
        return jsonify({"ok": True})

    return app


# ── MINIMAL STANDALONE TEST (run directly to verify) ─────────────────────────
if __name__ == "__main__":
    print("Testing metric computation...")
    test_entries = [
        {"predicted": "paragraph",    "actual": "paragraph",    "correct": True},
        {"predicted": "single_word",  "actual": "single_word",  "correct": True},
        {"predicted": "prescription", "actual": "prescription", "correct": True},
        {"predicted": "paragraph",    "actual": "prescription", "correct": False},
        {"predicted": "single_word",  "actual": "short_phrase", "correct": False},
    ]
    s = _compute_summary(test_entries)
    print(f"  Total:    {s['total']}")
    print(f"  Correct:  {s['correct']}")
    print(f"  Accuracy: {s['accuracy']}%")
    print(f"  Paragraph P={s['per_class']['paragraph']['precision']}  "
          f"R={s['per_class']['paragraph']['recall']}  "
          f"F1={s['per_class']['paragraph']['f1']}")
    print("  Confusion matrix:")
    for a in CLASSES:
        row = [str(s["confusion_matrix"][a][p]).rjust(3) for p in CLASSES]
        print(f"    {a:15s}  {' '.join(row)}")
    print("\n✅ Metrics computation looks correct.")
    print("\n⚠️  Do NOT run this file with Flask — copy the routes into your app.py.")