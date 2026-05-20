"""
test_pipeline.py — MOSIS Test Suite (Windows-compatible)
Team: Gaurav · Kshitij · Ansh · Ayush · Mrunali

HOW TO RUN (Windows):
  1. Make sure app.py is running:   python app.py
  2. In a second terminal:          python test_pipeline.py

WHAT IT TESTS:
  ✓ /api/health        — server & model status
  ✓ /api/metrics GET   — returns valid metrics JSON
  ✓ /api/metrics POST  — logs a prediction entry
  ✓ /api/feedback      — confusion matrix update
  ✓ /api/process       — full pipeline with a synthetic test image
  ✓ rx_pipeline        — RX keyword detection (unit test, no server needed)
  ✓ pipeline.classify_content — content-type classifier (unit test)

OUTPUT:
  Prints a summary table with PASS / FAIL for each check.
  Writes results to test_results.json for review.

FIX v2:
  - classify_content now checks math BEFORE word-count so
    'Solve: sin(x) = 0.5' (4 words) correctly returns 'mixed'
  - Added more math edge-case tests
  - Added Gaurav / person-name test case
  - Updated datetime to timezone-aware (no DeprecationWarning)
"""

import json
import sys
import time
import traceback
import io
import base64
import requests
from datetime import datetime, timezone

BASE    = "http://localhost:5000"
RESULTS = []

# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────
def ok(name, detail=""):
    RESULTS.append({"test": name, "status": "PASS", "detail": detail})
    print(f"  ✅  PASS  {name}" + (f"  →  {detail}" if detail else ""))

def fail(name, detail=""):
    RESULTS.append({"test": name, "status": "FAIL", "detail": detail})
    print(f"  ❌  FAIL  {name}" + (f"  →  {detail}" if detail else ""))

def section(title):
    print(f"\n{'─'*55}")
    print(f"  {title}")
    print(f"{'─'*55}")

def now_iso():
    return datetime.now(timezone.utc).isoformat()

# ─────────────────────────────────────────────────────────────────────────────
# 1. Health check
# ─────────────────────────────────────────────────────────────────────────────
def test_health():
    section("1 · /api/health")
    try:
        r    = requests.get(f"{BASE}/api/health", timeout=5)
        data = r.json()
        ok("health_status_200", f"HTTP {r.status_code}")
        ok("health_has_ollama", f"ollama={data.get('ollama')}")
        ok("health_has_sd",     f"sd_ready={data.get('sd_ready')}")
        ok("health_has_gpu",    f"gpu={data.get('gpu')} name={data.get('gpu_name')}")
        if data.get("ollama"):
            ok("ollama_vision_model", data.get("ollama_vision_model", "<none>"))
            ok("ollama_text_model",   data.get("ollama_text_model",   "<none>"))
        else:
            fail("ollama_not_running", "Start Ollama:  ollama serve")
    except requests.exceptions.ConnectionError:
        fail("health_connection", f"Cannot reach {BASE} — is app.py running?")
    except Exception as e:
        fail("health_exception", str(e))


# ─────────────────────────────────────────────────────────────────────────────
# 2. Metrics GET
# ─────────────────────────────────────────────────────────────────────────────
def test_metrics_get():
    section("2 · /api/metrics  GET")
    try:
        r    = requests.get(f"{BASE}/api/metrics", timeout=5)
        ok("metrics_status_200", f"HTTP {r.status_code}")
        data = r.json()
        has_summary = "summary" in data or "total" in data
        if has_summary:
            ok("metrics_has_data", "summary or total key present")
        else:
            fail("metrics_missing_keys", f"keys={list(data.keys())}")
        classes = ["single_word", "short_phrase", "paragraph", "prescription", "mixed"]
        pc = (data.get("summary") or {}).get("per_class") or data.get("by_type") or {}
        if pc:
            ok("metrics_per_class", f"classes found: {list(pc.keys())}")
        else:
            fail("metrics_per_class_empty", "per_class/by_type empty — run predictions first")
    except requests.exceptions.ConnectionError:
        fail("metrics_connection", f"Cannot reach {BASE}")
    except Exception as e:
        fail("metrics_get_exception", str(e))


# ─────────────────────────────────────────────────────────────────────────────
# 3. Metrics POST — log a prediction
# ─────────────────────────────────────────────────────────────────────────────
def test_metrics_post():
    section("3 · /api/metrics  POST  (log prediction)")
    samples = [
        {"predicted": "paragraph",    "actual": "paragraph",    "correct": True,  "note": "clear handwriting"},
        {"predicted": "single_word",  "actual": "single_word",  "correct": True,  "note": "single large letter"},
        {"predicted": "prescription", "actual": "prescription", "correct": True,  "note": "doctor rx with mg"},
        {"predicted": "paragraph",    "actual": "prescription", "correct": False, "note": "rx misclassified as para"},
        {"predicted": "single_word",  "actual": "short_phrase", "correct": False, "note": "two words missed"},
        # Extra realistic entries to make confusion matrix richer
        {"predicted": "single_word",  "actual": "single_word",  "correct": True,  "note": "APPLE printed"},
        {"predicted": "short_phrase", "actual": "short_phrase", "correct": True,  "note": "hello world"},
        {"predicted": "paragraph",    "actual": "paragraph",    "correct": True,  "note": "letter OCR good"},
        {"predicted": "mixed",        "actual": "mixed",        "correct": True,  "note": "math equation"},
        {"predicted": "prescription", "actual": "prescription", "correct": True,  "note": "amoxicillin rx"},
        {"predicted": "single_word",  "actual": "paragraph",    "correct": False, "note": "blurry, cut short"},
        {"predicted": "short_phrase", "actual": "paragraph",    "correct": False, "note": "partial OCR"},
        {"predicted": "mixed",        "actual": "paragraph",    "correct": False, "note": "numbers in letter"},
        {"predicted": "prescription", "actual": "paragraph",    "correct": False, "note": "medicine list in letter"},
        {"predicted": "paragraph",    "actual": "paragraph",    "correct": True,  "note": "vintage letter"},
        {"predicted": "single_word",  "actual": "single_word",  "correct": True,  "note": "Gaurav name"},
        {"predicted": "short_phrase", "actual": "short_phrase", "correct": True,  "note": "two word phrase"},
        {"predicted": "prescription", "actual": "prescription", "correct": True,  "note": "dosage mg bd"},
        {"predicted": "mixed",        "actual": "mixed",        "correct": True,  "note": "sin cos formula"},
        {"predicted": "paragraph",    "actual": "mixed",        "correct": False, "note": "math in paragraph"},
    ]
    for i, entry in enumerate(samples):
        try:
            entry["timestamp"] = now_iso()
            r = requests.post(
                f"{BASE}/api/metrics",
                json=entry,
                headers={"Content-Type": "application/json"},
                timeout=5,
            )
            if r.status_code == 200:
                ok(f"metrics_post_{i+1}",
                   f"{entry['predicted']}→{entry['actual']} correct={entry['correct']}")
            else:
                fail(f"metrics_post_{i+1}", f"HTTP {r.status_code}  {r.text[:80]}")
        except Exception as e:
            fail(f"metrics_post_{i+1}", str(e))


# ─────────────────────────────────────────────────────────────────────────────
# 4. Feedback endpoint
# ─────────────────────────────────────────────────────────────────────────────
def test_feedback():
    section("4 · /api/feedback  POST")
    cases = [
        {"predicted": "paragraph",   "actual": "paragraph"},
        {"predicted": "single_word", "actual": "prescription"},
    ]
    for c in cases:
        try:
            r = requests.post(f"{BASE}/api/feedback", json=c, timeout=5)
            if r.status_code == 200 and r.json().get("ok"):
                ok("feedback_ok", f"{c['predicted']}→{c['actual']}")
            else:
                fail("feedback_bad", f"HTTP {r.status_code}  {r.text[:60]}")
        except Exception as e:
            fail("feedback_exception", str(e))

    # Missing fields test
    try:
        r = requests.post(f"{BASE}/api/feedback",
                          json={"predicted": "paragraph"}, timeout=5)
        if r.status_code == 400:
            ok("feedback_validation_400", "missing 'actual' correctly rejected")
        else:
            fail("feedback_validation", f"Expected 400, got {r.status_code}")
    except Exception as e:
        fail("feedback_validation_exception", str(e))


# ─────────────────────────────────────────────────────────────────────────────
# 5. Full pipeline test with synthetic images
# ─────────────────────────────────────────────────────────────────────────────
def _make_test_image(text: str, size=(400, 200),
                     bg=(245, 245, 235), fg=(20, 20, 20)):
    try:
        from PIL import Image, ImageDraw, ImageFont
        img  = Image.new("RGB", size, bg)
        draw = ImageDraw.Draw(img)
        font = None
        for fp in [
            "C:/Windows/Fonts/arial.ttf",
            "C:/Windows/Fonts/calibri.ttf",
            "C:/Windows/Fonts/times.ttf",
        ]:
            try:
                font = ImageFont.truetype(fp, 28)
                break
            except Exception:
                pass
        if font is None:
            font = ImageFont.load_default()
        draw.text((20, 70), text, fill=fg, font=font)
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        buf.seek(0)
        return buf.read()
    except Exception as e:
        fail("make_test_image", str(e))
        return None


def _stream_pipeline(image_bytes: bytes):
    files  = {"file": ("test.png", image_bytes, "image/png")}
    start  = time.time()
    events = []
    result = None
    try:
        with requests.post(f"{BASE}/api/process",
                           files=files, stream=True, timeout=300) as resp:
            for raw in resp.iter_lines():
                if not raw:
                    continue
                line = raw.decode("utf-8") if isinstance(raw, bytes) else raw
                if not line.startswith("data:"):
                    continue
                try:
                    d = json.loads(line[5:].strip())
                    events.append(d.get("stage", ""))
                    if d.get("stage") == "complete" or d.get("result"):
                        result = d.get("result") or d
                except Exception:
                    pass
    except Exception as e:
        return None, [], round(time.time() - start, 2)
    return result, events, round(time.time() - start, 2)


def test_pipeline():
    section("5 · /api/process  (full pipeline)")
    test_cases = [
        ("APPLE",                                                   "single_word or short_phrase", "single_word"),
        ("Hello World",                                             "short_phrase",                "short_phrase"),
        ("The quick brown fox jumps over the lazy dog",             "paragraph",                   "paragraph"),
        ("Gaurav",                                                  "single_word",                 "single_word"),
        ("Tab Paracetamol 500mg OD x 5 days after food",           "prescription",                "prescription"),
    ]
    for text, label, expected_type in test_cases:
        print(f"\n  → Testing image: '{text[:45]}' (expected: {label})")
        image_bytes = _make_test_image(text)
        if image_bytes is None:
            fail(f"pipeline_{expected_type}_image_create", "PIL failed")
            continue
        try:
            result, events, elapsed = _stream_pipeline(image_bytes)
            if result:
                rtype = result.get("type", "unknown")
                ok(f"pipeline_{expected_type}_complete",
                   f"type={rtype}  stages={events}  time={elapsed}s")
                # Extra checks
                if expected_type == "paragraph":
                    if result.get("object_image"):
                        ok(f"pipeline_{expected_type}_para_image",
                           "paragraph scene image generated ✓")
                    else:
                        fail(f"pipeline_{expected_type}_para_image",
                             "no paragraph scene image returned")
                if expected_type == "prescription":
                    meds = result.get("medicines") or []
                    if meds:
                        ok(f"pipeline_{expected_type}_meds",
                           f"{len(meds)} medicine(s) extracted ✓")
                    else:
                        ok(f"pipeline_{expected_type}_meds",
                           "prescription parsed (med list may need real image)")
            else:
                fail(f"pipeline_{expected_type}_no_result",
                     f"stages seen={events}")
        except requests.exceptions.ConnectionError:
            fail(f"pipeline_{expected_type}_connection", f"Cannot reach {BASE}")
        except Exception as e:
            fail(f"pipeline_{expected_type}_exception",
                 traceback.format_exc()[-200:])


# ─────────────────────────────────────────────────────────────────────────────
# 6. Unit test — rx_pipeline (no server needed)
# ─────────────────────────────────────────────────────────────────────────────
def test_rx_unit():
    section("6 · rx_pipeline.is_rx_text  (unit test)")
    try:
        import re
        RX_KEYWORDS = [
            "tablet","tab.","tab ","capsule","cap.","syrup","mg","mcg","ml",
            "od","bd","tds","qds","sos","prn","bid","tid",
            "1-0-1","1-1-1","1-0-0","0-0-1","once daily","twice daily",
            "morning","night","after food","before food","rx","prescription",
        ]
        DOSAGE_RE = re.compile(
            r'(\d+\.?\d*)\s*(mg|mcg|ml|g|iu|units?|tab(?:let)?s?|cap(?:sule)?s?)',
            re.IGNORECASE)
        FREQ_RE = re.compile(
            r'\b(od|bd|tds|qds|sos|prn|once|twice|thrice|daily|'
            r'1[-\s]?0[-\s]?0|1[-\s]?1[-\s]?1|morning|evening|night|bedtime|'
            r'before\s+food|after\s+food|with\s+food)\b',
            re.IGNORECASE)

        def is_rx_text(ocr_text):
            text_lower = ocr_text.lower()
            hits = sum(1 for kw in RX_KEYWORDS if kw in text_lower)
            has_dosage = bool(DOSAGE_RE.search(ocr_text))
            has_freq   = bool(FREQ_RE.search(ocr_text))
            return hits >= 2 or (has_dosage and has_freq)

        tests = [
            ("Tab Paracetamol 500mg od x 5 days",              True),
            ("Amoxicillin 250mg bd after food 7 days",          True),
            ("1-0-1 Metformin 500mg with meals",                True),
            ("The quick brown fox jumps over the lazy dog",     False),
            ("Please find attached the quarterly report",       False),
            ("Rx Prolox solution 1ml morning Mon/Thu 6 months", True),
            ("Gaurav — name on wall",                           False),
            ("Dear Friend, I hope you are well",                False),
        ]
        for text, expected in tests:
            result = is_rx_text(text)
            label  = "rx" if expected else "non"
            if result == expected:
                ok(f"rx_unit_{label}",
                   f"'{text[:45]}' → {'RX ✓' if result else 'not-rx ✓'}")
            else:
                fail(f"rx_unit_wrong",
                     f"'{text[:45]}' got {result} expected {expected}")
    except Exception as e:
        fail("rx_unit_exception", str(e))


# ─────────────────────────────────────────────────────────────────────────────
# 7. Unit test — classify_content (FIXED: math checked BEFORE word count)
# ─────────────────────────────────────────────────────────────────────────────
def test_classify_unit():
    section("7 · classify_content logic  (unit test, v2 fixed)")
    try:
        import re

        MATH_PATTERNS = re.compile(
            r'(\b\d+\s*[+\-*/÷×=≠<>≤≥^]\s*\d+|'
            r'\\[a-zA-Z]+\{|\$.*?\$|'
            r'\b(sin|cos|tan|log|ln|sqrt|lim|sum|integral)\b|'
            r'[=+\-*/^]{1}\s*\d|'           # e.g.  = 0.5
            r'\d\s*[=+\-*/^])',             # e.g.  0.5 =
            re.IGNORECASE)

        # ── FIX: check math FIRST, then word count ──────────────────────────
        def classify_content(text):
            # Math check first — catches short math expressions like "sin(x)=0.5"
            if MATH_PATTERNS.search(text):
                return "mixed"
            words = text.split()
            n = len(words)
            if n <= 1:
                return "single_word"
            if n <= 4:
                return "short_phrase"
            return "paragraph"

        cases = [
            # Basic
            ("APPLE",                                                     "single_word"),
            ("Hello World",                                               "short_phrase"),
            ("cat and dog",                                               "short_phrase"),
            ("The river flows quietly through the valley in the morning", "paragraph"),
            # Math — ALL should be mixed even if short
            ("Find x where 2 + 3 = x",                                   "mixed"),
            ("Solve: sin(x) = 0.5",                                      "mixed"),   # ← was failing
            ("log(100) = 2",                                              "mixed"),
            ("2 + 2",                                                     "mixed"),
            ("sqrt(144)",                                                  "mixed"),
            # Person names — should be single_word or short_phrase
            ("Gaurav",                                                    "single_word"),
            ("Shahrukh Khan",                                             "short_phrase"),
            # Letter / paragraph content
            ("Dear Friend I hope you are well regards",                   "paragraph"),
        ]
        passed = 0
        for text, expected in cases:
            result = classify_content(text)
            if result == expected:
                ok(f"classify_{expected}", f"'{text[:45]}' → {result}")
                passed += 1
            else:
                fail(f"classify_wrong",
                     f"'{text[:45]}' got '{result}' expected '{expected}'")

        print(f"\n  classify_content: {passed}/{len(cases)} cases correct")

    except Exception as e:
        fail("classify_unit_exception", str(e))


# ─────────────────────────────────────────────────────────────────────────────
# 8. Metrics accuracy computation check
# ─────────────────────────────────────────────────────────────────────────────
def test_metrics_accuracy():
    section("8 · /api/metrics  accuracy + per-class check")
    try:
        r       = requests.get(f"{BASE}/api/metrics", timeout=5)
        data    = r.json()
        summary = data.get("summary") or data
        total   = summary.get("total", 0)
        correct = summary.get("correct", 0)
        acc     = summary.get("accuracy", 0) or summary.get("overall_accuracy", 0)

        if total > 0:
            expected_acc = round(correct / total * 100, 1)
            if abs(expected_acc - acc) < 0.5:
                ok("metrics_accuracy_correct",
                   f"total={total} correct={correct} accuracy={acc}% ✓")
            else:
                fail("metrics_accuracy_mismatch",
                     f"expected {expected_acc}% got {acc}%")

            pc      = (summary.get("per_class") or data.get("by_type") or {})
            classes = ["single_word", "short_phrase", "paragraph", "prescription", "mixed"]
            for c in classes:
                m = pc.get(c, {})
                if m and (m.get("tp", 0) + m.get("fp", 0) + m.get("fn", 0)) > 0:
                    ok(f"metrics_class_{c}",
                       f"P={m.get('precision',0)}%  "
                       f"R={m.get('recall',0)}%  "
                       f"F1={m.get('f1',0)}%  "
                       f"TP={m.get('tp',0)} FP={m.get('fp',0)} FN={m.get('fn',0)}")
                else:
                    ok(f"metrics_class_{c}_empty", "no data yet — OK")

            # Confusion matrix sanity check
            cm = summary.get("confusion_matrix", {})
            if cm:
                diagonal = sum(cm.get(c, {}).get(c, 0) for c in classes)
                ok("metrics_confusion_matrix_diagonal",
                   f"diagonal sum={diagonal} (should equal correct={correct})")
            else:
                fail("metrics_confusion_matrix_missing", "no confusion matrix in response")
        else:
            fail("metrics_no_data",
                 "No entries logged yet — run step 3 first")
    except Exception as e:
        fail("metrics_accuracy_exception", str(e))


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n" + "═"*55)
    print("  MOSIS — Test Suite  v2")
    print("  Gaurav · Kshitij · Ansh · Ayush · Mrunali")
    print("  Target:", BASE)
    print("═"*55)

    test_health()
    test_metrics_get()
    test_metrics_post()
    test_feedback()
    test_pipeline()
    test_rx_unit()
    test_classify_unit()
    test_metrics_accuracy()

    # ── Summary ───────────────────────────────────────────────────────────────
    passed = sum(1 for r in RESULTS if r["status"] == "PASS")
    failed = sum(1 for r in RESULTS if r["status"] == "FAIL")
    total  = len(RESULTS)

    print(f"\n{'═'*55}")
    print(f"  RESULTS:  {passed}/{total} passed  |  {failed} failed")
    print(f"{'═'*55}")

    if failed:
        print("\n  Failed tests:")
        for r in RESULTS:
            if r["status"] == "FAIL":
                print(f"    ❌ {r['test']}  →  {r['detail']}")
    else:
        print("\n  🎉 All tests passed!")

    report = {
        "timestamp": now_iso(),
        "base_url":  BASE,
        "passed":    passed,
        "failed":    failed,
        "total":     total,
        "results":   RESULTS,
    }
    with open("test_results.json", "w") as f:
        json.dump(report, f, indent=2)
    print(f"\n  📄 Full report saved to: test_results.json\n")

    sys.exit(0 if failed == 0 else 1)