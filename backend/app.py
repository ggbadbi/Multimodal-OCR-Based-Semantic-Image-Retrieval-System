import json, logging, traceback, threading
from flask import Flask, request, jsonify, Response, stream_with_context
from flask_cors import CORS
import pipeline as pl
import rx_pipeline as rx

app = Flask(__name__)
CORS(app, resources={r"/api/*": {"origins": "*"}})
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


def sse(d):
    return f"data: {json.dumps(d)}\n\n"


def stream_pipeline(image_bytes: bytes):
    try:
        # ── Stage 1: Preprocess ───────────────────────────────────────────────
        yield sse({"stage": "preprocess", "msg": "Preprocessing image...", "progress": 5})
        gray, _ = pl.preprocess(image_bytes)
        yield sse({"stage": "preprocess_done",
                   "msg": f"Ready: {gray.shape[1]}×{gray.shape[0]}", "progress": 12})

        # ── Stage 2: OCR (Ollama Vision primary) ──────────────────────────────
        vision_model = pl._ollama_vision_model or "detecting..."
        yield sse({"stage": "ocr",
                   "msg": f"Ollama Vision reading image ({vision_model})...", "progress": 18})

        raw_text = ""

        if pl._ollama_alive():
            raw_text = pl._safe_str(pl._ollama_vision_ocr(image_bytes))
            log.info(f"Ollama vision: {len(raw_text)} chars")

        if not raw_text or sum(1 for c in raw_text if c.isalpha()) < 2:
            yield sse({"stage": "ocr",
                       "msg": "Ollama returned nothing — EasyOCR fallback...", "progress": 35})
            raw_text = pl._safe_str(pl._easyocr_region(gray))

        if not raw_text or sum(1 for c in raw_text if c.isalpha()) < 2:
            yield sse({"stage": "ocr",
                       "msg": "EasyOCR failed — TrOCR fallback...", "progress": 42})
            raw_text = pl._safe_str(pl._trocr_on_region(gray))

        if not raw_text or sum(1 for c in raw_text if c.isalpha()) < 2:
            yield sse({"stage": "ocr",
                       "msg": "TrOCR failed — Tesseract last resort...", "progress": 48})
            raw_text = pl._safe_str(pl._tesseract_on_region(gray))

        if not raw_text.strip():
            yield sse({"stage": "error",
                       "msg": "No text detected in this image", "progress": 100})
            return

        # ── Refusal/description detection ────────────────────────────────────────
        # If vision LLM returned an apology OR described the image instead of
        # transcribing it (e.g. '"APPLE" (in large letters)' repeated), fall back.
        import re as _re
        _REFUSALS = ("i'm sorry", "i am sorry", "i can't", "i cannot",
                     "i'm unable", "not possible for me", "i apologize",
                     "as an ai", "as a language model", "please provide",
                     "the image appears to be", "it's not possible",
                     "the handwriting is", "making it difficult")
        _DESC_PHRASES = ("(in large letters)", "(in small letters)", "(in the smallest",
                         "(in bold", "(in italic", "displayed in", "in the image",
                         "on the image", "(in a ", "(in the ")
        raw_lower = raw_text.lower()
        desc_hits = sum(1 for p in _DESC_PHRASES if p in raw_lower)
        is_refusal = any(r in raw_lower for r in _REFUSALS)
        is_description = desc_hits >= 2

        if is_description:
            # Try to extract the actual word(s) from the description pattern
            quoted = _re.findall(r'"([^"]{1,40})"', raw_text)
            unique_quoted = list(dict.fromkeys(quoted))
            if unique_quoted:
                raw_text = " ".join(unique_quoted[:3])
                yield sse({"stage": "ocr", "msg": f"Extracted from description: {raw_text}", "progress": 48})
            else:
                is_refusal = True  # treat as failure

        if is_refusal:
            yield sse({"stage": "ocr",
                       "msg": "Vision model refused — Tesseract fallback...", "progress": 48})
            raw_text = pl._safe_str(pl._tesseract_on_region(gray))
            if not raw_text.strip():
                yield sse({"stage": "error",
                           "msg": "No text detected in this image", "progress": 100})
                return

        # Fix hallucinated repetitions before classification
        raw_text = pl._dedupe_hallucination(raw_text)

        wc = len(raw_text.split())
        lc = len([l for l in raw_text.splitlines() if l.strip()])
        yield sse({"stage": "ocr_done",
                   "msg": f"OCR complete: {wc} words, {lc} lines",
                   "progress": 52,
                   "raw_text": raw_text[:800]})

        # ── Stage 3: Classify content type ────────────────────────────────────
        content_type = pl.classify_content(raw_text)
        type_labels  = {
            "single_word":  "Single word detected → generating images",
            "short_phrase": f"Short phrase detected ({wc} words) → generating images",
            "paragraph":    f"Paragraph/document detected ({wc} words, {lc} lines) → transcribing",
            "mixed":        "Mixed content with math detected → processing",
        }
        yield sse({"stage": "classify",
                   "msg": type_labels.get(content_type, content_type),
                   "content_type": content_type,
                   "progress": 58})

        # ── Stage 4a: Word or Short Phrase ────────────────────────────────────
        if content_type in ("single_word", "short_phrase"):
            text_model = pl._ollama_text_model or "rule-based"
            yield sse({"stage": "word_clean",
                       "msg": f"LLM correcting OCR errors ({text_model})...", "progress": 62})

            phrase_info = pl.clean_word_phrase(raw_text, content_type)
            word        = phrase_info["word"]

            yield sse({"stage": "word_clean_done",
                       "msg": f"Detected: {word} (confidence {phrase_info['confidence']}%)",
                       "progress": 68})

            yield sse({"stage": "generate",
                       "msg": f"Generating images for '{word}'...", "progress": 74})

            obj, txt, src = pl.generate_images(word)

            yield sse({"stage": "generate_done",
                       "msg": f"Images ready — source: {src}", "progress": 94})

            _record_metric(content_type)
            yield sse({"stage": "complete", "progress": 100, "result": {
                "type":         content_type,
                "text":         phrase_info["cleaned_text"],
                "raw_ocr":      raw_text,
                "word":         word,
                "object_image": obj,
                "text_image":   txt,
                "image_source": src,
                "confidence":   phrase_info["confidence"],
                "sd_used":      pl.sd_ready() and src == "stable_diffusion",
            }})
            return

        # ── RX Check BEFORE math/mixed — prescriptions often contain 1-0-1 patterns ──
        # that trigger math detection. Check for prescription first.
        try:
            _is_rx_early = rx.is_rx_image(image_bytes, ocr_text=raw_text)
        except Exception as _rx_e:
            log.warning(f"RX early check error: {_rx_e}")
            _is_rx_early = False

        if _is_rx_early:
            yield sse({"stage": "classify",
                       "msg": "💊 Prescription detected — extracting medicines...",
                       "content_type": "prescription", "progress": 60})
            rx_data = rx.process_prescription(image_bytes, gray, raw_text)
            med_count = len(rx_data.get("medicines", []))
            yield sse({"stage": "clean_done",
                       "msg": f"{med_count} medicine(s) extracted", "progress": 95})
            _record_metric("prescription")
            yield sse({"stage": "complete", "progress": 100, "result": rx_data})
            return

        # ── Stage 4b: Math / Mixed ────────────────────────────────────────────
        if content_type == "mixed":
            yield sse({"stage": "math",
                       "msg": "Math detected — running Pix2Tex for LaTeX...", "progress": 62})

            content_blocks = []
            math_lines  = []
            text_lines  = []
            for line in raw_text.splitlines():
                if pl.detect_math(line):
                    math_lines.append(line)
                elif line.strip():
                    text_lines.append(line)

            if text_lines:
                cleaned_text = pl.clean_text("\n".join(text_lines))
                content_blocks.append({"type": "text", "value": cleaned_text})

            for mline in math_lines:
                latex = ""
                regions = pl.detect_layout_regions(gray)
                for region in regions:
                    latex = pl._pix2tex_on_region(region["crop"])
                    if latex:
                        break
                content_blocks.append({"type": "math", "value": latex if latex else mline})

            full_text = "\n".join(b["value"] for b in content_blocks)
            yield sse({"stage": "complete", "progress": 100, "result": {
                "type":    "mixed",
                "content": content_blocks,
                "text":    full_text,
                "raw_ocr": raw_text,
                "confidence": 80,
                "object_image": None, "text_image": None,
                "word": None, "image_source": None, "sd_used": False,
            }})
            return

        # ── Stage 4c: Paragraph ───────────────────────────────────────────────

        # Check if this is a doctor's prescription (keyword scan + optional vision check)
        is_rx = False
        try:
            is_rx = rx.is_rx_image(image_bytes, ocr_text=raw_text)
        except Exception as _rx_e:
            log.warning(f"RX detection error: {_rx_e}")

        if is_rx:
            yield sse({"stage": "clean",
                       "msg": "💊 Prescription detected — extracting medicines...",
                       "progress": 62})
            rx_data = rx.process_prescription(image_bytes, gray, raw_text)
            med_count = len(rx_data.get("medicines", []))
            yield sse({"stage": "clean_done",
                       "msg": f"{med_count} medicine(s) extracted",
                       "progress": 95})
            yield sse({"stage": "complete", "progress": 100, "result": rx_data})
            return

        # Regular paragraph — clean text
        text_model = pl._ollama_text_model or "rule-based"
        yield sse({"stage": "clean",
                   "msg": f"LLM correcting OCR text ({text_model})...", "progress": 62})

        cleaned = pl.clean_text(raw_text)

        yield sse({"stage": "clean_done",
                   "msg": f"Text ready: {len(cleaned)} characters — generating image...",
                   "progress": 80})

        # Generate a thematic image for the paragraph
        yield sse({"stage": "generate",
                   "msg": "Generating contextual image for paragraph...", "progress": 85})

        para_img = None
        img_src  = "none"
        try:
            para_img = rx.generate_paragraph_image(cleaned or raw_text)
            if para_img:
                img_src = "stable_diffusion" if pl.sd_ready() else "unsplash"
        except Exception as _img_e:
            log.warning(f"Paragraph image error: {_img_e}")

        yield sse({"stage": "generate_done",
                   "msg": f"Image ready — source: {img_src}", "progress": 95})

        yield sse({"stage": "complete", "progress": 100, "result": {
            "type":         "paragraph",
            "text":         cleaned,
            "raw_ocr":      raw_text,
            "confidence":   75,
            "object_image": para_img,
            "text_image":   None,
            "word":         None,
            "image_source": img_src,
            "sd_used":      pl.sd_ready() and img_src == "stable_diffusion",
        }})

    except Exception as e:
        log.error(traceback.format_exc())
        yield sse({"stage": "error", "msg": str(e), "progress": 100})


@app.route("/api/process", methods=["POST"])
def process():
    if "image" not in request.files:
        return jsonify({"error": "No image"}), 400
    b = request.files["image"].read()
    if len(b) > 30 * 1024 * 1024:
        return jsonify({"error": "File too large"}), 413
    return Response(
        stream_with_context(stream_pipeline(b)),
        mimetype="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
    )


# ── Metrics tracking ─────────────────────────────────────────────────────────
_metrics = {
    "total": 0,
    "correct": 0,
    "by_type": {
        "single_word":  {"total":0,"correct":0},
        "short_phrase": {"total":0,"correct":0},
        "paragraph":    {"total":0,"correct":0},
        "prescription": {"total":0,"correct":0},
        "mixed":        {"total":0,"correct":0},
    },
    # Confusion matrix: actual → predicted
    "confusion": {},
    "ocr_engine_usage": {"ollama_vision":0,"easyocr":0,"trocr":0,"tesseract":0},
    "history": [],  # last 50 results
}
_metrics_lock = threading.Lock()

def _record_metric(predicted_type: str, ocr_engine: str = "ollama_vision"):
    with _metrics_lock:
        _metrics["total"] += 1
        if predicted_type in _metrics["by_type"]:
            _metrics["by_type"][predicted_type]["total"] += 1
        if ocr_engine in _metrics["ocr_engine_usage"]:
            _metrics["ocr_engine_usage"][ocr_engine] += 1
        import time as _time
        _metrics["history"].append({
            "type": predicted_type,
            "engine": ocr_engine,
            "time": _time.strftime("%H:%M:%S"),
        })
        if len(_metrics["history"]) > 50:
            _metrics["history"] = _metrics["history"][-50:]


@app.route("/api/feedback", methods=["POST"])
def feedback():
    """User confirms or corrects the predicted type — writes to metrics_log.json."""
    import json as _json
    from datetime import datetime as _dt
    METRICS_FILE = "metrics_log.json"
    body      = request.get_json(silent=True) or {}
    predicted = body.get("predicted", "")
    actual    = body.get("actual", "")
    if not predicted or not actual:
        return jsonify({"error": "predicted and actual are required"}), 400
    entry = {
        "predicted": predicted,
        "actual":    actual,
        "correct":   predicted == actual,
        "note":      body.get("note", "via feedback button"),
        "timestamp": _dt.utcnow().isoformat(),
    }
    try:
        with open(METRICS_FILE) as fh:
            fdata = _json.load(fh)
        if "entries" not in fdata:
            fdata = {"entries": [], "summary": {}}
    except Exception:
        fdata = {"entries": [], "summary": {}}
    fdata["entries"].append(entry)
    with open(METRICS_FILE, "w") as fh:
        _json.dump(fdata, fh, indent=2)
    return jsonify({"ok": True})


@app.route("/api/metrics", methods=["GET", "POST"])
def metrics():
    """
    GET  — returns full metrics (file-based, persists across restarts).
           Response shape the frontend expects:
             { summary: { total, correct, accuracy, confusion_matrix, per_class }, entries: [...] }
    POST — records a prediction entry and recomputes summary.
             body: { predicted, actual, correct?, note?, timestamp? }
    """
    import json as _json
    METRICS_FILE = "metrics_log.json"
    CLASSES = ["single_word", "short_phrase", "paragraph", "prescription", "mixed"]

    def _load():
        try:
            with open(METRICS_FILE) as f:
                d = _json.load(f)
                # normalise: must have "entries" list
                if "entries" not in d:
                    d = {"entries": [], "summary": {}}
                return d
        except Exception:
            return {"entries": [], "summary": {}}

    def _compute_summary(entries):
        n       = len(entries)
        correct = sum(1 for e in entries if e.get("correct") or e.get("predicted") == e.get("actual"))
        cm = {c: {c2: 0 for c2 in CLASSES} for c in CLASSES}
        for e in entries:
            pred   = e.get("predicted", "")
            actual = e.get("actual", "")
            if pred in CLASSES and actual in CLASSES:
                cm[actual][pred] += 1
        per_class = {}
        for c in CLASSES:
            tp = cm[c][c]
            fp = sum(cm[r][c] for r in CLASSES if r != c)
            fn = sum(cm[c][p] for p in CLASSES if p != c)
            prec = round(tp / (tp + fp) * 100, 1) if (tp + fp) else 0
            rec  = round(tp / (tp + fn) * 100, 1) if (tp + fn) else 0
            f1   = round(2 * prec * rec / (prec + rec), 1) if (prec + rec) else 0
            per_class[c] = {"precision": prec, "recall": rec, "f1": f1,
                            "tp": tp, "fp": fp, "fn": fn}
        return {
            "total":            n,
            "correct":          correct,
            "accuracy":         round(correct / n * 100, 1) if n else 0,
            "confusion_matrix": cm,
            "per_class":        per_class,
        }

    def _save(data):
        with open(METRICS_FILE, "w") as f:
            _json.dump(data, f, indent=2)

    # ── POST: log a prediction ───────────────────────────────────────────────
    if request.method == "POST":
        try:
            entry = request.get_json(force=True) or {}
            if not entry.get("predicted") or not entry.get("actual"):
                return jsonify({"error": "predicted and actual are required"}), 400
            # auto-fill correct flag
            if "correct" not in entry:
                entry["correct"] = (entry["predicted"] == entry["actual"])
            from datetime import datetime as _dt
            entry.setdefault("timestamp", _dt.utcnow().isoformat())
            data = _load()
            data["entries"].append(entry)
            data["summary"] = _compute_summary(data["entries"])
            _save(data)
            return jsonify({"status": "ok",
                            "total":  data["summary"]["total"],
                            "accuracy": data["summary"]["accuracy"]})
        except Exception as e:
            return jsonify({"error": str(e)}), 400

    # ── GET: return full metrics ─────────────────────────────────────────────
    data = _load()
    # always recompute so the file is self-healing
    data["summary"] = _compute_summary(data["entries"])
    return jsonify({"summary": data["summary"], "entries": data["entries"][-50:]})


@app.route("/api/health", methods=["GET"])
def health():
    import torch, requests as req
    ollama_ok, models = False, []
    try:
        r = req.get("http://localhost:11434/api/tags", timeout=3)
        if r.status_code == 200:
            ollama_ok = True
            models    = [m["name"] for m in r.json().get("models", [])]
    except: pass

    gpu_info = pl.get_gpu_info()

    return jsonify({
        "status":        "ok",
        "trocr_loaded":  pl._trocr_model is not None,
        "sd_ready":      pl.sd_ready(),
        "ollama":        ollama_ok,
        "ollama_models": models,
        "ollama_vision_model": pl._ollama_vision_model,
        "ollama_text_model":   pl._ollama_text_model,
        "gpu":           gpu_info.get("available", False),
        "gpu_name":      gpu_info.get("name"),
        "gpu_total_gb":  gpu_info.get("total_gb"),
        "gpu_used_gb":   gpu_info.get("used_gb"),
        "gpu_free_gb":   gpu_info.get("free_gb"),
    })


if __name__ == "__main__":
    print("=" * 55)
    print("  MOSIS — Multimodal OCR-Based Semantic Image Retrieval System")
    print("  Gaurav · Kshitij · Ansh · Ayush · Mrunali")
    print("=" * 55)
    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)