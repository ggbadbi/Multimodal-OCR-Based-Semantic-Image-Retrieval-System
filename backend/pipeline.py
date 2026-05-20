"""
pipeline.py — Team: Gaurav, Kshitij, Ansh, Ayush, Mrunali

ARCHITECTURE:
  Image
    → Preprocessing      (grayscale, CLAHE, deskew, adaptive threshold)
    → OCR                (Ollama Vision PRIMARY → TrOCR → EasyOCR → Tesseract)
    → Content Type       (single_word | short_phrase | paragraph | mixed)
    → Image Generation   (word/phrase → SD/Unsplash/PIL)
    → LLM Correction     (LLaMA3 via Ollama, rule-based fallback)
    → Structured Output

CONTENT TYPES:
  single_word  (1 word)        → object image + typography image
  short_phrase (2-4 words)     → object image + typography image
  paragraph    (5+ words)      → clean readable text
  mixed        (text + math)   → structured blocks

MODELS (loaded ONCE at startup):
  TrOCR     — microsoft/trocr-large-handwritten (fallback OCR)
  Pix2Tex   — loaded ONLY when math detected
  SD        — background thread, used when available
"""

import cv2, numpy as np, base64, json, logging, requests, io, time, threading, re
from PIL import Image, ImageDraw, ImageFont
import torch

log    = logging.getLogger(__name__)
OLLAMA = "http://localhost:11434"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
log.info(f"Device: {DEVICE}")

if DEVICE == "cuda":
    log.info(f"GPU: {torch.cuda.get_device_name(0)}")
    log.info(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")


# ═══════════════════════════════════════════════════════════════════════════════
# OLLAMA MODEL DETECTION — cached at startup
# ═══════════════════════════════════════════════════════════════════════════════

_ollama_vision_model = None   # best vision model available
_ollama_text_model   = None   # best text/LLM model available
_ollama_models_lock  = threading.Lock()

def _detect_ollama_models():
    """Query Ollama and pick the best vision + text models available."""
    global _ollama_vision_model, _ollama_text_model
    with _ollama_models_lock:
        if _ollama_vision_model is not None:
            return  # already detected

    try:
        r = requests.get(f"{OLLAMA}/api/tags", timeout=3)
        if r.status_code != 200:
            return
        names = [m["name"] for m in r.json().get("models", [])]
        log.info(f"Ollama models available: {names}")

        # Vision model preference order
        vision_pref = [
            "qwen2.5vl:7b", "qwen2.5vl:latest", "qwen2.5vl",
            "llama3.2-vision:11b", "llama3.2-vision:latest", "llama3.2-vision",
            "llava:34b", "llava:13b", "llava:latest", "llava",
            "minicpm-v:latest", "moondream:latest",
        ]
        for pref in vision_pref:
            for n in names:
                if n == pref or n.startswith(pref.split(":")[0] + ":"):
                    with _ollama_models_lock:
                        _ollama_vision_model = n
                    log.info(f"Selected vision model: {n}")
                    break
            if _ollama_vision_model:
                break

        # If none matched, try any model with "vision" or "llava" in name
        if not _ollama_vision_model:
            for n in names:
                nl = n.lower()
                if any(k in nl for k in ("vision", "llava", "vl", "moondream", "minicpm")):
                    with _ollama_models_lock:
                        _ollama_vision_model = n
                    log.info(f"Selected vision model (fallback): {n}")
                    break

        # Text model preference order
        text_pref = [
            "qwen2.5:14b", "qwen2.5:latest", "qwen2.5:7b", "qwen2.5",
            "llama3.1:latest", "llama3.1:8b", "llama3.1",
            "llama3:latest", "llama3:8b", "llama3",
            "llama3.2:latest", "llama3.2:3b", "llama3.2",
            "mistral:latest", "mistral", "phi3:latest", "phi3",
            "gemma2:latest", "gemma2", "gemma:latest", "gemma",
        ]
        for pref in text_pref:
            for n in names:
                if n == pref or n.startswith(pref.split(":")[0] + ":"):
                    with _ollama_models_lock:
                        _ollama_text_model = n
                    log.info(f"Selected text model: {n}")
                    break
            if _ollama_text_model:
                break

        # Fallback: any non-vision model
        if not _ollama_text_model:
            for n in names:
                nl = n.lower()
                if not any(k in nl for k in ("vision", "llava", "vl", "moondream", "minicpm")):
                    with _ollama_models_lock:
                        _ollama_text_model = n
                    log.info(f"Selected text model (fallback): {n}")
                    break

    except Exception as e:
        log.warning(f"Ollama model detection failed: {e}")

# Run at startup in background
threading.Thread(target=_detect_ollama_models, daemon=True).start()


# ═══════════════════════════════════════════════════════════════════════════════
# MODEL LOADING — once at startup
# ═══════════════════════════════════════════════════════════════════════════════

# ── TrOCR ─────────────────────────────────────────────────────────────────────
_trocr_proc  = None
_trocr_model = None

def _init_trocr():
    global _trocr_proc, _trocr_model
    try:
        from transformers import TrOCRProcessor, VisionEncoderDecoderModel
        log.info("Loading TrOCR...")
        cache = "C:/tmp/trocr"
        _trocr_proc  = TrOCRProcessor.from_pretrained(
            "microsoft/trocr-large-handwritten", cache_dir=cache)
        _trocr_model = VisionEncoderDecoderModel.from_pretrained(
            "microsoft/trocr-large-handwritten", cache_dir=cache).to(DEVICE)
        _trocr_model.eval()
        log.info("TrOCR ready.")
    except Exception as e:
        log.warning(f"TrOCR init failed: {e}")

_init_trocr()


# ── Pix2Tex — loaded ONLY when math is detected ───────────────────────────────
_pix2tex_model = None
_pix2tex_lock  = threading.Lock()

def _get_pix2tex():
    global _pix2tex_model
    with _pix2tex_lock:
        if _pix2tex_model is not None:
            return _pix2tex_model
        try:
            from pix2tex.cli import LatexOCR
            log.info("Loading Pix2Tex (math OCR)...")
            _pix2tex_model = LatexOCR()
            log.info("Pix2Tex ready.")
        except Exception as e:
            log.warning(f"Pix2Tex load failed: {e}")
            _pix2tex_model = None
        return _pix2tex_model


# ── Stable Diffusion — background thread ─────────────────────────────────────
_sd_pipe    = None
_sd_loading = False
_sd_lock    = threading.Lock()

def _load_sd():
    global _sd_pipe, _sd_loading
    try:
        from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler
        pipe = StableDiffusionPipeline.from_pretrained(
            "stable-diffusion-v1-5/stable-diffusion-v1-5",
            torch_dtype=torch.float16 if DEVICE == "cuda" else torch.float32,
            safety_checker=None, requires_safety_checker=False)
        pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
        pipe = pipe.to(DEVICE)
        pipe.enable_attention_slicing()
        with _sd_lock:
            _sd_pipe = pipe
        log.info("SD ready.")
    except Exception as e:
        log.warning(f"SD failed: {e}")
    finally:
        _sd_loading = False

def _ensure_sd():
    global _sd_loading
    with _sd_lock:
        if _sd_pipe is None and not _sd_loading:
            _sd_loading = True
            threading.Thread(target=_load_sd, daemon=True).start()

def sd_ready():
    with _sd_lock:
        return _sd_pipe is not None

_ensure_sd()


# ═══════════════════════════════════════════════════════════════════════════════
# HELPERS
# ═══════════════════════════════════════════════════════════════════════════════

def _safe_str(v) -> str:
    if isinstance(v, (list, tuple)):
        v = v[0] if v else ""
    return str(v or "").strip()

def _is_good(text: str) -> bool:
    if not text or len(text.strip()) < 2:
        return False
    return sum(1 for c in text if c.isalpha()) / max(len(text), 1) > 0.25

def _quality_score(text: str) -> float:
    if not text or len(text.strip()) < 2:
        return 0.0
    alpha = sum(1 for c in text if c.isalpha()) / max(len(text), 1)
    words = text.split()
    avg_wl = sum(len(w) for w in words) / max(len(words), 1)
    return round(alpha * min(avg_wl / 4.0, 1.0), 3)

def _ollama_alive() -> bool:
    try:
        r = requests.get(f"{OLLAMA}/api/tags", timeout=2)
        return r.status_code == 200
    except Exception:
        return False

def get_gpu_info() -> dict:
    """Return GPU usage info for health endpoint."""
    if not torch.cuda.is_available():
        return {"available": False}
    try:
        props = torch.cuda.get_device_properties(0)
        mem_alloc = torch.cuda.memory_allocated(0)
        mem_total = props.total_memory
        return {
            "available": True,
            "name": props.name,
            "total_gb": round(mem_total / 1e9, 1),
            "used_gb":  round(mem_alloc  / 1e9, 2),
            "free_gb":  round((mem_total - mem_alloc) / 1e9, 2),
        }
    except Exception as e:
        return {"available": True, "error": str(e)}


# ═══════════════════════════════════════════════════════════════════════════════
# STAGE 1 — PREPROCESSING
# ═══════════════════════════════════════════════════════════════════════════════

def preprocess(image_bytes: bytes):
    """Returns (gray_processed, original_bgr)"""
    nparr = np.frombuffer(image_bytes, np.uint8)
    bgr   = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("Cannot decode image")

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape

    # Upscale small images
    if max(h, w) < 800:
        s    = 800 / max(h, w)
        gray = cv2.resize(gray, (int(w*s), int(h*s)), interpolation=cv2.INTER_LANCZOS4)
        bgr  = cv2.resize(bgr,  (int(w*s), int(h*s)), interpolation=cv2.INTER_LANCZOS4)

    gray = cv2.fastNlMeansDenoising(gray, h=10)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray  = clahe.apply(gray)

    gray = _deskew(gray)

    if np.mean(gray) < 100:
        gray = cv2.bitwise_not(gray)

    return gray, bgr


def _deskew(gray: np.ndarray) -> np.ndarray:
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)
    lines = cv2.HoughLinesP(edges, 1, np.pi/180, 80, minLineLength=50, maxLineGap=10)
    if lines is None:
        return gray
    angles = [np.degrees(np.arctan2(l[0][3]-l[0][1], l[0][2]-l[0][0]))
              for l in lines
              if l[0][2] != l[0][0] and -45 < np.degrees(np.arctan2(l[0][3]-l[0][1], l[0][2]-l[0][0])) < 45]
    if not angles:
        return gray
    angle = float(np.median(angles))
    if abs(angle) < 0.3:
        return gray
    h, w = gray.shape
    M    = cv2.getRotationMatrix2D((w//2, h//2), angle, 1.0)
    return cv2.warpAffine(gray, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


# ═══════════════════════════════════════════════════════════════════════════════
# STAGE 2 — OCR
# Priority: Ollama Vision (best) → EasyOCR → TrOCR → Tesseract
# ═══════════════════════════════════════════════════════════════════════════════

def _dedupe_hallucination(text: str) -> str:
    """
    Detect and fix vision model hallucinations where the model repeats
    a single character or word thousands of times (e.g. "APPLE\nE\nE\nE...").
    Returns the meaningful content only.
    """
    if not text:
        return text
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    if len(lines) < 5:
        return text

    # Count how often each unique line appears
    from collections import Counter
    counts = Counter(lines)
    most_common_line, most_common_count = counts.most_common(1)[0]
    repeat_ratio = most_common_count / len(lines)

    # If >40% of lines are the same token, it's a hallucination
    if repeat_ratio > 0.40:
        log.warning(f"Hallucination detected: '{most_common_line}' repeated {most_common_count}/{len(lines)} times")
        # Keep only unique lines that are NOT the hallucinated filler
        unique_lines = []
        seen = set()
        for line in lines:
            if line == most_common_line:
                continue  # skip the repeated junk
            if line not in seen:
                seen.add(line)
                unique_lines.append(line)
        result = "\n".join(unique_lines).strip()
        log.info(f"After dedup: {repr(result[:80])}")
        return result if result else most_common_line

    # Also check for character-level repetition (single char repeated)
    stripped = text.replace("\n", "").replace(" ", "")
    if len(stripped) > 10:
        unique_chars = set(stripped)
        if len(unique_chars) <= 3 and len(stripped) > 20:
            log.warning(f"Single-char hallucination: {unique_chars}")
            # Return just the first meaningful line
            return lines[0] if lines else text

    return text


def _ollama_vision_ocr(image_bytes: bytes) -> str:
    """
    Primary OCR via Ollama Vision.
    Tries multiple prompts + all available vision models for best handwriting results.
    """
    if _ollama_vision_model is None:
        _detect_ollama_models()
    if not _ollama_vision_model:
        log.warning("No Ollama vision model found — skipping")
        return ""

    # Preprocess: upscale small images for better OCR, cap at 2000px
    try:
        from PIL import Image as _PIL
        img = _PIL.open(io.BytesIO(image_bytes)).convert("RGB")
        w, h = img.size
        if max(w, h) < 800:
            scale = 1200 / max(w, h)
            img = img.resize((int(w*scale), int(h*scale)), _PIL.LANCZOS)
        elif max(w, h) > 2000:
            scale = 2000 / max(w, h)
            img = img.resize((int(w*scale), int(h*scale)), _PIL.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, format="PNG")  # PNG keeps more detail than JPEG for text
        image_bytes = buf.getvalue()
    except Exception as ex:
        log.warning(f"Vision preprocess failed: {ex}")

    b64 = base64.b64encode(image_bytes).decode()

    # Multiple prompt strategies — different prompts work better for different models
    prompts = [
        # Prompt 1: explicit — do NOT describe, just output the text characters
        ("Output ONLY the exact text/letters/words you see in this image. "
         "Do not describe font size, style, or layout. "
         "Do not say 'in large letters' or 'in bold'. "
         "Just write the actual words exactly as they appear, nothing else."),
        # Prompt 2: for handwritten content
        ("Please transcribe every word of text in this image exactly as written, "
         "line by line. Output ONLY the transcribed text with no commentary, "
         "no descriptions of font size or style, and no extra explanation."),
        # Prompt 3: minimal — sometimes less instruction produces better output
        "What text is written in this image? Output only the text, nothing else.",
    ]

    # Collect all available vision models to try as fallbacks
    vision_models_to_try = [_ollama_vision_model]
    try:
        r = requests.get(f"{OLLAMA}/api/tags", timeout=3)
        if r.status_code == 200:
            all_names = [m["name"] for m in r.json().get("models", [])]
            vision_keywords = ("vision", "llava", "vl", "moondream", "minicpm")
            for n in all_names:
                if any(k in n.lower() for k in vision_keywords) and n not in vision_models_to_try:
                    vision_models_to_try.append(n)
    except Exception:
        pass

    best_text, best_alpha = "", 0
    PREAMBLES = ("here is the transcription:", "here is the text:", "the text reads:",
                 "transcription:", "text:", "here's the transcribed text:",
                 "i'll transcribe", "the handwriting reads:")

    for model in vision_models_to_try:
        for prompt in prompts:
            try:
                log.info(f"Vision OCR attempt: model={model}")
                resp = requests.post(f"{OLLAMA}/api/generate", json={
                    "model":   model,
                    "prompt":  prompt,
                    "images":  [b64],
                    "stream":  False,
                    "options": {"temperature": 0.05, "num_predict": 2048, "top_p": 0.9}
                }, timeout=200)
                resp.raise_for_status()
                text = _safe_str(resp.json().get("response", ""))

                # Strip common LLM preambles
                text_lower = text.lower()
                for pre in PREAMBLES:
                    if text_lower.startswith(pre):
                        text = text[len(pre):].strip()
                        text_lower = text.lower()
                        break

                # Detect LLM refusals / image descriptions — skip, let fallback OCR handle it
                REFUSALS = (
                    "i'm sorry", "i am sorry", "i can't", "i cannot",
                    "i'm unable", "i am unable", "not possible for me",
                    "i apologize", "as an ai", "as a language model",
                    "i'd be happy", "please provide", "could you provide",
                    "i don't see any text", "there is no text", "no text visible",
                    "the image appears to be", "it's not possible",
                )
                # Detect image DESCRIPTIONS instead of transcriptions
                # e.g. '"APPLE" (in large letters)' repeated many times
                DESCRIPTION_PHRASES = (
                    "(in large letters)", "(in small letters)", "(in the smallest",
                    "(in bold", "(in italic", "displayed in", "written in",
                    "the word", "the text reads", "the image shows",
                    "in the image", "on the image", "(in a", "(in the",
                )
                description_hits = sum(1 for p in DESCRIPTION_PHRASES if p in text_lower)
                is_description = description_hits >= 2

                if any(r in text_lower for r in REFUSALS) or is_description:
                    # If it's a description, try to extract just the actual word from it
                    if is_description:
                        import re as _re
                        quoted = _re.findall(r'"([^"]{1,40})"', text)
                        unique_quoted = list(dict.fromkeys(quoted))
                        if unique_quoted:
                            extracted = " ".join(unique_quoted[:3])
                            log.info(f"Vision OCR: extracted from description: {repr(extracted)}")
                            return extracted
                    log.warning(f"Vision OCR: model={model} returned refusal/description, trying next")
                    continue

                # Fix hallucinated repetition (e.g. "APPLE\nE\nE\nE..." repeated 1024x)
                text = _dedupe_hallucination(text)
                text_lower = text.lower()

                alpha = sum(1 for c in text if c.isalpha())
                log.info(f"Vision OCR: model={model}, alpha={alpha}, chars={len(text)}")

                if alpha > best_alpha:
                    best_text, best_alpha = text, alpha

                if alpha >= 5:
                    log.info(f"Vision OCR success with model={model}")
                    return best_text

            except Exception as e:
                log.warning(f"Vision OCR model={model} failed: {e}")
                continue

        # Skip other models only if we got a genuinely good result (not just noise)
        if best_alpha >= 30:
            break

    if best_text:
        log.info(f"Vision OCR returning best result: {best_alpha} alpha chars")
        return best_text

    log.warning("All vision OCR attempts failed or returned empty")
    return ""

def _split_lines(gray: np.ndarray) -> list:
    H, W = gray.shape
    _, bin_inv = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    est_line_h = max(H // 30, 8)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (W // 4, est_line_h // 3))
    dilated = cv2.dilate(bin_inv, kernel, iterations=1)
    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if h < est_line_h or w < W * 0.05:
            continue
        boxes.append((y, x, y + h, x + w))
    boxes.sort(key=lambda b: b[0])
    crops = []
    for (y1, x1, y2, x2) in boxes:
        pad = 4
        y1c = max(0, y1 - pad); y2c = min(H, y2 + pad)
        x1c = max(0, x1 - pad); x2c = min(W, x2 + pad)
        crop = gray[y1c:y2c, x1c:x2c]
        if crop.size == 0:
            continue
        _, bc = cv2.threshold(crop, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        ink_ratio = np.sum(bc > 0) / bc.size
        if ink_ratio < 0.02 or ink_ratio > 0.90:
            continue
        crops.append(crop)
    if crops:
        return crops
    h_proj    = np.sum(bin_inv, axis=1).astype(float)
    threshold = np.max(h_proj) * 0.05
    h_smooth  = np.convolve(h_proj, np.ones(3)/3, mode='same')
    lines, in_l, start = [], False, 0
    for i, v in enumerate(h_smooth):
        if not in_l and v > threshold:
            in_l, start = True, i
        elif in_l and v <= threshold:
            in_l = False
            if i - start > est_line_h:
                lines.append(gray[max(0,start-3):min(H,i+3), :])
    if in_l:
        lines.append(gray[start:, :])
    filtered = [l for l in lines if l.shape[0] >= est_line_h]
    return filtered if filtered else [gray]


def _prepare_line(line_arr: np.ndarray, target_h: int = 64) -> np.ndarray:
    lh, lw = line_arr.shape
    scale    = target_h / max(lh, 1)
    new_w    = max(int(lw * scale), target_h * 2)
    resized  = cv2.resize(line_arr, (new_w, target_h), interpolation=cv2.INTER_LANCZOS4)
    clahe   = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
    enhanced = clahe.apply(resized)
    blur    = cv2.GaussianBlur(enhanced, (0, 0), 1)
    sharp   = cv2.addWeighted(enhanced, 1.5, blur, -0.5, 0)
    return sharp


def _is_noisy_line(text: str) -> bool:
    t = text.strip()
    if len(t) < 3:
        return True
    alpha = sum(1 for c in t if c.isalpha())
    if alpha / max(len(t), 1) < 0.30:
        return True
    if len(set(t.replace(" ", ""))) < 3 and len(t) > 4:
        return True
    return False


def _trocr_on_region(region_gray: np.ndarray) -> str:
    if _trocr_proc is None or _trocr_model is None:
        return _easyocr_region(region_gray)
    try:
        lines = _split_lines(region_gray)
        texts = []
        for line_arr in lines:
            prepared = _prepare_line(line_arr, target_h=64)
            pil      = Image.fromarray(prepared).convert("RGB")
            pv       = _trocr_proc(images=pil, return_tensors="pt").pixel_values.to(DEVICE)
            with torch.no_grad():
                ids = _trocr_model.generate(pv, max_new_tokens=128, num_beams=4, early_stopping=True)
            raw  = _trocr_proc.batch_decode(ids, skip_special_tokens=True)
            t    = _safe_str(raw[0] if raw else "")
            if t and not _is_noisy_line(t):
                texts.append(t)
        result = "\n".join(texts)
        if _is_good(result):
            return result
    except Exception as e:
        log.warning(f"TrOCR region error: {e}")
    fb = _easyocr_region(region_gray)
    if _is_good(fb):
        return fb
    return _tesseract_on_region(region_gray)


_easyocr_reader = None

def _easyocr_region(gray: np.ndarray) -> str:
    global _easyocr_reader
    try:
        if _easyocr_reader is None:
            import easyocr
            _easyocr_reader = easyocr.Reader(
                ["en"], gpu=(DEVICE == "cuda"),
                model_storage_directory="C:/tmp/easyocr",
                download_enabled=True, verbose=False)
        arr     = np.array(Image.fromarray(gray).convert("RGB"))
        results = _easyocr_reader.readtext(arr, detail=0, paragraph=False)
        return "\n".join(r.strip() for r in results if r.strip())
    except Exception as e:
        log.warning(f"EasyOCR: {e}")
        return ""


def _tesseract_on_region(gray: np.ndarray) -> str:
    try:
        import pytesseract
        return _safe_str(pytesseract.image_to_string(
            Image.fromarray(gray), config="--oem 1 --psm 6"))
    except Exception as e:
        log.warning(f"Tesseract region: {e}")
        return ""


def ocr(image_bytes: bytes, gray: np.ndarray) -> str:
    """
    Full OCR pipeline. Priority:
      1. Ollama Vision  — primary for all content
      2. EasyOCR        — best free fallback for paragraphs
      3. TrOCR          — handwriting specialised
      4. Tesseract      — last resort
    """
    if _ollama_alive():
        text = _safe_str(_ollama_vision_ocr(image_bytes))
        if text and sum(1 for c in text if c.isalpha()) >= 2:
            log.info(f"OCR=Ollama_vision chars={len(text)}")
            return text

    # EasyOCR is better than TrOCR for multi-line paragraphs
    text = _safe_str(_easyocr_region(gray))
    if _quality_score(text) >= 0.20:
        log.info(f"OCR=EasyOCR score={_quality_score(text)} chars={len(text)}")
        return text

    text = _safe_str(_trocr_on_region(gray))
    if _quality_score(text) >= 0.25:
        log.info(f"OCR=TrOCR score={_quality_score(text)} chars={len(text)}")
        return text

    text = _safe_str(_tesseract_on_region(gray))
    log.info(f"OCR=Tesseract chars={len(text)}")
    return text


# ═══════════════════════════════════════════════════════════════════════════════
# STAGE 3 — MATH DETECTION (text-based only)
# NOTE: Threshold raised to avoid false positives on messy handwriting
# ═══════════════════════════════════════════════════════════════════════════════

MATH_SYMBOLS = set("=+-*/^∑√∫∂∆∇≈≠≤≥∈∉⊂⊃∪∩∞±×÷αβγδεζηθιλμπρστφψωΩΓΔΘΛΞΠΣΦΨ")
MATH_PATTERNS = [
    r'\d+\s*[+\-*/=]\s*\d+',
    r'[a-zA-Z]\s*[+\-*/=]\s*[a-zA-Z0-9]',
    r'\^[\d{(]',
    r'\d+/\d+',
    r'\\(?:frac|sqrt|sum|int|lim)',
    r'\b(?:sin|cos|tan|log|ln|exp)\s*\(',
    r'[A-Za-z]\s*\^\s*\d',
    r'\d+\s*=\s*\d+',
]

def detect_math(text_or_region) -> bool:
    """
    Returns True ONLY if the text clearly contains mathematical expressions.
    Threshold is intentionally high to avoid false positives on noisy OCR.
    """
    if not isinstance(text_or_region, str):
        return False
    text = text_or_region

    # Need at least 5 math symbols (raised from 3 to avoid noise)
    sym_count = sum(1 for c in text if c in MATH_SYMBOLS)
    if sym_count >= 5:
        return True

    # Need at least 3 pattern matches (raised from 2)
    pattern_hits = sum(1 for p in MATH_PATTERNS if re.search(p, text))
    if pattern_hits >= 3:
        return True

    return False


def _pix2tex_on_region(region_gray: np.ndarray) -> str:
    model = _get_pix2tex()
    if model is None:
        return ""
    try:
        pil = Image.fromarray(region_gray).convert("RGB")
        result = model(pil)
        latex  = _safe_str(result)
        log.info(f"Pix2Tex: {repr(latex[:60])}")
        return latex
    except Exception as e:
        log.warning(f"Pix2Tex error: {e}")
        return ""


# ═══════════════════════════════════════════════════════════════════════════════
# STAGE 4 — CONTENT TYPE DETECTION
# single_word | short_phrase | paragraph | mixed
# ═══════════════════════════════════════════════════════════════════════════════

# Known multi-word searchable phrases that should get image output
_PHRASE_INDICATORS = {
    "ice cream", "hot dog", "french fries", "peanut butter",
    "strawberry", "watermelon", "pineapple", "blueberry",
    "shahrukh khan", "shah rukh khan", "eiffel tower",
    "golden gate", "mount everest",
}

def classify_content(raw_text: str) -> str:
    """
    Returns one of: 'single_word', 'short_phrase', 'paragraph', 'mixed'

    single_word  : exactly 1 alpha word
    short_phrase : 2-4 words, looks like a thing/name/object
    paragraph    : 5+ words OR clearly a full sentence/document
    mixed        : contains math equations (strict threshold)
    """
    # Check math ONLY if strict threshold met (avoids false positives)
    if detect_math(raw_text):
        return "mixed"

    # Extract clean alpha words
    clean_words = [
        w.strip(".,!?;:\"'()-[]") for w in raw_text.split()
        if len(w.strip(".,!?;:\"'()-[]")) >= 1
    ]
    alpha_words = [w for w in clean_words if any(c.isalpha() for c in w)]
    word_count  = len(alpha_words)

    if word_count == 0:
        return "paragraph"

    if word_count == 1:
        return "single_word"

    # 2-4 words: decide if it's a phrase/name or start of a sentence
    if word_count <= 4:
        # Looks like a full sentence if it contains common sentence words
        sentence_starters = {"the","a","an","i","we","they","he","she","it",
                              "this","that","dear","hello","my","our","your",
                              "to","in","on","at","and","but","or","so",
                              "please","thank","thanks","hi","hey"}
        lowercase_words = [w.lower() for w in alpha_words]

        # Multi-line text → paragraph
        line_count = len([l for l in raw_text.splitlines() if l.strip()])
        if line_count > 2:
            return "paragraph"

        # Has typical sentence starter words → paragraph
        if any(w in sentence_starters for w in lowercase_words[:2]):
            return "paragraph"

        # Contains punctuation suggesting a sentence
        if any(c in raw_text for c in ".?!,"):
            # Only if it's clearly a sentence-ending punctuation after multiple words
            if raw_text.strip()[-1] in ".?!" and word_count >= 3:
                return "paragraph"

        # Otherwise treat as searchable phrase
        return "short_phrase"

    # 5+ words = paragraph
    return "paragraph"


# ═══════════════════════════════════════════════════════════════════════════════
# STAGE 5 — TEXT CORRECTION
# ═══════════════════════════════════════════════════════════════════════════════

def _rule_based_clean(text: str) -> str:
    """
    Conservative clean — preserves ALL lines, only removes truly garbage ones.
    """
    lines   = text.splitlines()
    cleaned = []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        # Only skip very short lines with no alphabetic content
        if len(line) < 2:
            continue
        alpha_ratio = sum(1 for c in line if c.isalpha()) / max(len(line), 1)
        # Lowered threshold: keep lines with at least 15% alpha (was 20%)
        if alpha_ratio < 0.15 and len(line) > 5:
            continue
        line = re.sub(r'(\w)-\s*\n?\s*(\w)', r'\1\2', line)
        line = re.sub(r'([^a-zA-Z0-9\s.,!?;:\'"()\-])\1{2,}', '', line)
        line = re.sub(r' {2,}', ' ', line).strip()
        if line:
            cleaned.append(line)
    return '\n'.join(cleaned) if cleaned else text.strip()


def _llm_clean(raw_text: str) -> str:
    """
    Use best available Ollama text model to reconstruct paragraph text from
    garbled OCR. Uses a strong reconstructive prompt for heavily corrupted handwriting.
    """
    if not _ollama_alive():
        return ""
    if not _ollama_text_model:
        _detect_ollama_models()
    if not _ollama_text_model:
        log.warning("No Ollama text model found for clean_text")
        return ""
    try:
        log.info(f"LLM clean using: {_ollama_text_model}")
        resp = requests.post(f"{OLLAMA}/api/generate", json={
            "model":  _ollama_text_model,
            "prompt": (
                "You are an expert at reconstructing text from heavily garbled OCR output.\n"
                "The text below came from an OCR engine that struggled with old handwriting.\n"
                "Many words are broken, misspelled, or replaced with symbols/numbers.\n\n"
                "YOUR TASK:\n"
                "1. Reconstruct the most likely original English text, line by line\n"
                "2. Fix OCR errors: 'tbe'→'the', 'l'→'I', '0'→'o', '1'→'l', '&'→'and', etc.\n"
                "3. If a word is unrecognisable, make your best guess based on context\n"
                "4. Preserve the original line structure (same number of lines)\n"
                "5. Do NOT add commentary, headings, or explanations\n"
                "6. Do NOT summarise — reconstruct every line\n"
                "7. Return ONLY the reconstructed text, nothing else\n\n"
                "GARBLED OCR TEXT:\n"
                f"{raw_text}\n\n"
                "RECONSTRUCTED TEXT:"
            ),
            "stream":  False,
            "options": {"temperature": 0.1, "num_predict": 2048}
        }, timeout=120)
        resp.raise_for_status()
        result = _safe_str(resp.json().get("response", ""))

        if not result or len(result) < 5:
            return ""

        # Reject LLM refusals
        result_lower = result.lower()
        REFUSALS = ("i'm sorry", "i am sorry", "i can't", "i cannot",
                    "i'm unable", "not possible", "i apologize",
                    "as an ai", "as a language model", "please provide",
                    "the image", "i'd be happy to help")
        if any(r in result_lower for r in REFUSALS):
            log.warning("LLM clean returned a refusal — using rule-based fallback")
            return ""

        # Strip preamble like "RECONSTRUCTED TEXT:" if LLM echoes it
        for prefix in ("reconstructed text:", "here is the reconstructed", "here's the"):
            if result_lower.startswith(prefix):
                result = result[len(prefix):].strip()
                break

        raw_lines    = len([l for l in raw_text.splitlines() if l.strip()])
        result_lines = len([l for l in result.splitlines() if l.strip()])

        # Only reject collapse if input had reasonably unique lines (not hallucinated)
        # Cap effective raw_lines at 30 to avoid penalising dedup'd garbage input
        effective_raw = min(raw_lines, 30)
        if effective_raw > 3 and result_lines < max(1, effective_raw // 5):
            log.warning(f"LLM collapsed too much: {raw_lines}→{result_lines} lines — rejecting")
            return ""

        if result and len(result) > 5:
            log.info(f"LLM reconstructed: {len(raw_text)} → {len(result)} chars")
            return result
    except Exception as e:
        log.warning(f"LLM clean ({_ollama_text_model}): {e}")
    return ""


def clean_text(raw_text: str) -> str:
    """
    Clean paragraph OCR output.
    Tries LLM first (best quality), falls back to rule-based.
    """
    if not raw_text.strip():
        return raw_text

    # For short texts, LLM is overkill — just rule-based
    if len(raw_text.split()) < 5:
        return _rule_based_clean(raw_text)

    cleaned = _llm_clean(raw_text)
    if cleaned and _is_good(cleaned):
        log.info(f"LLM clean: {len(raw_text)} → {len(cleaned)} chars")
        return cleaned
    log.info("Rule-based clean fallback")
    return _rule_based_clean(raw_text)


# ═══════════════════════════════════════════════════════════════════════════════
# STAGE 6 — WORD/PHRASE CLEANUP VIA LLM
# ═══════════════════════════════════════════════════════════════════════════════

def clean_word_phrase(raw_text: str, content_type: str) -> dict:
    """
    For single_word or short_phrase:
    Ask LLM to extract the clean word/phrase and fix OCR errors.
    Returns {word, cleaned_text, confidence}
    """
    alpha_words = [w.strip(".,!?;:\"'()-") for w in raw_text.split()
                   if any(c.isalpha() for c in w)]
    fallback_word = " ".join(alpha_words) if alpha_words else raw_text.strip()

    if not _ollama_alive() or not _ollama_text_model:
        return {"word": fallback_word, "cleaned_text": fallback_word, "confidence": 65}

    try:
        resp = requests.post(f"{OLLAMA}/api/generate", json={
            "model":  _ollama_text_model,
            "prompt": (
                f"OCR detected this text from an image: {repr(raw_text)}\n\n"
                f"This is a {'single word' if content_type == 'single_word' else 'short phrase (2-4 words)'}.\n"
                "Fix any OCR errors (e.g. '0'→'o', '1'→'l', joined letters).\n"
                "CRITICAL RULE: preserve the EXACT capitalisation pattern of the original input.\n"
                "  - If input is ALL CAPS → output ALL CAPS\n"
                "  - If input is Title Case → output Title Case\n"
                "  - If input is lowercase → output lowercase\n"
                "  - If input is mixed (e.g. gAurav) → output that exact mixed casing\n\n"
                "Return ONLY valid JSON, nothing else:\n"
                '{"word":"<corrected word keeping original casing>","cleaned_text":"<same>","confidence":90}\n\n'
                "Examples (notice casing is preserved, only typos fixed):\n"
                "  Input 'APPIE' → {\"word\":\"APPLE\",\"cleaned_text\":\"APPLE\",\"confidence\":95}\n"
                "  Input 'Gaurav' → {\"word\":\"Gaurav\",\"cleaned_text\":\"Gaurav\",\"confidence\":95}\n"
                "  Input 'gAurav' → {\"word\":\"gAurav\",\"cleaned_text\":\"gAurav\",\"confidence\":95}\n"
                "  Input 'shah rukh khan' → {\"word\":\"Shah Rukh Khan\",\"cleaned_text\":\"Shah Rukh Khan\",\"confidence\":95}\n"
                "  Input 'Shah Rukh Khon' → {\"word\":\"Shah Rukh Khan\",\"cleaned_text\":\"Shah Rukh Khan\",\"confidence\":95}"
            ),
            "stream":  False,
            "options": {"temperature": 0.0, "num_predict": 120}
        }, timeout=30)
        resp.raise_for_status()
        m = re.search(r'\{[^{}]*\}', resp.json().get("response", ""), re.DOTALL)
        if m:
            d = json.loads(m.group())
            return {
                "word":         _safe_str(d.get("word", fallback_word)),
                "cleaned_text": _safe_str(d.get("cleaned_text", fallback_word)),
                "confidence":   int(d.get("confidence", 85)),
            }
    except Exception as e:
        log.warning(f"Word/phrase clean failed: {e}")

    return {"word": fallback_word, "cleaned_text": fallback_word, "confidence": 65}


# ═══════════════════════════════════════════════════════════════════════════════
# STAGE 7 — IMAGE GENERATION (word + short_phrase support)
# ═══════════════════════════════════════════════════════════════════════════════

def _pil_to_b64(img: Image.Image) -> str:
    buf = io.BytesIO(); img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()

def _font(size: int):
    for fp in ["C:/Windows/Fonts/arialbd.ttf", "C:/Windows/Fonts/calibrib.ttf",
               "C:/Windows/Fonts/verdanab.ttf", "C:/Windows/Fonts/trebucbd.ttf",
               "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"]:
        try: return ImageFont.truetype(fp, size)
        except: pass
    return ImageFont.load_default()

def _unsplash(word: str) -> str | None:
    """Fetch real image from Unsplash. Works for multi-word phrases too."""
    queries = [
        word.lower(),
        f"{word.lower()} photo",
        f"{word.lower()} real",
    ]
    for q in queries:
        try:
            r = requests.get(
                f"https://source.unsplash.com/512x512/?{requests.utils.quote(q)}",
                timeout=10, allow_redirects=True)
            if r.status_code == 200 and len(r.content) > 5000:
                return _pil_to_b64(Image.open(io.BytesIO(r.content)).convert("RGB").resize((512,512)))
        except: pass
    return None

def _sd_generate(word: str) -> str | None:
    """Stable Diffusion for any word or phrase."""
    try:
        with _sd_lock:
            pipe = _sd_pipe
        if not pipe: return None
        prompt = f"professional photo of {word.lower()}, high quality, sharp focus, white background"
        neg    = "blurry, text, cartoon, low quality, distorted"
        with torch.autocast(DEVICE):
            img = pipe(prompt, negative_prompt=neg,
                       num_inference_steps=20, guidance_scale=7.5,
                       width=512, height=512).images[0]
        return _pil_to_b64(img)
    except Exception as e:
        log.error(f"SD: {e}"); return None

def _pil_obj(word: str) -> str:
    """Fallback: colorful PIL card with word."""
    pal = ["#FF6B6B","#4ECDC4","#45B7D1","#96CEB4","#FFEAA7","#DDA0DD",
           "#98D8C8","#F7DC6F","#BB8FCE","#85C1E9","#82E0AA","#F8C471"]
    hx  = pal[(ord(word[0].upper())-ord('A')) % len(pal)].lstrip("#")
    bg  = tuple(int(hx[i:i+2],16) for i in (0,2,4))
    drk = tuple(max(0,c-55) for c in bg)
    img = Image.new("RGB",(512,512),bg); draw = ImageDraw.Draw(img)
    draw.rectangle([8,8,504,504], outline=drk, width=5)

    words_in_phrase = word.split()
    if len(words_in_phrase) == 1:
        fb = _font(180); fw = _font(60)
        l = words_in_phrase[0][0]
        bb = draw.textbbox((0,0), l, font=fb)
        draw.text(((512-(bb[2]-bb[0]))//2, 65), l, font=fb, fill=drk)
        bb2 = draw.textbbox((0,0), word, font=fw)
        draw.text(((512-(bb2[2]-bb2[0]))//2, 315), word, font=fw, fill=(20,20,20))
    else:
        fw = _font(max(40, 70 - len(word) * 2))
        y  = 512 // 2 - (len(words_in_phrase) * 60) // 2
        for w in words_in_phrase:
            bb = draw.textbbox((0,0), w, font=fw)
            draw.text(((512-(bb[2]-bb[0]))//2, y), w, font=fw, fill=(20,20,20))
            y += 65

    return _pil_to_b64(img)

def _text_img(word: str) -> str:
    """Typography image — scales font for phrases."""
    word_up = word  # preserve original casing
    if len(word_up) <= 6:
        fsize = 110
    elif len(word_up) <= 12:
        fsize = 80
    elif len(word_up) <= 20:
        fsize = 55
    else:
        fsize = 38

    img  = Image.new("RGB", (700, 220), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    f    = _font(fsize)
    bb   = draw.textbbox((0,0), word_up, font=f)
    tw   = bb[2] - bb[0]
    th   = bb[3] - bb[1]

    if tw > 680:
        words = word_up.split()
        mid   = len(words) // 2
        line1 = " ".join(words[:mid])
        line2 = " ".join(words[mid:])
        img   = Image.new("RGB", (700, 300), (255, 255, 255))
        draw  = ImageDraw.Draw(img)
        f2    = _font(fsize - 10)
        for i, line in enumerate([line1, line2]):
            bb2 = draw.textbbox((0,0), line, font=f2)
            x   = (700 - (bb2[2]-bb2[0])) // 2
            y   = 60 + i * (fsize + 15)
            draw.text((x+3, y+3), line, font=f2, fill=(185,185,185))
            draw.text((x,   y),   line, font=f2, fill=(10,10,10))
        return _pil_to_b64(img)

    x, y = (700 - tw) // 2, (220 - th) // 2 - 5
    draw.text((x+4, y+4), word_up, font=f, fill=(185,185,185))
    draw.text((x,   y),   word_up, font=f, fill=(10,10,10))
    return _pil_to_b64(img)

def generate_images(word: str) -> tuple:
    """
    Generate object image + typography image for a word or short phrase.
    Returns (object_b64, typography_b64, source_name)
    """
    _ensure_sd()
    txt = _text_img(word)

    # Try Unsplash first (real photo, works for phrases too)
    obj = _unsplash(word)
    if obj:
        return obj, txt, "unsplash"

    # Try SD if ready
    if sd_ready():
        obj = _sd_generate(word)
        if obj:
            return obj, txt, "stable_diffusion"

    # PIL fallback
    return _pil_obj(word), txt, "pil"


# ═══════════════════════════════════════════════════════════════════════════════
# LAYOUT DETECTION (OpenCV-based, Docling optional)
# ═══════════════════════════════════════════════════════════════════════════════

def _cv_regions(gray: np.ndarray) -> list:
    _, bin_img = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    h_proj     = np.sum(bin_img, axis=1)
    threshold  = np.max(h_proj) * 0.02
    H, W       = gray.shape
    in_region, start = False, 0
    raw_regions = []
    for i, v in enumerate(h_proj):
        if not in_region and v > threshold:
            in_region, start = True, i
        elif in_region and v <= threshold:
            in_region = False
            if i - start > 6:
                raw_regions.append([start, i])
    if in_region:
        raw_regions.append([start, H])
    merged = []
    for r in raw_regions:
        if merged and r[0] - merged[-1][1] < 20:
            merged[-1][1] = r[1]
        else:
            merged.append(r[:])
    regions = []
    for y1, y2 in merged:
        pad  = 8
        y1c  = max(0, y1 - pad); y2c = min(H, y2 + pad)
        crop = gray[y1c:y2c, 0:W]
        if crop.size > 0:
            regions.append({"y1": y1c, "y2": y2c, "x1": 0, "x2": W, "crop": crop})
    return regions if regions else [{"y1": 0, "y2": H, "x1": 0, "x2": W, "crop": gray}]


def detect_layout_regions(gray: np.ndarray, image_bytes: bytes = None) -> list:
    """Try Docling first, fall back to OpenCV projection."""
    if image_bytes is not None:
        try:
            from docling.document_converter import DocumentConverter
            import tempfile, os
            from PIL import Image as PILImage
            with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
                tmp_path = f.name
                PILImage.fromarray(gray).save(tmp_path)
            try:
                converter = DocumentConverter()
                result    = converter.convert(tmp_path)
                doc       = result.document
                H, W = gray.shape
                regions = []
                items = doc.body.children if hasattr(doc, 'body') and doc.body else []
                for item in items:
                    try:
                        bbox = item.prov[0].bbox if item.prov else None
                        if bbox is None:
                            continue
                        page_w = doc.pages[0].size.width  if doc.pages else W
                        page_h = doc.pages[0].size.height if doc.pages else H
                        sx, sy = W / page_w, H / page_h
                        x1 = max(0, int(bbox.l * sx)); y1 = max(0, int(bbox.t * sy))
                        x2 = min(W, int(bbox.r * sx)); y2 = min(H, int(bbox.b * sy))
                        if x2 - x1 < 10 or y2 - y1 < 6:
                            continue
                        crop = gray[y1:y2, x1:x2]
                        if crop.size > 0:
                            regions.append({"y1":y1,"y2":y2,"x1":x1,"x2":x2,"crop":crop})
                    except Exception:
                        continue
                if regions:
                    regions.sort(key=lambda r: r["y1"])
                    log.info(f"Docling: {len(regions)} regions")
                    return regions
            finally:
                os.unlink(tmp_path)
        except ImportError:
            pass
        except Exception as e:
            log.warning(f"Docling failed: {e}")

    log.info("Using OpenCV projection fallback for layout")
    return _cv_regions(gray)


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN PIPELINE ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════════════

def run(image_bytes: bytes) -> dict:
    """
    Full pipeline. Returns one of:
      {type:"single_word",  text, word, object_image, text_image, image_source}
      {type:"short_phrase", text, word, object_image, text_image, image_source}
      {type:"paragraph",    text, raw_ocr}
      {type:"mixed",        content:[...], text, raw_ocr}
    """
    t0 = time.time()

    # ── 1. Preprocess ─────────────────────────────────────────────────────────
    gray, bgr = preprocess(image_bytes)
    log.info(f"Preprocessed: {gray.shape[1]}x{gray.shape[0]}")

    # ── 2. OCR — Ollama Vision PRIMARY ────────────────────────────────────────
    raw_text = ""

    if _ollama_alive():
        raw_text = _safe_str(_ollama_vision_ocr(image_bytes))
        log.info(f"Ollama vision: {len(raw_text)} chars")

    # Fallback: EasyOCR (better for paragraphs than TrOCR)
    if not raw_text or sum(1 for c in raw_text if c.isalpha()) < 2:
        log.info("Ollama returned nothing — falling back to EasyOCR")
        raw_text = _safe_str(_easyocr_region(gray))

    # Fallback: TrOCR
    if not raw_text or sum(1 for c in raw_text if c.isalpha()) < 2:
        log.info("EasyOCR failed — trying TrOCR")
        raw_text = _safe_str(_trocr_on_region(gray))

    # Last resort: Tesseract
    if not raw_text or sum(1 for c in raw_text if c.isalpha()) < 2:
        log.info("TrOCR failed — Tesseract last resort")
        raw_text = _safe_str(_tesseract_on_region(gray))

    if not raw_text.strip():
        return {
            "type": "error", "text": "No text could be detected in this image.",
            "object_image": None, "text_image": None,
            "word": None, "image_source": None, "sd_used": False, "raw_ocr": ""
        }

    log.info(f"Raw OCR ({len(raw_text)} chars): {repr(raw_text[:120])}")

    # ── 3. Classify content type ──────────────────────────────────────────────
    content_type = classify_content(raw_text)
    log.info(f"Content type: {content_type}")

    # ── 4a. Word or short phrase → generate images ────────────────────────────
    if content_type in ("single_word", "short_phrase"):
        phrase_info = clean_word_phrase(raw_text, content_type)
        word        = phrase_info["word"]
        obj, txt, src = generate_images(word)
        log.info(f"Done {round(time.time()-t0,2)}s | {content_type} | word={word}")
        return {
            "type":         content_type,
            "text":         phrase_info["cleaned_text"],
            "raw_ocr":      raw_text,
            "word":         word,
            "object_image": obj,
            "text_image":   txt,
            "image_source": src,
            "sd_used":      sd_ready() and src == "stable_diffusion",
            "confidence":   phrase_info["confidence"],
            "elapsed":      round(time.time()-t0, 2)
        }

    # ── 4b. Math / mixed content ──────────────────────────────────────────────
    if content_type == "mixed":
        content_blocks = []
        math_lines  = []
        text_lines  = []
        for line in raw_text.splitlines():
            if detect_math(line):
                math_lines.append(line)
            elif line.strip():
                text_lines.append(line)

        if text_lines:
            cleaned_text = clean_text("\n".join(text_lines))
            content_blocks.append({"type": "text", "value": cleaned_text})

        for mline in math_lines:
            latex = ""
            regions = detect_layout_regions(gray)
            for region in regions:
                latex = _pix2tex_on_region(region["crop"])
                if latex:
                    break
            content_blocks.append({"type": "math", "value": latex if latex else mline})

        full_text = "\n".join(b["value"] for b in content_blocks)
        log.info(f"Done {round(time.time()-t0,2)}s | mixed | blocks={len(content_blocks)}")
        return {
            "type":    "mixed",
            "content": content_blocks,
            "text":    full_text,
            "raw_ocr": raw_text,
            "confidence": 80,
            "object_image": None, "text_image": None,
            "word": None, "image_source": None, "sd_used": False,
            "elapsed": round(time.time()-t0, 2)
        }

    # ── 4c. Paragraph ─────────────────────────────────────────────────────────
    cleaned = clean_text(raw_text)
    log.info(f"Done {round(time.time()-t0,2)}s | paragraph | {len(cleaned)} chars")
    return {
        "type":       "paragraph",
        "text":       cleaned,
        "raw_ocr":    raw_text,
        "confidence": 75,
        "object_image": None, "text_image": None,
        "word": None, "image_source": None, "sd_used": False,
        "elapsed": round(time.time()-t0, 2)
    }