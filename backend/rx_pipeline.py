"""
rx_pipeline.py — Doctor Prescription Reader + Paragraph Image Generator
Team: Gaurav · Kshitij · Ansh · Ayush · Mrunali

TWO NEW CAPABILITIES:
  1. RX MODE   — reads doctor handwriting, extracts medicines, dosage, instructions
  2. PARA-IMG  — for paragraph OCR results, generates a thematic image matching the content

This file is imported by app.py alongside pipeline.py.
It reuses Ollama models already detected by pipeline.py (_ollama_text_model, etc.)
"""

import io, base64, json, logging, re, requests
import pipeline as pl
from PIL import Image

log = logging.getLogger(__name__)
OLLAMA = pl.OLLAMA


# ═══════════════════════════════════════════════════════════════════════════════
# PART 1 — DOCTOR PRESCRIPTION READER
# ═══════════════════════════════════════════════════════════════════════════════

# Common medicine name corrections (OCR confuses these often)
MEDICINE_ALIASES = {
    "amox": "Amoxicillin",   "amoxicil": "Amoxicillin",
    "paracet": "Paracetamol", "pcm": "Paracetamol", "crocin": "Paracetamol",
    "ibuprof": "Ibuprofen",   "brufen": "Ibuprofen",
    "metform": "Metformin",   "glucoph": "Metformin",
    "atorv": "Atorvastatin",  "lipitor": "Atorvastatin",
    "cetiriz": "Cetirizine",  "zyrtec": "Cetirizine",
    "omepraz": "Omeprazole",  "prilosec": "Omeprazole",
    "azithro": "Azithromycin","zithro": "Azithromycin",
    "pantopraz": "Pantoprazole",
    "levocet": "Levocetirizine",
    "montek": "Montelukast",  "singulair": "Montelukast",
    "dolo": "Paracetamol",    "calpol": "Paracetamol",
}

# Dosage patterns
DOSAGE_RE = re.compile(
    r'(\d+\.?\d*)\s*(mg|mcg|ml|g|iu|units?|tab(?:let)?s?|cap(?:sule)?s?|'
    r'drop|syrup|inj|injection|cream|gel|oint(?:ment)?)',
    re.IGNORECASE
)
FREQ_RE = re.compile(
    r'\b(od|bd|tds|qds|sos|prn|once|twice|thrice|'
    r'1[-\s]?0[-\s]?0|1[-\s]?1[-\s]?0|1[-\s]?0[-\s]?1|1[-\s]?1[-\s]?1|'
    r'0[-\s]?0[-\s]?1|0[-\s]?1[-\s]?0|'
    r'daily|bid|tid|qid|every\s+\d+\s+hours?|'
    r'morning|evening|night|afternoon|bedtime|'
    r'before\s+(?:food|meal)|after\s+(?:food|meal)|with\s+food)\b',
    re.IGNORECASE
)
DURATION_RE = re.compile(
    r'\b(\d+)\s*(days?|weeks?|months?|d|w|m)\b',
    re.IGNORECASE
)


# Keywords that strongly indicate a prescription
RX_KEYWORDS = [
    # Medicine/dose indicators
    "tablet", "tab.", "tab ", "capsule", "cap.", "syrup", "syp.", "injection",
    "ointment", "solution", "cream", "drops", "inhaler", "patch",
    "mg", "mcg", "ml", "iu",
    # Frequency abbreviations
    "od", "bd", "tds", "qds", "sos", "prn", "bid", "tid",
    "1-0-1", "1-1-1", "1-0-0", "0-0-1", "0-1-0", "1-1-0",
    "once daily", "twice daily", "thrice daily",
    "morning", "night", "bedtime", "after food", "before food",
    # Prescription header keywords
    "rx", "℞", "prescription", "prescribed", "dr.", "dr ",
    "patient", "diagnosis", "allergy", "known allergy",
    "cont. rx", "cont rx", "continue rx",
    # Duration
    "days", "weeks", "months",
    # Common medicine name fragments
    "prolox", "groompecia", "minoxidil", "finasteride",
    "amoxicillin", "metformin", "atorvastatin", "omeprazole",
    "paracetamol", "ibuprofen", "cetirizine", "azithromycin",
]

def is_rx_text(ocr_text: str) -> bool:
    """
    Keyword-based prescription detection from OCR text.
    Works even when Ollama Vision is offline.
    """
    text_lower = ocr_text.lower()
    hits = sum(1 for kw in RX_KEYWORDS if kw in text_lower)
    # Also check for dosage patterns
    has_dosage = bool(DOSAGE_RE.search(ocr_text))
    has_freq   = bool(FREQ_RE.search(ocr_text))
    # 2+ keyword hits OR (dosage + frequency) = prescription
    return hits >= 2 or (has_dosage and has_freq)


def is_rx_image(image_bytes: bytes, ocr_text: str = "") -> bool:
    """
    Detect if image is a prescription.
    Strategy:
      1. Fast keyword scan on already-extracted OCR text (no API call needed)
      2. Fallback: ask Ollama Vision if OCR text is ambiguous
    """
    # Fast path: keyword detection on OCR text
    if ocr_text and is_rx_text(ocr_text):
        log.info("RX detected via keyword scan")
        return True

    # Slower path: ask vision model
    if not pl._ollama_alive():
        return False
    if not pl._ollama_vision_model:
        pl._detect_ollama_models()
    if not pl._ollama_vision_model:
        return False

    try:
        b64 = base64.b64encode(image_bytes).decode()
        resp = requests.post(f"{OLLAMA}/api/generate", json={
            "model":  pl._ollama_vision_model,
            "prompt": (
                "Look at this image. Is it a doctor's prescription or medical document "
                "containing medicine names, dosages, or medical instructions? "
                "Answer with only YES or NO."
            ),
            "images":  [b64],
            "stream":  False,
            "options": {"temperature": 0.0, "num_predict": 10}
        }, timeout=30)
        resp.raise_for_status()
        answer = pl._safe_str(resp.json().get("response", "")).upper().strip()
        result = answer.startswith("YES")
        log.info(f"RX vision check: {answer} → {result}")
        return result
    except Exception as e:
        log.warning(f"RX vision check failed: {e}")
        return False


def extract_rx_with_llm(ocr_text: str) -> dict:
    """
    Use LLM to parse prescription text and extract structured medicine info.
    Returns dict with patient info, medicines list, instructions, etc.
    """
    if not pl._ollama_alive() or not pl._ollama_text_model:
        return _extract_rx_rule_based(ocr_text)

    prompt = (
        "You are a strict prescription OCR parser. The text was extracted from a handwritten "
        "doctor's prescription using OCR — some words may be garbled but the medicine names ARE "
        "present in the text, just possibly misspelled.\n\n"
        "CRITICAL RULES:\n"
        "1. USE ONLY medicine names that appear in the OCR text — do NOT invent or guess common medicines\n"
        "2. If OCR says 'JimHair' or 'Jimhair-m' — keep it as JimHair-M (brand name, not generic)\n"
        "3. If OCR says 'Prolox' — keep it as Prolox (brand name)\n"
        "4. If OCR says 'MiniCHEK' or 'Minichek' — keep it as MiniChek (brand name)\n"
        "5. If OCR says 'AnaSure' or 'Anasure' — keep it as AnaSure (brand name)\n"
        "6. If OCR says 'Dutastride' or 'Dutasteride' or 'Dutaster' — use Dutasteride\n"
        "7. Tab = tablet, Syp = syrup, Sol/Solution = solution, Cap = capsule\n"
        "8. 1-0-0 = morning only, 0-0-1 = night only, 1-0-1 = morning+night, 1-1-1 = 3x daily\n"
        "9. Circled numbers like (1ml) or (1) mean the dose quantity\n"
        "10. NEVER substitute an OCR brand name with a generic name (e.g. do NOT replace JimHair with Finasteride)\n\n"
        "Extract ALL medicines from the OCR text and return ONLY valid JSON:\n"
        "{\n"
        '  "patient": "name if visible or null",\n'
        '  "doctor": "name if visible or null",\n'
        '  "date": "date if visible or null",\n'
        '  "diagnosis": "if mentioned or null",\n'
        '  "medicines": [\n'
        '    {\n'
        '      "name": "EXACT brand/medicine name from OCR text",\n'
        '      "dosage": "e.g. 500mg, 5%, 0.5mg, or null",\n'
        '      "frequency": "e.g. 1-0-0, 0-0-1, once daily, or null",\n'
        '      "duration": "e.g. 20 days, 6-12 months, or null",\n'
        '      "instructions": "e.g. after food, Mon/Thu only, or null",\n'
        '      "form": "tablet/solution/cream/drops etc or null"\n'
        '    }\n'
        '  ],\n'
        '  "general_instructions": "any general advice or null",\n'
        '  "confidence": 75\n'
        "}\n\n"
        f"OCR TEXT FROM PRESCRIPTION:\n{ocr_text}\n\n"
        "JSON (use ONLY medicine names found in the OCR text above):"
    )

    try:
        resp = requests.post(f"{OLLAMA}/api/generate", json={
            "model":  pl._ollama_text_model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0.05, "num_predict": 1500}
        }, timeout=90)
        resp.raise_for_status()
        raw = pl._safe_str(resp.json().get("response", ""))

        # Strip markdown fences if present
        raw = re.sub(r'```(?:json)?', '', raw).strip()

        # Extract JSON object
        m = re.search(r'\{.*\}', raw, re.DOTALL)
        if m:
            data = json.loads(m.group())
            # Validate structure
            if "medicines" not in data:
                data["medicines"] = []
            # Clean up medicines
            for med in data["medicines"]:
                # Apply alias corrections if LLM missed them
                name = med.get("name", "")
                for alias, correct in MEDICINE_ALIASES.items():
                    if alias.lower() in name.lower() and correct.lower() not in name.lower():
                        med["name"] = correct
                        break
            data["_source"] = "llm"
            return data

    except json.JSONDecodeError as e:
        log.warning(f"RX LLM JSON parse failed: {e}")
    except Exception as e:
        log.warning(f"RX LLM extraction failed: {e}")

    # Fallback to rule-based
    result = _extract_rx_rule_based(ocr_text)
    result["_source"] = "rule_based"
    return result


def _extract_rx_rule_based(text: str) -> dict:
    """
    Rule-based extraction when LLM isn't available.
    Finds medicine-like words, dosages, and frequencies.
    """
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    medicines = []

    for line in lines:
        # Skip header-like lines
        if any(k in line.lower() for k in ["name:", "age:", "date:", "dr.", "rx", "℞", "patient"]):
            continue

        dosage_match   = DOSAGE_RE.search(line)
        freq_match     = FREQ_RE.search(line)
        duration_match = DURATION_RE.search(line)

        # A line with any medicine indicator counts
        if dosage_match or freq_match:
            # Try to extract medicine name (words before dosage)
            name_part = line
            if dosage_match:
                name_part = line[:dosage_match.start()].strip()
            # Clean up name
            name_part = re.sub(r'^(tab\.?|cap\.?|syp\.?|inj\.?|oint\.?)\s*', '', name_part, flags=re.IGNORECASE).strip()
            name_part = re.sub(r'[^a-zA-Z0-9\s\-]', '', name_part).strip()

            if len(name_part) < 2:
                name_part = "Unknown medicine"

            # Apply alias correction
            for alias, correct in MEDICINE_ALIASES.items():
                if alias.lower() in name_part.lower():
                    name_part = correct
                    break

            med = {
                "name":         name_part.title(),
                "dosage":       dosage_match.group() if dosage_match else None,
                "frequency":    freq_match.group() if freq_match else None,
                "duration":     duration_match.group() if duration_match else None,
                "instructions": None,
                "form":         None,
            }
            medicines.append(med)

    return {
        "patient":              None,
        "doctor":               None,
        "date":                 None,
        "diagnosis":            None,
        "medicines":            medicines,
        "general_instructions": None,
        "confidence":           50,
        "_source":              "rule_based",
    }


def process_prescription(image_bytes: bytes, gray, raw_ocr: str) -> dict:
    """
    Full prescription processing pipeline — VISION FIRST approach.
    Sends image directly to vision model for medicine extraction,
    only falls back to text-based parsing if vision unavailable.
    """
    log.info("Processing as prescription/RX — vision-first")

    rx_data = None

    # ── Step 1: Vision-direct extraction (best accuracy for handwriting) ──────
    # Send image directly to vision model and ask it to extract medicines as JSON
    if pl._ollama_alive() and pl._ollama_vision_model:
        rx_data = _rx_vision_extract_direct(image_bytes)
        if rx_data and rx_data.get("medicines"):
            log.info(f"Vision-direct extraction: {len(rx_data['medicines'])} medicines")

    # ── Step 2: Fallback — OCR text → LLM parsing ────────────────────────────
    if not rx_data or not rx_data.get("medicines"):
        log.info("Vision-direct failed, falling back to OCR+LLM")
        # Always get fresh vision OCR for prescriptions — generic OCR garbles medicine names
        vision_ocr = _rx_vision_ocr(image_bytes)
        ocr_text   = vision_ocr if vision_ocr and len([c for c in vision_ocr if c.isalpha()]) > 15 else raw_ocr
        if not ocr_text:
            return {
                "type":"prescription","error":"Could not read prescription",
                "medicines":[],"raw_ocr":raw_ocr,"confidence":0,
            }
        rx_data = extract_rx_with_llm(ocr_text)

    rx_data["raw_ocr"]        = raw_ocr
    rx_data["type"]           = "prescription"
    rx_data["formatted_text"] = _format_rx(rx_data)
    return rx_data


def _rx_vision_extract_direct(image_bytes: bytes):
    """
    Send prescription image directly to vision model for structured JSON extraction.
    Most accurate — model reads the image itself, not garbled OCR text.
    """
    if not pl._ollama_vision_model:
        return None
    try:
        from PIL import ImageEnhance
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        w, h = img.size
        if max(w, h) < 1000:
            scale = 1400 / max(w, h)
            img = img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
        img = ImageEnhance.Contrast(img).enhance(1.6)
        img = ImageEnhance.Sharpness(img).enhance(1.8)
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode()

        json_template = (
            '{"patient":null,"doctor":null,"date":null,"diagnosis":null,"confidence":80,'
            '"medicines":[{"name":"EXACT name","dosage":"500mg","frequency":"1-0-0",'
            '"duration":"20 days","instructions":"after food","form":"tablet"}],'
            '"general_instructions":null}'
        )

        prompt = "\n".join([
            "This is a doctors handwritten prescription.",
            "Extract ALL medicines exactly as written. Return ONLY valid JSON.",
            "",
            "Template: " + json_template,
            "",
            "CRITICAL RULES:",
            "- Copy medicine names EXACTLY as written (JimHair-M, Prolox-5%, MiniChek, Dutasteride, AnaSure)",
            "- DO NOT replace brand names with generic names",
            "- Tab/Tab. = tablet, Sol/Solution = solution, Cap = capsule",
            "- 1-0-0 = morning only, 0-0-1 = night only, 1-0-1 = morning+night",
            "- If medicines are in a box/bracket, list each separately",
            "- Confidence = 0-100 based on handwriting clarity",
            "- Return ONLY the JSON object, no other text",
        ])

        resp = requests.post(f"{OLLAMA}/api/generate", json={
            "model":   pl._ollama_vision_model,
            "prompt":  prompt,
            "images":  [b64],
            "stream":  False,
            "options": {"temperature": 0.05, "num_predict": 1500},
        }, timeout=180)
        resp.raise_for_status()
        raw = pl._safe_str(resp.json().get("response", ""))
        raw = re.sub(r"```(?:json)?", "", raw).strip()

        # Reject refusals
        refusals = ("i'm sorry", "i cannot", "i can't", "as an ai", "i am unable")
        if any(r in raw.lower() for r in refusals):
            log.warning("Vision direct: model refused")
            return None

        m = re.search(r"\{.*\}", raw, re.DOTALL)
        if m:
            data = json.loads(m.group())
            data["_source"] = "vision_direct"
            log.info(f"Vision direct: {len(data.get('medicines', []))} medicines")
            return data
    except Exception as e:
        log.warning(f"Vision-direct extraction failed: {e}")
    return None


def _rx_vision_ocr(image_bytes: bytes) -> str:
    """Vision OCR with a prescription-specific prompt — returns raw text."""
    if not pl._ollama_vision_model:
        return ""
    try:
        from PIL import ImageEnhance
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        img = ImageEnhance.Contrast(img).enhance(1.8)
        img = ImageEnhance.Sharpness(img).enhance(2.0)
        buf = io.BytesIO(); img.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode()

        resp = requests.post(f"{OLLAMA}/api/generate", json={
            "model":  pl._ollama_vision_model,
            "prompt": (
                "This is a doctor's handwritten prescription. "
                "Transcribe EVERY word EXACTLY as written — preserve brand names and abbreviations. "
                "Do NOT replace brand names with generic names. Write what you SEE. "
                "Output ONLY the transcribed text line by line."
            ),
            "images":  [b64],
            "stream":  False,
            "options": {"temperature": 0.0, "num_predict": 1024}
        }, timeout=120)
        resp.raise_for_status()
        return pl._safe_str(resp.json().get("response",""))
    except Exception as e:
        log.warning(f"RX vision OCR: {e}")
        return ""


def _format_rx(rx_data: dict) -> str:
    """Format extracted prescription data into readable text."""
    lines = ["━━━ PRESCRIPTION ━━━\n"]

    if rx_data.get("patient"):
        lines.append(f"Patient  : {rx_data['patient']}")
    if rx_data.get("doctor"):
        lines.append(f"Doctor   : {rx_data['doctor']}")
    if rx_data.get("date"):
        lines.append(f"Date     : {rx_data['date']}")
    if rx_data.get("diagnosis"):
        lines.append(f"Diagnosis: {rx_data['diagnosis']}")

    medicines = rx_data.get("medicines", [])
    if medicines:
        lines.append(f"\n💊 MEDICINES ({len(medicines)} found):\n")
        for i, med in enumerate(medicines, 1):
            lines.append(f"  {i}. {med.get('name', 'Unknown')}")
            details = []
            if med.get("dosage"):      details.append(f"Dose: {med['dosage']}")
            if med.get("frequency"):   details.append(f"Freq: {med['frequency']}")
            if med.get("duration"):    details.append(f"For:  {med['duration']}")
            if med.get("form"):        details.append(f"Form: {med['form']}")
            if med.get("instructions"):details.append(f"Note: {med['instructions']}")
            if details:
                lines.append("     " + " | ".join(details))
    else:
        lines.append("\n⚠️  No medicines detected (OCR may need improvement)")

    if rx_data.get("general_instructions"):
        lines.append(f"\n📋 Instructions: {rx_data['general_instructions']}")

    conf = rx_data.get("confidence", 0)
    src  = rx_data.get("_source", "")
    lines.append(f"\n[Confidence: {conf}% | Source: {src}]")

    return "\n".join(lines)


# ═══════════════════════════════════════════════════════════════════════════════
# PART 2 — PARAGRAPH IMAGE GENERATION
# Generates a thematic image that matches the content/mood of a paragraph
# ═══════════════════════════════════════════════════════════════════════════════

def generate_paragraph_image(text: str) -> str | None:
    """
    Given a paragraph of text, generate a thematic image that matches the content.
    
    Strategy:
      1. Use LLM to extract a 3-5 word visual theme/scene from the text
      2. Try Stable Diffusion with that theme
      3. Fallback to Unsplash with extracted keywords
      4. Fallback to a PIL mood card
    
    Returns base64 PNG or None.
    """
    log.info("Generating paragraph image...")
    theme = _extract_paragraph_theme(text)
    log.info(f"Paragraph theme: {repr(theme)}")

    if not theme:
        return None

    # Try SD first
    if pl.sd_ready():
        img_b64 = _sd_paragraph(theme, text)
        if img_b64:
            return img_b64

    # Try Unsplash
    img_b64 = _unsplash_paragraph(theme)
    if img_b64:
        return img_b64

    # Fallback: mood card
    return _mood_card(theme, text)


def _extract_paragraph_theme(text: str) -> str:
    """
    Use LLM to extract a visual theme/scene from the paragraph.
    Returns a short phrase suitable for image generation.
    Falls back to keyword extraction if LLM unavailable.
    """
    if pl._ollama_alive() and pl._ollama_text_model:
        try:
            resp = requests.post(f"{OLLAMA}/api/generate", json={
                "model":  pl._ollama_text_model,
                "prompt": (
                    "Read this text and give me a SHORT visual description (3-6 words) "
                    "suitable for generating an image that captures the mood and theme.\n"
                    "Examples:\n"
                    "- Letter about missing someone → 'handwritten letter candle light'\n"
                    "- Medical notes → 'doctor stethoscope clinic'\n"
                    "- Nature description → 'forest morning mist sunlight'\n"
                    "- Love letter → 'roses vintage paper romance'\n"
                    "- Business memo → 'office desk documents professional'\n\n"
                    "Rules:\n"
                    "- Output ONLY the 3-6 word theme, nothing else\n"
                    "- Make it visual and concrete (things that can be photographed)\n"
                    "- Do NOT output the original text or summaries\n\n"
                    f"TEXT:\n{text[:600]}\n\nTHEME:"
                ),
                "stream": False,
                "options": {"temperature": 0.3, "num_predict": 30}
            }, timeout=30)
            resp.raise_for_status()
            theme = pl._safe_str(resp.json().get("response", "")).strip()
            # Clean up — remove quotes, periods, newlines
            theme = re.sub(r'["\'\n]', '', theme).strip().rstrip('.')
            if theme and 2 < len(theme) < 80:
                return theme
        except Exception as e:
            log.warning(f"Theme extraction LLM: {e}")

    # Rule-based fallback: extract meaningful nouns/adjectives
    stopwords = {"the","a","an","is","are","was","were","be","been","being",
                 "have","has","had","do","does","did","will","would","could",
                 "should","may","might","i","you","he","she","it","we","they",
                 "and","or","but","in","on","at","to","for","of","with","by",
                 "from","this","that","these","those","my","your","his","her"}
    words = re.findall(r'\b[a-zA-Z]{4,}\b', text.lower())
    keywords = [w for w in words if w not in stopwords]
    # Count frequency and take top 3-4
    from collections import Counter
    top = [w for w, _ in Counter(keywords).most_common(4)]
    return " ".join(top) if top else "handwritten document vintage"


def _sd_paragraph(theme: str, full_text: str) -> str | None:
    """Generate image using Stable Diffusion with paragraph theme."""
    try:
        import torch
        with pl._sd_lock:
            pipe = pl._sd_pipe
        if not pipe:
            return None

        prompt = (
            f"professional photograph of {theme}, "
            "high quality, cinematic lighting, detailed, realistic, "
            "no text, no words, no letters"
        )
        negative = "text, words, letters, blurry, cartoon, low quality, watermark"

        with torch.autocast(pl.DEVICE):
            img = pipe(
                prompt,
                negative_prompt=negative,
                num_inference_steps=25,
                guidance_scale=7.5,
                width=512, height=512
            ).images[0]

        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode()

    except Exception as e:
        log.warning(f"SD paragraph image failed: {e}")
        return None


def _unsplash_paragraph(theme: str) -> str | None:
    """Fetch thematic image from Unsplash."""
    queries = [
        theme,
        theme.split()[0] if theme.split() else theme,
        " ".join(theme.split()[:2]),
    ]
    for q in queries:
        try:
            r = requests.get(
                f"https://source.unsplash.com/512x512/?{requests.utils.quote(q)}",
                timeout=10, allow_redirects=True
            )
            if r.status_code == 200 and len(r.content) > 5000:
                img = Image.open(io.BytesIO(r.content)).convert("RGB").resize((512, 512))
                buf = io.BytesIO()
                img.save(buf, format="PNG")
                return base64.b64encode(buf.getvalue()).decode()
        except Exception:
            continue
    return None


def _mood_card(theme: str, text: str) -> str:
    """
    Fallback: create a styled mood card image with the theme and a snippet.
    Uses PIL to create a visually appealing card.
    """
    from PIL import ImageDraw, ImageFont, ImageFilter
    import hashlib

    # Generate a consistent color from the theme
    h = int(hashlib.md5(theme.encode()).hexdigest(), 16)
    palettes = [
        ((15, 20, 40), (100, 120, 200), (180, 200, 255)),    # blue night
        ((20, 35, 20), (80, 140, 80), (180, 240, 180)),      # forest green
        ((40, 20, 10), (160, 100, 50), (255, 220, 170)),     # warm amber
        ((35, 10, 35), (140, 60, 140), (220, 160, 220)),     # purple dusk
        ((10, 30, 40), (40, 120, 140), (150, 220, 230)),     # teal ocean
        ((40, 30, 10), (180, 140, 40), (255, 240, 160)),     # golden
    ]
    bg_dark, bg_mid, text_col = palettes[h % len(palettes)]

    img  = Image.new("RGB", (512, 512), bg_dark)
    draw = ImageDraw.Draw(img)

    # Gradient background (simulate with rectangles)
    for i in range(512):
        t = i / 512
        r = int(bg_dark[0] + (bg_mid[0] - bg_dark[0]) * t)
        g = int(bg_dark[1] + (bg_mid[1] - bg_dark[1]) * t)
        b = int(bg_dark[2] + (bg_mid[2] - bg_dark[2]) * t)
        draw.line([(0, i), (512, i)], fill=(r, g, b))

    # Decorative border
    for offset, alpha in [(3, 60), (6, 40), (9, 25)]:
        col = tuple(min(255, c + alpha) for c in bg_mid)
        draw.rectangle([offset, offset, 512-offset, 512-offset], outline=col, width=1)

    # Theme text (large, centered)
    def get_font(size):
        for fp in ["C:/Windows/Fonts/arialbd.ttf", "C:/Windows/Fonts/calibrib.ttf",
                   "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"]:
            try:
                from PIL import ImageFont
                return ImageFont.truetype(fp, size)
            except:
                pass
        from PIL import ImageFont
        return ImageFont.load_default()

    # Draw theme words
    theme_words = theme.upper().split()
    font_large = get_font(48 if len(theme) < 20 else 36)
    font_small = get_font(18)

    y = 160
    for word in theme_words[:3]:
        bb = draw.textbbox((0, 0), word, font=font_large)
        tw = bb[2] - bb[0]
        x  = (512 - tw) // 2
        # Shadow
        draw.text((x+2, y+2), word, font=font_large, fill=(0, 0, 0, 80))
        draw.text((x, y), word, font=font_large, fill=text_col)
        y += 60

    # Snippet of text (first 80 chars, small)
    snippet = text.strip()[:80].replace('\n', ' ')
    if len(text.strip()) > 80:
        snippet += "..."
    snippet_words = snippet.split()
    line, lines_out = "", []
    for w in snippet_words:
        test = (line + " " + w).strip()
        bb   = draw.textbbox((0,0), test, font=font_small)
        if bb[2] - bb[0] > 420:
            lines_out.append(line)
            line = w
        else:
            line = test
    if line:
        lines_out.append(line)

    y_snip = 370
    for ln in lines_out[:3]:
        bb = draw.textbbox((0,0), ln, font=font_small)
        tw = bb[2]-bb[0]
        draw.text(((512-tw)//2, y_snip), ln, font=font_small,
                  fill=tuple(min(255, c+80) for c in text_col))
        y_snip += 24

    # Subtle vignette effect
    vignette = Image.new("RGBA", (512, 512), (0, 0, 0, 0))
    vd = ImageDraw.Draw(vignette)
    for i in range(80):
        a = int((i / 80) ** 2 * 120)
        vd.rectangle([i, i, 512-i, 512-i], outline=(0, 0, 0, a))
    img = Image.alpha_composite(img.convert("RGBA"), vignette).convert("RGB")

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()