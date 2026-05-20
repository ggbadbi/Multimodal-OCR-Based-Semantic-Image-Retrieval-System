"""
pipeline_patch.py — WordVision Pipeline Additions
Team: Gaurav · Kshitij · Ansh · Ayush · Mrunali

WHAT THIS FILE ADDS:
  1. generate_scene_image_for_paragraph()
     - Detects whether the paragraph looks like a letter, printed doc, etc.
     - Returns a base64 image matching that scene type
     - Used so paragraph output shows BOTH the text AND a matching background image

  2. enrich_paragraph_result()
     - Call this after pipeline.run() returns type="paragraph"
     - It adds   result["object_image"]  (scene image b64)
     - And       result["image_source"]  = "scene_match"

HOW TO USE IN app.py (add after the paragraph result block):
    from pipeline_patch import enrich_paragraph_result
    ...
    if result["type"] == "paragraph":
        result = enrich_paragraph_result(result, raw_text)

SCENE DETECTION RULES:
  - Contains "dear", "sincerely", "yours", "regards"  → handwritten letter
  - Contains "mg", "tab", "capsule", "rx"             → prescription note
  - Contains numbers / bullet symbols                  → printed document
  - Fallback                                           → generic notebook
"""

import base64
import io
import logging
import re
import math

log = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Scene detection
# ─────────────────────────────────────────────────────────────────────────────
def detect_paragraph_scene(text: str) -> str:
    """
    Returns one of:
      "letter"       — handwritten personal letter
      "prescription" — medical / doctor note
      "document"     — printed formal document
      "notebook"     — generic notebook / notepad
    """
    lo = text.lower()

    letter_kw = ["dear ", "sincerely", "yours truly", "yours sincerely",
                 "warm regards", "best regards", "love,", "with love",
                 "hope this letter", "i hope you"]
    if any(k in lo for k in letter_kw):
        return "letter"

    rx_kw = ["tab.", "tablet", "capsule", "cap.", "mg", "mcg",
             "od", "bd", "tds", "sos", "rx", "prescription",
             "once daily", "twice daily", "after food", "before food"]
    if sum(1 for k in rx_kw if k in lo) >= 2:
        return "prescription"

    doc_kw = ["whereas", "pursuant", "hereby", "therefore", "accordingly",
              "invoice", "subject:", "re:", "memo", "report", "abstract"]
    if any(k in lo for k in doc_kw):
        return "document"

    return "notebook"


# ─────────────────────────────────────────────────────────────────────────────
# PIL scene image generators
# ─────────────────────────────────────────────────────────────────────────────
def _get_font(size=20, bold=False):
    from PIL import ImageFont
    candidates = [
        "C:/Windows/Fonts/gabriola.ttf",
        "C:/Windows/Fonts/segoepr.ttf",
        "C:/Windows/Fonts/inkfree.ttf",
        "C:/Windows/Fonts/comic.ttf",
        "C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/times.ttf",
        "C:/Windows/Fonts/calibri.ttf",
    ]
    for fp in candidates:
        try:
            return ImageFont.truetype(fp, size)
        except Exception:
            pass
    return ImageFont.load_default()


def _img_to_b64(img) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    return "data:image/png;base64," + base64.b64encode(buf.read()).decode()


def _make_letter_scene(text: str):
    """Aged parchment letter with envelope flap and handwritten text overlay."""
    from PIL import Image, ImageDraw
    W, H = 560, 480
    img  = Image.new("RGB", (W, H), (243, 235, 205))
    draw = ImageDraw.Draw(img)

    # Aged texture — horizontal ruled lines
    for y in range(80, H - 20, 32):
        draw.line([(30, y), (W - 30, y)], fill=(210, 195, 160), width=1)

    # Envelope top flap (triangle)
    draw.polygon([(0, 0), (W // 2, 70), (W, 0)], fill=(225, 210, 170), outline=(190, 170, 130))

    # Red margin line
    draw.line([(70, 0), (70, H)], fill=(210, 90, 90), width=1)

    # Stamp in top-right corner
    draw.rectangle([W - 80, 8, W - 10, 58], outline=(150, 80, 30), width=2)
    draw.text((W - 72, 15), "✉ POST", fill=(150, 80, 30), font=_get_font(11))
    draw.text((W - 72, 32), "INDIA", fill=(150, 80, 30), font=_get_font(10))

    # Overlay text lines
    font   = _get_font(18)
    lines  = text.replace("\r", "").split("\n")[:12]
    y = 90
    for line in lines:
        draw.text((80, y), line[:55], fill=(45, 30, 15), font=font)
        y += 32
        if y > H - 30:
            break

    # Subtle shadow at bottom
    for i in range(20):
        alpha = int(30 * (1 - i / 20))
        draw.line([(0, H - i), (W, H - i)], fill=(180, 165, 130))

    return img


def _make_notebook_scene(text: str):
    """Spiral notebook page with blue lines."""
    from PIL import Image, ImageDraw
    W, H = 520, 460
    img  = Image.new("RGB", (W, H), (252, 252, 248))
    draw = ImageDraw.Draw(img)

    # Spiral binding holes on left
    for y in range(40, H - 20, 45):
        draw.ellipse([8, y - 10, 28, y + 10], outline=(180, 175, 170), width=2)
        draw.line([(18, y - 10), (18, y + 10)], fill=(160, 155, 150), width=1)

    # Margin line
    draw.line([(50, 0), (50, H)], fill=(220, 100, 100), width=2)

    # Blue ruled lines
    for y in range(70, H - 10, 30):
        draw.line([(50, y), (W - 20, y)], fill=(180, 200, 230), width=1)

    # Header rule
    draw.line([(50, 58), (W - 20, 58)], fill=(120, 150, 200), width=2)

    font  = _get_font(17)
    lines = text.replace("\r", "").split("\n")[:12]
    y = 72
    for line in lines:
        draw.text((60, y), line[:58], fill=(30, 30, 50), font=font)
        y += 30
        if y > H - 20:
            break

    return img


def _make_document_scene(text: str):
    """Clean white A4-style document."""
    from PIL import Image, ImageDraw
    W, H = 540, 500
    img  = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    # Header band
    draw.rectangle([0, 0, W, 52], fill=(30, 60, 120))
    draw.text((20, 14), "● DOCUMENT", fill=(180, 210, 255), font=_get_font(16, bold=True))

    # Border
    draw.rectangle([0, 0, W - 1, H - 1], outline=(180, 190, 210), width=2)

    # Body lines
    font  = _get_font(17)
    lines = text.replace("\r", "").split("\n")[:13]
    y = 70
    for line in lines:
        draw.text((30, y), line[:60], fill=(20, 20, 40), font=font)
        y += 30
        if y > H - 20:
            break

    # Footer
    draw.line([(20, H - 30), (W - 20, H - 30)], fill=(200, 205, 215), width=1)
    draw.text((20, H - 22), "WordVision — Paragraph Extraction", fill=(160, 165, 180), font=_get_font(11))

    return img


def _make_scene_image(scene: str, text: str):
    if scene == "letter":
        return _make_letter_scene(text)
    elif scene == "document":
        return _make_document_scene(text)
    else:  # notebook / prescription fallback
        return _make_notebook_scene(text)


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────
def generate_scene_image_for_paragraph(text: str) -> tuple:
    """
    Returns (base64_image_str, scene_type_str)
    e.g. ("data:image/png;base64,...", "letter")
    """
    try:
        scene = detect_paragraph_scene(text)
        img   = _make_scene_image(scene, text)
        b64   = _img_to_b64(img)
        log.info(f"Scene image generated: {scene}")
        return b64, scene
    except Exception as e:
        log.warning(f"Scene image generation failed: {e}")
        return None, "none"


def enrich_paragraph_result(result: dict, raw_text: str = None) -> dict:
    """
    Call this after pipeline.run() returns type="paragraph".
    Adds result["object_image"] and result["image_source"].

    Usage in app.py:
        from pipeline_patch import enrich_paragraph_result
        if result["type"] == "paragraph":
            result = enrich_paragraph_result(result, raw_text)
    """
    text_to_use = raw_text or result.get("text") or result.get("raw_ocr") or ""
    if not result.get("object_image") and text_to_use:
        b64, scene = generate_scene_image_for_paragraph(text_to_use)
        result["object_image"] = b64
        result["image_source"] = f"scene_{scene}"
    return result