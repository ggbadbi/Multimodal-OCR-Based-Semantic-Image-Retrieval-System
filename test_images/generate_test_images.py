"""
generate_test_images.py — MOSIS Test Image Generator
Team: Gaurav · Kshitij · Ansh · Ayush · Mrunali

Run this ONCE to create all test images in the test_images/ folder.
No GPU needed — uses PIL only.

Usage:
    python generate_test_images.py
"""

import os
import math
from PIL import Image, ImageDraw, ImageFont

OUT_DIR = "test_images"
os.makedirs(OUT_DIR, exist_ok=True)

# ── Font helper (Windows system fonts) ───────────────────────────────────────
def get_font(size=32, bold=False):
    candidates = [
        "C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/calibri.ttf",
        "C:/Windows/Fonts/times.ttf",
        "C:/Windows/Fonts/georgia.ttf",
    ]
    for fp in candidates:
        try:
            return ImageFont.truetype(fp, size)
        except Exception:
            pass
    return ImageFont.load_default()

def get_handwriting_font(size=28):
    candidates = [
        "C:/Windows/Fonts/gabriola.ttf",
        "C:/Windows/Fonts/segoepr.ttf",
        "C:/Windows/Fonts/segoeprb.ttf",
        "C:/Windows/Fonts/inkfree.ttf",
        "C:/Windows/Fonts/comic.ttf",
    ]
    for fp in candidates:
        try:
            return ImageFont.truetype(fp, size)
        except Exception:
            pass
    return get_font(size)


# ─────────────────────────────────────────────────────────────────────────────
# 1. Single-word images
# ─────────────────────────────────────────────────────────────────────────────
SINGLE_WORDS = ["apple", "peanut", "mango", "tiger", "camera"]

def make_single_word(word):
    img  = Image.new("RGB", (300, 150), (248, 248, 242))
    draw = ImageDraw.Draw(img)
    font = get_font(52, bold=True)
    w, h = draw.textbbox((0,0), word, font=font)[2:]
    x = (300 - w) // 2
    y = (150 - h) // 2
    draw.text((x+2, y+2), word, fill=(200, 200, 200), font=font)  # shadow
    draw.text((x,   y),   word, fill=(20, 20, 20),    font=font)
    path = os.path.join(OUT_DIR, f"{word}.png")
    img.save(path)
    print(f"  ✅ Created: {path}")

for w in SINGLE_WORDS:
    make_single_word(w)


# ─────────────────────────────────────────────────────────────────────────────
# 2. Person / celebrity name
# ─────────────────────────────────────────────────────────────────────────────
NAMES = ["Shahrukh Khan", "Elon Musk", "Sachin Tendulkar"]

def make_name_card(name):
    img  = Image.new("RGB", (420, 140), (15, 20, 35))
    draw = ImageDraw.Draw(img)
    # decorative line
    draw.rectangle([0, 0, 420, 4], fill=(59, 130, 246))
    font = get_font(36, bold=True)
    sub  = get_font(14)
    draw.text((20, 30), name, fill=(230, 238, 255), font=font)
    draw.text((20, 90), "celebrity / public figure", fill=(100, 120, 160), font=sub)
    safe = name.lower().replace(" ", "_")
    path = os.path.join(OUT_DIR, f"{safe}.png")
    img.save(path)
    print(f"  ✅ Created: {path}")

for n in NAMES:
    make_name_card(n)


# ─────────────────────────────────────────────────────────────────────────────
# 3. Short phrases
# ─────────────────────────────────────────────────────────────────────────────
PHRASES = [
    ("red apple tree",    "phrase_red_apple_tree.png"),
    ("happy new year",    "phrase_happy_new_year.png"),
    ("peanut butter jar", "phrase_peanut_butter.png"),
]

def make_phrase(text, filename):
    img  = Image.new("RGB", (460, 140), (252, 251, 245))
    draw = ImageDraw.Draw(img)
    font = get_font(34, bold=False)
    draw.text((20, 50), text, fill=(30, 30, 30), font=font)
    # light border
    draw.rectangle([0,0,459,139], outline=(200,200,190), width=2)
    path = os.path.join(OUT_DIR, filename)
    img.save(path)
    print(f"  ✅ Created: {path}")

for text, fname in PHRASES:
    make_phrase(text, fname)


# ─────────────────────────────────────────────────────────────────────────────
# 4. Handwritten letter / envelope-style paragraph
# ─────────────────────────────────────────────────────────────────────────────
LETTER_TEXT = [
    "Dear Friend,",
    "",
    "I hope this letter finds you in the best",
    "of health and high spirits. It has been",
    "quite some time since we last spoke, and",
    "I wanted to reach out to say hello.",
    "",
    "Life here has been busy but wonderful.",
    "Please write back when you get a chance.",
    "",
    "Yours sincerely,",
    "Gaurav",
]

def make_letter():
    W, H = 560, 520
    # aged paper background
    img  = Image.new("RGB", (W, H), (245, 238, 210))
    draw = ImageDraw.Draw(img)
    # subtle ruled lines
    for y in range(80, H - 40, 34):
        draw.line([(30, y), (W - 30, y)], fill=(200, 190, 160), width=1)
    # envelope top flap line
    draw.line([(0, 0), (W//2, 60), (W, 0)], fill=(180, 165, 130), width=2)
    # margin line
    draw.line([(70, 0), (70, H)], fill=(220, 100, 100), width=1)

    font = get_handwriting_font(22)
    y = 90
    for line in LETTER_TEXT:
        draw.text((80, y), line, fill=(40, 30, 20), font=font)
        y += 34

    path = os.path.join(OUT_DIR, "envelope_letter.png")
    img.save(path)
    print(f"  ✅ Created: {path}")

make_letter()


# ─────────────────────────────────────────────────────────────────────────────
# 5. Doctor prescription
# ─────────────────────────────────────────────────────────────────────────────
PRESCRIPTION_LINES = [
    "Rx",
    "",
    "1. Tab. Paracetamol 500mg  OD x 5 days",
    "   After food",
    "",
    "2. Cap. Amoxicillin 250mg  BD x 7 days",
    "   Before food",
    "",
    "3. Syrup Benadryl 10ml  TDS",
    "   With warm water",
    "",
    "4. Tab. Vitamin D3 60000 IU  Once weekly",
    "",
    "Dr. R. Sharma  MBBS, MD",
    "Reg. No. MH-12345",
]

def make_prescription():
    W, H = 520, 580
    img  = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    # header band
    draw.rectangle([0, 0, W, 55], fill=(30, 80, 150))
    hfont = get_font(22, bold=True)
    draw.text((20, 15), "City Medical Clinic", fill=(255, 255, 255), font=hfont)
    # Rx stamp
    rx_font = get_font(60, bold=True)
    draw.text((20, 60), "℞", fill=(180, 30, 30), font=rx_font)
    # lines
    body_font = get_font(18)
    y = 70
    for line in PRESCRIPTION_LINES[1:]:
        draw.text((90, y), line, fill=(20, 20, 20), font=body_font)
        y += 30
    # border
    draw.rectangle([0, 0, W-1, H-1], outline=(100, 140, 200), width=3)
    # stamp circle (decorative)
    draw.ellipse([W-120, H-120, W-20, H-20], outline=(150, 30, 30), width=2)
    draw.text((W-110, H-85), "VERIFIED", fill=(150, 30, 30), font=get_font(12))

    path = os.path.join(OUT_DIR, "prescription.png")
    img.save(path)
    print(f"  ✅ Created: {path}")

make_prescription()


# ─────────────────────────────────────────────────────────────────────────────
# 6. Math / mixed content
# ─────────────────────────────────────────────────────────────────────────────
MATH_LINES = [
    "Solve the following equations:",
    "",
    "1.  2x + 3 = 11",
    "2.  sin(30°) = 0.5",
    "3.  log(100) = 2",
    "4.  √(144) = 12",
    "5.  Area = π × r²",
]

def make_math():
    W, H = 500, 380
    img  = Image.new("RGB", (W, H), (250, 250, 255))
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, W-1, H-1], outline=(150, 150, 220), width=2)
    title_font = get_font(22, bold=True)
    body_font  = get_font(20)
    y = 20
    for i, line in enumerate(MATH_LINES):
        f = title_font if i == 0 else body_font
        c = (50, 50, 180) if i == 0 else (20, 20, 20)
        draw.text((30, y), line, fill=c, font=f)
        y += 38
    path = os.path.join(OUT_DIR, "math_mixed.png")
    img.save(path)
    print(f"  ✅ Created: {path}")

make_math()


# ─────────────────────────────────────────────────────────────────────────────
# Summary
# ─────────────────────────────────────────────────────────────────────────────
print(f"\n{'='*50}")
print(f"  All test images saved to:  ./{OUT_DIR}/")
print(f"  Upload them in the MOSIS UI to test each type.")
print(f"{'='*50}\n")
print("  Image → Expected pipeline type:")
print("  apple.png              → single_word")
print("  peanut.png             → single_word")
print("  shahrukh_khan.png      → single_word (name)")
print("  phrase_*.png           → short_phrase")
print("  envelope_letter.png    → paragraph (letter scene)")
print("  prescription.png       → prescription + pharmacy links")
print("  math_mixed.png         → mixed\n")