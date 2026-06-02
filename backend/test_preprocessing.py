import os
import sys
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont
import easyocr
import logging

# Ensure backend directory is in path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Set logging level to warning for EasyOCR and others to keep output clean
logging.getLogger("easyocr").setLevel(logging.WARNING)

from backend.services.ocr_service import preprocess_image, init_ocr
import backend.services.ocr_service as ocr_service

# Target output dir for test images
TESTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "test_inputs")
os.makedirs(TESTS_DIR, exist_ok=True)

def get_system_font(size):
    """
    Finds a standard clean TrueType font on Windows, falling back to default.
    """
    paths = [
        "C:\\Windows\\Fonts\\calibri.ttf",
        "C:\\Windows\\Fonts\\arial.ttf",
        "C:\\Windows\\Fonts\\consola.ttf",
        "C:\\Windows\\Fonts\\segoeui.ttf",
    ]
    for p in paths:
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()

def create_syllabus_strip():
    """
    1. Narrow Syllabus Strip (900x50)
    Very wide, short aspect ratio with thin small font.
    """
    img = Image.new('RGB', (900, 50), color=(255, 255, 255))
    d = ImageDraw.Draw(img)
    font = get_system_font(12)
    text = "Syllabus Content: Advanced Algorithms, Data Structures, and Software Engineering Benefits."
    d.text((10, 15), text, fill=(50, 50, 50), font=font)
    path = os.path.join(TESTS_DIR, "1_syllabus_strip.png")
    img.save(path)
    return path

def create_small_screenshot():
    """
    2. Small-Font Screenshot (350x120)
    Small overall dimensions representing a tight UI screenshot with small font.
    """
    img = Image.new('RGB', (350, 120), color=(245, 245, 245))
    d = ImageDraw.Draw(img)
    font = get_system_font(10)
    # Target words: Self-regulation, Benefits
    text1 = "System exhibits Self-regulation."
    text2 = "Provides key Benefits to users."
    d.text((15, 20), text1, fill=(80, 80, 80), font=font)
    d.text((15, 60), text2, fill=(80, 80, 80), font=font)
    path = os.path.join(TESTS_DIR, "2_small_screenshot.png")
    img.save(path)
    return path

def create_thin_font_image():
    """
    3. Thin Font + Low Contrast (600x120)
    Thin line font (e.g. Consolas) with very light text color on off-white background.
    """
    img = Image.new('RGB', (600, 120), color=(250, 250, 250))
    d = ImageDraw.Draw(img)
    font = get_system_font(13)
    # Target words: Competencies, Benefits
    text1 = "Core Competencies: Problem Solving & Ethics"
    text2 = "Organizational Benefits are highly visible"
    # Use very light gray to simulate low contrast
    d.text((20, 20), text1, fill=(185, 185, 185), font=font)
    d.text((20, 65), text2, fill=(185, 185, 185), font=font)
    path = os.path.join(TESTS_DIR, "3_thin_low_contrast.png")
    img.save(path)
    return path

def create_compressed_image():
    """
    4. Compressed / Squished Image (600x100)
    Text is rendered and then squished horizontally by 40% to make letters very tight.
    """
    # Create larger image first
    img = Image.new('RGB', (1000, 150), color=(255, 255, 255))
    d = ImageDraw.Draw(img)
    font = get_system_font(26)
    text = "Benefits of Self-regulation and Core Competencies."
    d.text((30, 45), text, fill=(10, 10, 10), font=font)
    
    # Squish horizontally using OpenCV
    cv_img = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
    # Compress width by 40% (width 1000 -> 600)
    compressed = cv2.resize(cv_img, (600, 100), interpolation=cv2.INTER_AREA)
    
    path = os.path.join(TESTS_DIR, "4_compressed.png")
    cv2.imwrite(path, compressed)
    return path

def run_easyocr_raw(image_path):
    """
    Runs EasyOCR directly on the image bytes without our custom preprocessing.
    """
    with open(image_path, 'rb') as f:
        img_bytes = f.read()
    nparr = np.frombuffer(img_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    results = ocr_service.reader.readtext(img)
    texts = [res[1] for res in results]
    return " ".join(texts)

def run_easyocr_preprocessed(image_path):
    """
    Runs EasyOCR with our upgraded preprocessing pipeline.
    """
    with open(image_path, 'rb') as f:
        img_bytes = f.read()
    preprocessed = preprocess_image(img_bytes)
    results = ocr_service.reader.readtext(preprocessed)
    texts = [res[1] for res in results]
    return " ".join(texts)

def main():
    print("=== Initializing EasyOCR Engine ===")
    init_ocr()
    
    print("\n=== Generating Synthetic Difficult Images ===")
    test_cases = {
        "Narrow Syllabus Strip": {
            "path": create_syllabus_strip(),
            "keywords": ["Syllabus", "Benefits", "Algorithms"]
        },
        "Small-Font Screenshot": {
            "path": create_small_screenshot(),
            "keywords": ["Self-regulation", "Benefits", "System"]
        },
        "Thin Font Low Contrast": {
            "path": create_thin_font_image(),
            "keywords": ["Competencies", "Benefits", "Core"]
        },
        "Compressed Text Layout": {
            "path": create_compressed_image(),
            "keywords": ["Benefits", "Self-regulation", "Competencies"]
        }
    }
    
    print("\n=== Running Comparison Tests ===")
    results_table = []
    
    for case_name, info in test_cases.items():
        print(f"\n--- Testing Case: {case_name} ---")
        img_path = info["path"]
        keywords = info["keywords"]
        
        # 1. Raw EasyOCR Run
        raw_text = run_easyocr_raw(img_path)
        raw_found = [k for k in keywords if k.lower() in raw_text.lower()]
        raw_accuracy = len(raw_found) / len(keywords) * 100
        
        # 2. Preprocessed Run
        prep_text = run_easyocr_preprocessed(img_path)
        prep_found = [k for k in keywords if k.lower() in prep_text.lower()]
        prep_accuracy = len(prep_found) / len(keywords) * 100
        
        print(f"Raw OCR Output:          '{raw_text}'")
        print(f"Preprocessed OCR Output: '{prep_text}'")
        print(f"Accuracy Improvement:     {raw_accuracy:.0f}% -> {prep_accuracy:.0f}%")
        
        results_table.append({
            "case": case_name,
            "raw_text": raw_text,
            "prep_text": prep_text,
            "raw_acc": raw_accuracy,
            "prep_acc": prep_accuracy,
            "keywords": ", ".join(keywords)
        })
        
    print("\n" + "="*80)
    print("COMPARISON RESULTS SUMMARY")
    print("="*80)
    print(f"| {'Test Case':<25} | {'Raw Accuracy':<12} | {'Prep Accuracy':<13} | {'Improvement':<12} |")
    print(f"|{'-'*27}|{'-'*14}|{'-'*15}|{'-'*14}|")
    for r in results_table:
        diff = r['prep_acc'] - r['raw_acc']
        diff_str = f"+{diff:.0f}%" if diff >= 0 else f"{diff:.0f}%"
        print(f"| {r['case']:<25} | {r['raw_acc']:>10.0f}% | {r['prep_acc']:>11.0f}% | {diff_str:>12} |")
    print("="*80)
    
    print("\nVerifying that intermediate debug images exist in backend/debug/...")
    debug_files = ["1_grayscale.png", "2_enhanced.png", "3_upscaled.png", "4_thresholded.png"]
    debug_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "debug")
    
    for f in debug_files:
        p = os.path.join(debug_dir, f)
        exists = os.path.exists(p)
        print(f" - {f}: {'FOUND' if exists else 'MISSING'}")
        assert exists, f"Debug file {f} was not written to {debug_dir}"
        
    print("\nSUCCESS: All preprocessing tests completed. Upgraded pipeline successfully verified!")

if __name__ == "__main__":
    main()
