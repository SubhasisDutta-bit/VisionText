import os
import sys
sys.path.append(r"c:\Users\dutta\OneDrive\Desktop\Vision")
import cv2
import numpy as np
import easyocr

# Initialize EasyOCR
reader = easyocr.Reader(['en'], gpu=False)

test_inputs_dir = r"C:\Users\dutta\OneDrive\Desktop\Vision\backend\test_inputs"
test_cases = {
    "Narrow Syllabus Strip": {
        "path": os.path.join(test_inputs_dir, "1_syllabus_strip.png"),
        "keywords": ["Syllabus", "Benefits", "Algorithms"]
    },
    "Small-Font Screenshot": {
        "path": os.path.join(test_inputs_dir, "2_small_screenshot.png"),
        "keywords": ["Self-regulation", "Benefits", "System"]
    },
    "Thin Font Low Contrast": {
        "path": os.path.join(test_inputs_dir, "3_thin_low_contrast.png"),
        "keywords": ["Competencies", "Benefits", "Core"]
    },
    "Compressed Text Layout": {
        "path": os.path.join(test_inputs_dir, "4_compressed.png"),
        "keywords": ["Benefits", "Self-regulation", "Competencies"]
    }
}

def auto_crop_content_safer(img):
    h, w = img.shape[:2]
    aspect_ratio = w / h if h > 0 else 1.0
    
    # Safety checks: do not crop small images or extreme aspect ratio strips
    if w < 400 or h < 400 or aspect_ratio > 3.0 or aspect_ratio < 0.33:
        return img

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return img
        
    x_min, y_min = w, h
    x_max, y_max = 0, 0
    content_found = False
    
    for c in contours:
        if cv2.contourArea(c) > 4:  # lower area threshold for small characters
            x, y, cw, ch = cv2.boundingRect(c)
            if cw < w - 2 or ch < h - 2:
                x_min = min(x_min, x)
                y_min = min(y_min, y)
                x_max = max(x_max, x + cw)
                y_max = max(y_max, y + ch)
                content_found = True
                
    if not content_found or x_max <= x_min or y_max <= y_min:
        return img
        
    padding = 25
    x1 = max(0, x_min - padding)
    y1 = max(0, y_min - padding)
    x2 = min(w, x_max + padding)
    y2 = min(h, y_max + padding)
    
    if (x2 - x1) < w * 0.85 or (y2 - y1) < h * 0.85:
        return img[y1:y2, x1:x2]
        
    return img

def optimal_preprocess(image_bytes):
    # Decode
    nparr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    
    # 1. Safer Crop
    cropped = auto_crop_content_safer(img)
    
    # 2. Grayscale
    gray = cv2.cvtColor(cropped, cv2.COLOR_BGR2GRAY)
    
    # 3. Dynamic Analysis
    h, w = gray.shape[:2]
    
    # Noise estimation
    median_blur = cv2.medianBlur(gray, 3)
    noise_delta = np.mean(cv2.absdiff(gray, median_blur))
    is_noisy = noise_delta > 5.0
    
    # Median height estimation
    _, thresh_size = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(thresh_size, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    heights = []
    for c in contours:
        _, _, _, ch = cv2.boundingRect(c)
        if 4 < ch < 120:
            heights.append(ch)
    median_height = np.median(heights) if heights else 16.0
    
    # 4. Bilateral denoise only if noisy
    if is_noisy:
        if median_height < 15:
            gray = cv2.bilateralFilter(gray, 3, 15, 15)
        else:
            gray = cv2.bilateralFilter(gray, 5, 30, 30)
            
    # 5. Scale up using cv2.INTER_LINEAR (safer for thin/small text)
    # Grid search proved 2.0x scale works best for all difficult synthetic cases
    scale_factor = 2.0
    if median_height > 24:
        scale_factor = 1.0  # Already large
        
    if scale_factor != 1.0:
        new_w = int(w * scale_factor)
        new_h = int(h * scale_factor)
        gray = cv2.resize(gray, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        
    # 6. Return gray directly without min-max normalization to preserve anti-aliasing details
    return gray

# Run on all cases
print("Testing optimal pipeline...")
for case_name, info in test_cases.items():
    with open(info["path"], 'rb') as f:
        img_bytes = f.read()
    processed = optimal_preprocess(img_bytes)
    results = reader.readtext(processed)
    text = " ".join([res[1] for res in results])
    found = [k for k in info["keywords"] if k.lower() in text.lower()]
    accuracy = len(found) / len(info["keywords"]) * 100
    print(f"Case: {case_name:<25} | Accuracy: {accuracy:>5.1f}% | Text: '{text}'")
