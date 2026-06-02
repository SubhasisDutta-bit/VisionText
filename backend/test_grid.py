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

# We want to test different combinations of:
# 1. Cropping (No crop vs Crop with adaptive padding)
# 2. Resizing Interpolation (INTER_CUBIC, INTER_LINEAR, INTER_LANCZOS4)
# 3. Scale Factor (1x, 2x, 2.5x, 3x)
# 4. CLAHE (clipLimit=0 to disable, or 1.2, 2.0)
# 5. Sharpening (None vs Light vs Medium)
# 6. Denoising (None vs Bilateral)

def evaluate_pipeline(crop_enabled, interp, scale, clahe_limit, sharpen_type, denoise_enabled):
    total_acc = 0.0
    case_results = {}
    
    for case_name, info in test_cases.items():
        img = cv2.imread(info["path"])
        h, w = img.shape[:2]
        
        # 1. Crop
        if crop_enabled:
            # Let's use a safer crop that skips if image is small or has no large contours
            aspect_ratio = w / h if h > 0 else 1.0
            if w >= 400 and h >= 400 and not (aspect_ratio > 3.0 or aspect_ratio < 0.33):
                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
                contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if contours:
                    x_min, y_min = w, h
                    x_max, y_max = 0, 0
                    content_found = False
                    for c in contours:
                        # Use a smaller area limit for small text
                        if cv2.contourArea(c) > 4:
                            x, y, cw, ch = cv2.boundingRect(c)
                            if cw < w - 2 or ch < h - 2:
                                x_min = min(x_min, x)
                                y_min = min(y_min, y)
                                x_max = max(x_max, x + cw)
                                y_max = max(y_max, y + ch)
                                content_found = True
                    if content_found and x_max > x_min and y_max > y_min:
                        padding = 25
                        x1 = max(0, x_min - padding)
                        y1 = max(0, y_min - padding)
                        x2 = min(w, x_max + padding)
                        y2 = min(h, y_max + padding)
                        if (x2 - x1) < w * 0.85 or (y2 - y1) < h * 0.85:
                            img = img[y1:y2, x1:x2]
        
        # 2. Grayscale
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # 3. Denoise
        if denoise_enabled:
            gray = cv2.bilateralFilter(gray, 3, 15, 15)
            
        # 4. CLAHE
        if clahe_limit > 0:
            clahe = cv2.createCLAHE(clipLimit=clahe_limit, tileGridSize=(8, 8))
            gray = clahe.apply(gray)
            
        # 5. Resize
        if scale != 1.0:
            sh, sw = gray.shape[:2]
            gray = cv2.resize(gray, (int(sw * scale), int(sh * scale)), interpolation=interp)
            
        # 6. Sharpen
        if sharpen_type == "light":
            gaussian = cv2.GaussianBlur(gray, (0, 0), sigmaX=0.8)
            gray = cv2.addWeighted(gray, 1.2, gaussian, -0.2, 0)
        elif sharpen_type == "medium":
            gaussian = cv2.GaussianBlur(gray, (0, 0), sigmaX=1.0)
            gray = cv2.addWeighted(gray, 1.5, gaussian, -0.5, 0)
            
        # Run OCR
        results = reader.readtext(gray)
        text = " ".join([res[1] for res in results])
        
        # Calculate accuracy
        found = [k for k in info["keywords"] if k.lower() in text.lower()]
        acc = len(found) / len(info["keywords"]) * 100
        total_acc += acc
        case_results[case_name] = acc
        
    avg_acc = total_acc / len(test_cases)
    return avg_acc, case_results

# Run search grid
best_avg = -1
best_params = None
best_case_results = None

crop_options = [True, False]
interp_options = [cv2.INTER_CUBIC, cv2.INTER_LINEAR, cv2.INTER_LANCZOS4]
scale_options = [1.0, 2.0, 2.5, 3.0]
clahe_options = [0, 1.2, 2.0]
sharpen_options = ["none", "light", "medium"]
denoise_options = [False, True]

print("Starting grid search...")
count = 0
total_combinations = len(crop_options) * len(interp_options) * len(scale_options) * len(clahe_options) * len(sharpen_options) * len(denoise_options)
print(f"Testing {total_combinations} combinations...")

for crop in crop_options:
    for interp in interp_options:
        for scale in scale_options:
            for clahe in clahe_options:
                for sharpen in sharpen_options:
                    for denoise in denoise_options:
                        avg, cases = evaluate_pipeline(crop, interp, scale, clahe, sharpen, denoise)
                        count += 1
                        if avg > best_avg:
                            best_avg = avg
                            best_params = (crop, interp, scale, clahe, sharpen, denoise)
                            best_case_results = cases
                            print(f"[{count}/{total_combinations}] New Best Avg: {best_avg:.1f}% | Cases: {cases} | Params: Crop={crop}, Interp={interp}, Scale={scale}, CLAHE={clahe}, Sharpen={sharpen}, Denoise={denoise}")
                            
print("\n" + "="*80)
print("BEST GRID SEARCH RESULTS")
print("="*80)
print(f"Best Average Accuracy: {best_avg:.1f}%")
print(f"Case Results: {best_case_results}")
crop, interp, scale, clahe, sharpen, denoise = best_params
interp_str = "CUBIC" if interp == cv2.INTER_CUBIC else ("LINEAR" if interp == cv2.INTER_LINEAR else "LANCZOS4")
print(f"Parameters: Crop={crop}, Interp={interp_str}, Scale={scale}, CLAHE={clahe}, Sharpen={sharpen}, Denoise={denoise}")
print("="*80)
