import re
import json
import logging
import numpy as np
from collections import Counter
from spellchecker import SpellChecker
from backend.services.translation_service import get_translation_provider

logger = logging.getLogger("visiontext.document_intelligence")
spell = SpellChecker()

class TranslationProvider:
    """
    Backwards-compatible wrapper interface for Translation.
    Delegates calls to the modular, isolated translation service provider.
    """
    @staticmethod
    def translate(text: str, target_lang: str) -> str:
        provider = get_translation_provider()
        return provider.translate(text, target_lang)


def parse_ocr_results(results):
    """
    Parses EasyOCR raw output format into standard box dictionaries.
    """
    parsed = []
    for bbox, text, conf in results:
        xs = [float(pt[0]) for pt in bbox]
        ys = [float(pt[1]) for pt in bbox]
        x_min, x_max = min(xs), max(xs)
        y_min, y_max = min(ys), max(ys)
        parsed.append({
            'bbox': bbox,
            'x_min': x_min,
            'x_max': x_max,
            'y_min': y_min,
            'y_max': y_max,
            'width': x_max - x_min,
            'height': y_max - y_min,
            'center_x': (x_min + x_max) / 2.0,
            'center_y': (y_min + y_max) / 2.0,
            'text': text,
            'conf': float(conf)
        })
    return parsed

def is_visibly_uncertain(text: str) -> bool:
    """
    Checks if a word is visibly uncertain or corrupted by typical OCR noise.
    Heuristics:
    1. Contains weird symbols that are characteristic of OCR noise (like ~`@#$%^&*_+=\\|<>/[]{}).
    2. Contains numbers mixed with letters (e.g. 'l1ke', '0CR').
    3. Contains non-ASCII/corrupted characters.
    4. Has corrupted casing (e.g. 'tHe', 'wOrd', 'InTeRnEt').
    """
    # Strip standard punctuation from edges
    clean = text.strip(".,;:!?\"'()[]{}")
    if not clean:
        return False
        
    # 1. Contains OCR noise symbols
    noise_chars = set("~`@#$%^&*_+=\\|<>/[]{}")
    if any(c in noise_chars for c in clean):
        return True
        
    # 2. Contains numbers mixed with letters
    if re.search(r'[a-zA-Z]', clean) and re.search(r'\d', clean):
        return True
        
    # 3. Contains non-ASCII characters
    try:
        clean.encode('ascii')
    except UnicodeEncodeError:
        return True
        
    # 4. Has corrupted casing
    if not (clean.islower() or clean.isupper() or clean.istitle()):
        # Check for standard PascalCase (starts with capital, exactly one lowercase-to-uppercase transition)
        # e.g., NormalText, PythonApp
        transitions = re.findall(r'[a-z][A-Z]', clean)
        if len(transitions) == 1 and clean[0].isupper():
            pass
        else:
            return True
        
    return False


def format_confidence_text(text: str, conf: float) -> str:
    """
    Appends a light uncertainty tag [?] only for low-confidence words (conf < 40%, length > 3)
    that are also visibly uncertain/corrupted.
    """
    return text
def correct_ocr_word(word: str) -> str:
    """
    Light OCR typo correction.
    Only correct alphabetic words longer than 3 chars.
    Avoid aggressive rewriting.
    """
    clean = re.sub(r'[^a-zA-Z]', '', word)

    if len(clean) <= 3:
        return word

    if not clean.isalpha():
        return word

    corrected = spell.correction(clean)

    if (
        corrected
        and corrected.lower() != clean.lower()
        and len(clean) > 4
    ):
        return word.replace(clean, corrected)

    return word

def group_boxes_into_lines(boxes, overlap_threshold=0.45):
    """
    Groups bounding boxes into horizontal lines using height overlap heuristics.
    """
    if not boxes:
        return []
        
    sorted_boxes = sorted(boxes, key=lambda b: b['center_y'])
    lines = []
    
    for box in sorted_boxes:
        placed = False
        for line in lines:
            line_y_min = min(b['y_min'] for b in line)
            line_y_max = max(b['y_max'] for b in line)
            line_height = line_y_max - line_y_min
            
            overlap_min = max(line_y_min, box['y_min'])
            overlap_max = min(line_y_max, box['y_max'])
            overlap = overlap_max - overlap_min
            
            if overlap > 0:
                box_height = box['y_max'] - box['y_min']
                if overlap / min(box_height, line_height) > overlap_threshold:
                    line.append(box)
                    placed = True
                    break
        if not placed:
            lines.append([box])
            
    # Sort left-to-right within lines
    for line in lines:
        line.sort(key=lambda b: b['x_min'])
        
    # Sort lines vertically by average center_y
    lines.sort(key=lambda line: sum(b['center_y'] for b in line) / len(line))
    return lines

def find_projection_gaps(intervals, axis_min, axis_max, min_gap_size):
    """
    Identifies empty gaps along a single axis projection.
    """
    if not intervals:
        return []
        
    sorted_intervals = sorted(intervals, key=lambda x: x[0])
    merged = []
    for start, end in sorted_intervals:
        if not merged:
            merged.append([start, end])
        else:
            prev_start, prev_end = merged[-1]
            if start <= prev_end:
                merged[-1][1] = max(prev_end, end)
            else:
                merged.append([start, end])
                
    gaps = []
    if merged[0][0] - axis_min >= min_gap_size:
        gaps.append((axis_min, merged[0][0]))
        
    for i in range(len(merged) - 1):
        gap_start = merged[i][1]
        gap_end = merged[i+1][0]
        if gap_end - gap_start >= min_gap_size:
            gaps.append((gap_start, gap_end))
            
    if axis_max - merged[-1][1] >= min_gap_size:
        gaps.append((merged[-1][1], axis_max))
        
    return gaps

def sort_boxes_by_reading_flow(boxes):
    """
    Groups and sorts boxes by natural reading flow.
    Supports basic 2-column division if a central vertical gutter exists,
    otherwise defaults to standard line-by-line reading.
    """
    if not boxes:
        return []
        
    avg_height = sum(b['height'] for b in boxes) / len(boxes)
    x_min = min(b['x_min'] for b in boxes)
    x_max = max(b['x_max'] for b in boxes)
    page_width = x_max - x_min
    
    # 2-column gutter check (width >= 1.5 * average box height)
    x_intervals = [(b['x_min'], b['x_max']) for b in boxes]
    min_gutter = avg_height * 1.5
    
    gaps = find_projection_gaps(x_intervals, x_min, x_max, min_gutter)
    # Look for a vertical gutter in the middle 60% of the document
    middle_gutters = [g for g in gaps if g[0] > (x_min + page_width * 0.2) and g[1] < (x_max - page_width * 0.2)]
    
    if middle_gutters:
        # Choose the widest middle gutter
        gutter = sorted(middle_gutters, key=lambda g: g[1] - g[0], reverse=True)[0]
        gutter_center = (gutter[0] + gutter[1]) / 2.0
        
        left_column = [b for b in boxes if b['center_x'] < gutter_center]
        right_column = [b for b in boxes if b['center_x'] >= gutter_center]
        
        left_sorted = []
        left_lines = group_boxes_into_lines(left_column)
        for line in left_lines:
            left_sorted.extend(line)
            
        right_sorted = []
        right_lines = group_boxes_into_lines(right_column)
        for line in right_lines:
            right_sorted.extend(line)
            
        return left_sorted + right_sorted
        
    # Default single column flow
    sorted_flow = []
    lines = group_boxes_into_lines(boxes)
    for line in lines:
        sorted_flow.extend(line)
    return sorted_flow

def merge_lines_light(lines):
    """
    Merges lines lightly. Keeps newlines intact unless line is continuous (lowercase start or hyphen).
    """
    paragraphs = []
    current_para = []
    
    for line in lines:
        line_text = " ".join(
            correct_ocr_word(format_confidence_text(b['text'].strip(), b['conf'])) for b in line if b['text'].strip())
        
        if not line_text:
            continue
            
        if not current_para:
            current_para.append(line_text)
            continue
            
        prev_line = current_para[-1]
        ends_with_punc = prev_line[-1] in ['.', '!', '?'] if prev_line else False
        starts_with_lower = line_text[0].islower() if line_text else False
        ends_with_hyphen = prev_line.endswith('-')
        
        if ends_with_hyphen:
            current_para[-1] = prev_line[:-1] + line_text
        elif not ends_with_punc and starts_with_lower:
            current_para.append(line_text)
        else:
            paragraphs.append(" ".join(current_para))
            current_para = [line_text]
            
    if current_para:
        paragraphs.append(" ".join(current_para))
        
    return "\n".join(paragraphs)

def generate_summary(text: str, max_sentences=2) -> str:
    """
    Generates a concise extractive summary using normalized word frequencies.
    """
    # Clean tags
    clean_text = re.sub(r'\[\?\]', '', text)
    
    sentence_end = re.compile(r'(?<!\w\.\w.)(?<![A-Z][a-z]\.)(?<=\.|\?)\s')
    sentences = sentence_end.split(clean_text)
    sentences = [s.strip() for s in sentences if len(s.strip()) > 10]
    
    if len(sentences) <= max_sentences:
        return " ".join(sentences) if sentences else "No sufficient content to summarize."
        
    stopwords = {
        'the', 'and', 'a', 'of', 'to', 'is', 'in', 'that', 'it', 'for', 'on', 'with', 
        'as', 'at', 'by', 'an', 'be', 'this', 'are', 'from', 'or', 'was', 'were', 'which'
    }
    
    words = re.findall(r'\b[a-zA-Z]{3,}\b', clean_text.lower())
    filtered_words = [w for w in words if w not in stopwords]
    word_counts = Counter(filtered_words)
    
    if not word_counts:
        return " ".join(sentences[:max_sentences])
        
    sentence_scores = []
    for i, sentence in enumerate(sentences):
        s_words = re.findall(r'\b[a-zA-Z]{3,}\b', sentence.lower())
        s_filtered = [w for w in s_words if w not in stopwords]
        
        if not s_filtered:
            score = 0.0
        else:
            score = sum(word_counts[w] for w in s_filtered) / (1 + np.log(len(s_filtered)))
        sentence_scores.append((score, i, sentence))
        
    top_sentences = sorted(sentence_scores, key=lambda x: x[0], reverse=True)[:max_sentences]
    top_sentences.sort(key=lambda x: x[1])
    
    return " ".join([s[2] for s in top_sentences])

def process_ocr_document(results, translate_to=None, include_summary=True):
    """
    Main entry point for simplified post-OCR pipeline.
    """
    if not results:
        return {
            "text": "",
            "confidence": 0.0
        }
        
    parsed_boxes = parse_ocr_results(results)
    avg_conf = sum(b['conf'] for b in parsed_boxes) / len(parsed_boxes) * 100.0 if parsed_boxes else 0.0
    
    # 1. Natural Sort and Light Line Merger
    # Detect 2-column layout to avoid horizontal line merging across columns
    avg_height = sum(b['height'] for b in parsed_boxes) / len(parsed_boxes) if parsed_boxes else 1.0
    x_min = min(b['x_min'] for b in parsed_boxes) if parsed_boxes else 0.0
    x_max = max(b['x_max'] for b in parsed_boxes) if parsed_boxes else 1.0
    page_width = x_max - x_min
    
    x_intervals = [(b['x_min'], b['x_max']) for b in parsed_boxes]
    min_gutter = avg_height * 1.5
    
    gaps = find_projection_gaps(x_intervals, x_min, x_max, min_gutter)
    middle_gutters = [g for g in gaps if g[0] > (x_min + page_width * 0.2) and g[1] < (x_max - page_width * 0.2)]
    
    if middle_gutters:
        # Choose the widest middle gutter
        gutter = sorted(middle_gutters, key=lambda g: g[1] - g[0], reverse=True)[0]
        gutter_center = (gutter[0] + gutter[1]) / 2.0
        
        left_column = [b for b in parsed_boxes if b['center_x'] < gutter_center]
        right_column = [b for b in parsed_boxes if b['center_x'] >= gutter_center]
        
        left_lines = group_boxes_into_lines(left_column)
        left_text = merge_lines_light(left_lines)
        
        right_lines = group_boxes_into_lines(right_column)
        right_text = merge_lines_light(right_lines)
        
        clean_text = left_text + "\n" + right_text
    else:
        # Single column layout
        lines = group_boxes_into_lines(parsed_boxes)
        clean_text = merge_lines_light(lines)
    
    # 2. Optional Post-OCR Translation
    translated_text = ""
    if translate_to:
        translated_text = TranslationProvider.translate(clean_text, translate_to)
        
    # 3. Optional Post-OCR Summary (Only if text > 100 words)
    summary_text = ""
    word_count = len(clean_text.split())
    if include_summary and word_count > 100:
        summary_text = generate_summary(clean_text)
        
    # 4. Formatted Output (Simple sections, no borders)
    output_parts = [clean_text]
    if translated_text and translated_text != clean_text:
        output_parts.append(f"\n--- TRANSLATION ({translate_to.upper()}) ---\n{translated_text}")
    if summary_text:
        output_parts.append(f"\n--- SUMMARY ---\n{summary_text}")
        
    final_output = "\n".join(output_parts)
    
    return {
        "text": final_output,
        "confidence": avg_conf
    }
