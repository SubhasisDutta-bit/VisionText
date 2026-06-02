import os
import sys

# Ensure backend directory is in path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backend.services.document_intelligence import (
    process_ocr_document,
    TranslationProvider
)

def run_tests():
    print("--- Starting Simplified Post-OCR Pipeline Unit Tests ---")
    
    # 1. Mock Raw OCR results representing a short paragraph with hyphenation and low confidence
    mock_paragraph = [
        ([[10, 10], [100, 10], [100, 30], [10, 30]], "This is a post-", 0.95),
        ([[10, 35], [120, 35], [120, 55], [10, 55]], "processing intelligence layer", 0.98),
        ([[10, 60], [80, 60], [80, 80], [10, 80]], "which reconstructs document", 0.99),
        ([[10, 85], [100, 85], [100, 105], [10, 105]], "layouts effectively.", 0.97),
        ([[10, 110], [60, 110], [60, 130], [10, 130]], "Uncl3rText", 0.35), # low confidence, length > 3, visibly uncertain
        ([[10, 120], [60, 120], [60, 135], [10, 135]], "NormalText", 0.35), # low confidence, length > 3, NOT visibly uncertain
        ([[10, 140], [20, 140], [20, 150], [10, 150]], "a", 0.30),          # low confidence, length <= 3 (no tag)
    ]
    
    print("\n[Test 1] Processing Short Paragraph (No Summary)...")
    res = process_ocr_document(mock_paragraph)
    print("=== Reconstructed Text ===")
    print(res["text"])
    
    assert "postprocessing" in res["text"], "Hyphen merger failed"
    assert "Uncl3rText[?]" in res["text"], "Light confidence marker failed for corrupted word"
    assert "NormalText[?]" not in res["text"], "Confidence marker mistakenly applied to readable word"
    assert " a[?]" not in res["text"], "Confidence marker applied to too short word"
    assert "SUMMARY" not in res["text"], "Summary should NOT be generated for short text (<100 words)"
    print("[Test 1] SUCCESS")

    # 2. Mock Translation Mode (Post-OCR)
    print("\n[Test 2] Processing Paragraph with Translation (ES)...")
    # We mock or call TranslationProvider directly for es translation
    translated = TranslationProvider.translate("Hello world", "es")
    print(f"Original: 'Hello world' -> Translated: '{translated}'")
    # Call process_ocr_document with translate_to
    res_tr = process_ocr_document(mock_paragraph, translate_to="es")
    print("=== Translation Output ===")
    print(res_tr["text"])
    assert "TRANSLATION (ES)" in res_tr["text"], "Translation output block missing"
    print("[Test 2] SUCCESS")

    # 3. Mock Long Paragraph (Verifying Conditional Summary)
    print("\n[Test 3] Processing Long Text (Should generate summary)...")
    # Create long text of > 100 words by repeating the sentences
    long_sentences = [
        "This is an intelligent OCR system. It parses the document and extracts text.",
        "The system maintains the correct layout and avoids over-processing the document elements.",
        "Translation can be performed after OCR completes which makes the system highly modular.",
        "Summarization is only performed on large documents to avoid showing unnecessary summaries for short files.",
        "We are verifying that the summary only appears for text blocks exceeding one hundred words in length.",
        "This paragraph is designed specifically to exceed the word threshold of one hundred words to trigger the summary code.",
        "Let us verify that the summary section is generated and appended correctly at the end of the text output."
    ]
    mock_long = []
    y = 10
    for s in long_sentences:
        mock_long.append(([[10, y], [200, y], [200, y+20], [10, y+20]], s, 0.99))
        y += 25
        
    res_long = process_ocr_document(mock_long)
    print("=== Long Text Output ===")
    print(res_long["text"])
    assert "SUMMARY" in res_long["text"], "Summary should be generated for long text (>100 words)"
    print("[Test 3] SUCCESS")

    # 4. Mock 2-Column Layout
    print("\n[Test 4] Processing 2-Column Layout...")
    mock_columns = [
        ([[10, 20], [80, 20], [80, 40], [10, 40]], "Left col text 1.", 0.99),
        ([[150, 20], [220, 20], [220, 40], [150, 40]], "Right col text 1.", 0.99),
        ([[10, 50], [80, 50], [80, 70], [10, 70]], "Left col text 2.", 0.99),
        ([[150, 50], [220, 50], [220, 70], [150, 70]], "Right col text 2.", 0.99),
    ]
    res_cols = process_ocr_document(mock_columns)
    print("=== Column Output ===")
    print(res_cols["text"])
    
    pos_left_1 = res_cols["text"].find("Left col text 1.")
    pos_left_2 = res_cols["text"].find("Left col text 2.")
    pos_right_1 = res_cols["text"].find("Right col text 1.")
    pos_right_2 = res_cols["text"].find("Right col text 2.")
    
    assert pos_left_1 != -1 and pos_left_2 != -1 and pos_right_1 != -1 and pos_right_2 != -1
    assert pos_left_1 < pos_left_2, "Left column reading flow invalid"
    assert pos_left_2 < pos_right_1, "Reading did not complete left column before right"
    assert pos_right_1 < pos_right_2, "Right column reading flow invalid"
    print("[Test 4] SUCCESS")

    print("\n--- All tests completed successfully! ---")

if __name__ == "__main__":
    run_tests()
