// DOM Elements
const uploadSection = document.getElementById('uploadSection');
const uploadZone = document.getElementById('uploadZone');
const fileInput = document.getElementById('fileInput');
const processingSection = document.getElementById('processingSection');
const processingStatus = document.getElementById('processingStatus');
const progressBar = document.getElementById('progressBar');
const resultsSection = document.getElementById('resultsSection');
const previewImage = document.getElementById('previewImage');
const imageMeta = document.getElementById('imageMeta');
const textOutput = document.getElementById('textOutput');
const textStats = document.getElementById('textStats');
const copyBtn = document.getElementById('copyBtn');
const downloadBtn = document.getElementById('downloadBtn');
const resetBtn = document.getElementById('resetBtn');
const toast = document.getElementById('toast');
const toastMessage = document.getElementById('toastMessage');
const translateSelect = document.getElementById('translateSelect');
const summaryCheckbox = document.getElementById('summaryCheckbox');

// State
let extractedText = '';
let currentImageFile = null;

// Initialize
init();

function init() {
    setupEventListeners();
}

function setupEventListeners() {
    // Upload zone click
    uploadZone.addEventListener('click', () => {
        fileInput.click();
    });

    // File input change
    fileInput.addEventListener('change', (e) => {
        const file = e.target.files[0];
        if (file) {
            handleFile(file);
        }
    });

    // Drag and drop
    uploadZone.addEventListener('dragover', (e) => {
        e.preventDefault();
        uploadZone.classList.add('dragover');
    });

    uploadZone.addEventListener('dragleave', (e) => {
        e.preventDefault();
        uploadZone.classList.remove('dragover');
    });

    uploadZone.addEventListener('drop', (e) => {
        e.preventDefault();
        uploadZone.classList.remove('dragover');
        
        const file = e.dataTransfer.files[0];
        if (file && file.type.startsWith('image/')) {
            handleFile(file);
        } else {
            showToast('Please drop a valid image file');
        }
    });

    // Action buttons
    copyBtn.addEventListener('click', copyText);
    downloadBtn.addEventListener('click', downloadText);
    resetBtn.addEventListener('click', reset);

    // Prevent default drag behavior on document
    document.addEventListener('dragover', (e) => e.preventDefault());
    document.addEventListener('drop', (e) => e.preventDefault());
}

function handleFile(file) {
    // Validate file type
    if (!file.type.startsWith('image/')) {
        showToast('Please select a valid image file');
        return;
    }

    currentImageFile = file;
    
    // Show processing section
    showSection('processing');
    
    // Create image preview
    const reader = new FileReader();
    reader.onload = (e) => {
        previewImage.src = e.target.result;
        
        // Get image metadata
        const img = new Image();
        img.onload = () => {
            const fileSizeKB = (file.size / 1024).toFixed(2);
            imageMeta.innerHTML = `
                <span>${file.name}</span> • 
                <span>${img.width} × ${img.height}px</span> • 
                <span>${fileSizeKB} KB</span>
            `;
        };
        img.src = e.target.result;
        
        // Start OCR
        performOCR(e.target.result);
    };
    reader.readAsDataURL(file);
}

async function performOCR(imageSrc) {
    try {
        // Stage 1: Uploading
        updateProcessingStatus('Uploading image...', 20);
        
        // Construct file form payload
        const formData = new FormData();
        formData.append('file', currentImageFile);
        
        // Progress simulation for user feedback
        let progress = 20;
        const progressInterval = setInterval(() => {
            if (progress < 90) {
                progress += 5;
                let status = 'Running OCR...';
                if (progress >= 60) {
                    status = 'Finalizing extraction...';
                }
                updateProcessingStatus(status, progress);
            }
        }, 400);
        
        // Get settings parameters from the UI
        const translateTo = translateSelect ? translateSelect.value : '';
        const includeSummary = summaryCheckbox ? summaryCheckbox.checked : true;
        
        // Construct API URL with parameters
        const url = new URL('http://localhost:8000/api/ocr');
        if (translateTo) {
            url.searchParams.append('translate_to', translateTo);
        }
        url.searchParams.append('include_summary', includeSummary);
        
        // Execute POST request to local FastAPI backend
        const response = await fetch(url, {
            method: 'POST',
            body: formData
        });
        
        clearInterval(progressInterval);
        
        if (!response.ok) {
            const errorBody = await response.json().catch(() => ({}));
            throw new Error(errorBody.detail || `Server returned error status ${response.status}`);
        }
        
        const result = await response.json();
        
        // Stage 3: Complete
        updateProcessingStatus('Processing complete!', 100);
        
        // Store extracted text globally
        extractedText = (result.text || '').trim();
        
        // Small delay for smooth transition
        setTimeout(() => {
            displayResults(result.text || '', result.confidence || 0);
        }, 500);
        
    } catch (error) {
        console.error('OCR Error:', error);
        showToast(error.message || 'Error processing image. Please try again.');
        reset();
    }
}

function updateProcessingStatus(status, progress) {
    processingStatus.textContent = status;
    progressBar.style.width = `${progress}%`;
}

function displayResults(text, confidence) {
    // Show results section
    showSection('results');
    
    // Display text
    if (text.trim()) {
        textOutput.innerHTML = `<pre>${escapeHtml(text)}</pre>`;
        
        // Calculate stats
        const wordCount = text.trim().split(/\s+/).length;
        const charCount = text.length;
        const lines = text.split('\n').length;
        const confidencePercent = (confidence || 0).toFixed(1);
        
        textStats.innerHTML = `
            <span>Words: ${wordCount}</span>
            <span>Characters: ${charCount}</span>
            <span>Lines: ${lines}</span>
            <span>Confidence: ${confidencePercent}%</span>
        `;
    } else {
        textOutput.innerHTML = '<div class="text-placeholder">No text detected in image</div>';
        textStats.innerHTML = '<span>No text found</span>';
    }
}

function copyText() {
    if (!extractedText) {
        showToast('No text to copy');
        return;
    }
    
    navigator.clipboard.writeText(extractedText).then(() => {
        showToast('Text copied to clipboard!');
        
        // Visual feedback
        copyBtn.style.transform = 'scale(0.95)';
        setTimeout(() => {
            copyBtn.style.transform = '';
        }, 150);
    }).catch(() => {
        showToast('Failed to copy text');
    });
}

function downloadText() {
    if (!extractedText) {
        showToast('No text to download');
        return;
    }
    
    // Create blob and download
    const blob = new Blob([extractedText], { type: 'text/plain' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'extracted-text.txt';
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
    
    showToast('Text downloaded!');
    
    // Visual feedback
    downloadBtn.style.transform = 'scale(0.95)';
    setTimeout(() => {
        downloadBtn.style.transform = '';
    }, 150);
}

function reset() {
    // Reset state
    extractedText = '';
    currentImageFile = null;
    fileInput.value = '';
    
    // Reset progress
    progressBar.style.width = '0%';
    
    // Show upload section
    showSection('upload');
    
    // Visual feedback
    resetBtn.style.transform = 'rotate(180deg)';
    setTimeout(() => {
        resetBtn.style.transform = '';
    }, 300);
}

function showSection(section) {
    // Hide all sections
    uploadSection.classList.add('hidden');
    processingSection.classList.add('hidden');
    resultsSection.classList.add('hidden');
    
    // Show requested section
    switch(section) {
        case 'upload':
            uploadSection.classList.remove('hidden');
            break;
        case 'processing':
            processingSection.classList.remove('hidden');
            break;
        case 'results':
            resultsSection.classList.remove('hidden');
            break;
    }
}

function showToast(message) {
    toastMessage.textContent = message;
    toast.classList.remove('hidden');
    
    // Auto hide after 3 seconds
    setTimeout(() => {
        toast.classList.add('hidden');
    }, 3000);
}

function escapeHtml(text) {
    const div = document.createElement('div');
    div.textContent = text;
    return div.innerHTML;
}

// Add smooth scroll for text content
textOutput.addEventListener('wheel', (e) => {
    e.stopPropagation();
}, { passive: true });

// Enhanced visual feedback on hover for interactive elements
const interactiveElements = document.querySelectorAll('.btn-reset, .btn-action, .upload-zone');
interactiveElements.forEach(element => {
    element.addEventListener('mouseenter', () => {
        element.style.transition = 'all 0.3s cubic-bezier(0.4, 0, 0.2, 1)';
    });
});

// Add keyboard shortcuts
document.addEventListener('keydown', (e) => {
    // Ctrl/Cmd + C to copy (when text is displayed)
    if ((e.ctrlKey || e.metaKey) && e.key === 'c' && extractedText && !resultsSection.classList.contains('hidden')) {
        e.preventDefault();
        copyText();
    }
    
    // Ctrl/Cmd + N to start new scan
    if ((e.ctrlKey || e.metaKey) && e.key === 'n') {
        e.preventDefault();
        reset();
    }
    
    // Escape to reset
    if (e.key === 'Escape' && !uploadSection.classList.contains('hidden') === false) {
        reset();
    }
});

// Console welcome message
console.log('%c🔍 VisionText v2.4.1', 'font-size: 20px; font-weight: bold; color: #00d9ff;');
console.log('%cImage to Text Extractor - Ready', 'font-size: 14px; color: #9ca3af;');
console.log('%cKeyboard Shortcuts:', 'font-size: 12px; font-weight: bold; color: #00d9ff; margin-top: 10px;');
console.log('%c  Ctrl/Cmd + C: Copy extracted text', 'font-size: 11px; color: #9ca3af;');
console.log('%c  Ctrl/Cmd + N: New scan', 'font-size: 11px; color: #9ca3af;');
console.log('%c  Escape: Reset to upload', 'font-size: 11px; color: #9ca3af;');
