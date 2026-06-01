document.addEventListener('DOMContentLoaded', () => {
    // --- DOM Elements ---
    const form = document.getElementById('detection-form');
    const imageUpload = document.getElementById('image-upload');
    const dropzone = document.getElementById('dropzone');
    const imagePreview = document.getElementById('image-preview');
    const dropzoneContent = document.querySelector('.dropzone-content');
    const btnDetect = document.getElementById('btn-detect');
    const btnText = btnDetect.querySelector('.btn-text');
    const spinner = btnDetect.querySelector('.spinner');
    
    const slider = document.getElementById('confidence-threshold');
    const sliderVal = document.getElementById('threshold-val');
    
    const placeholderMessage = document.getElementById('placeholder-message');
    const resultsDisplay = document.getElementById('results-display');
    const resultImg = document.getElementById('result-img');
    
    const metricsDashboard = document.getElementById('metrics-dashboard');
    const metricLatency = document.getElementById('metric-latency');
    const metricModel = document.getElementById('metric-model');
    const metricCount = document.getElementById('metric-count');
    
    const classBreakdown = document.getElementById('class-breakdown');
    const breakdownGrid = document.getElementById('breakdown-grid');
    
    const errorBanner = document.getElementById('error-banner');
    const errorMessage = document.getElementById('error-message');
    const isMockBadge = document.getElementById('is-mock-badge');

    // Color maps matching CSS / Python colors for left border indicator
    const CLASS_COLORS = {
        'Motorcyclist': 'rgba(128, 0, 128, 1)',   // Purple
        'Helmet': 'rgba(0, 255, 0, 1)',          // Green
        'No-Helmet': 'rgba(0, 0, 255, 1)',        // Red
        'Strap-OK': 'rgba(255, 0, 0, 1)',         // Blue
        'Strap-Viol': 'rgba(0, 255, 255, 1)'      // Yellow
    };

    // --- Event Listeners ---
    
    // Slide threshold indicator update
    slider.addEventListener('input', (e) => {
        sliderVal.textContent = parseFloat(e.target.value).toFixed(2);
    });

    // Preview Image when Selected
    imageUpload.addEventListener('change', (e) => {
        handleFileSelect(e.target.files[0]);
    });

    // Drag and Drop implementation
    ['dragenter', 'dragover'].forEach(eventName => {
        dropzone.addEventListener(eventName, (e) => {
            e.preventDefault();
            dropzone.classList.add('hover');
        }, false);
    });

    ['dragleave', 'drop'].forEach(eventName => {
        dropzone.addEventListener(eventName, (e) => {
            e.preventDefault();
            dropzone.classList.remove('hover');
        }, false);
    });

    dropzone.addEventListener('drop', (e) => {
        const dt = e.dataTransfer;
        const files = dt.files;
        if (files.length > 0) {
            imageUpload.files = files; // Assign to input
            handleFileSelect(files[0]);
        }
    });

    function handleFileSelect(file) {
        if (!file || !file.type.startsWith('image/')) return;

        const reader = new FileReader();
        reader.onload = (e) => {
            imagePreview.src = e.target.result;
            imagePreview.classList.remove('hidden');
            dropzoneContent.classList.add('hidden');
        };
        reader.readAsDataURL(file);
    }

    // Form Submission for Detection
    form.addEventListener('submit', async (e) => {
        e.preventDefault();
        
        if (!imageUpload.files[0]) {
            alert('Please select an image file first.');
            return;
        }

        // Toggles Loading State
        setLoading(true);
        hideElements();

        const formData = new FormData(form);

        try {
            const response = await fetch('/api/detect', {
                method: 'POST',
                body: formData
            });

            if (!response.ok) {
                const errData = await response.json();
                throw new Error(errData.error || 'Server returned an error.');
            }

            const data = await response.json();
            renderResults(data);

        } catch (error) {
            console.error('Detection error:', error);
            showError(error.message || 'Connection failed or model error.');
        } finally {
            setLoading(false);
        }
    });

    // --- UI Helper Functions ---

    function setLoading(isLoading) {
        if (isLoading) {
            btnDetect.disabled = true;
            btnText.classList.add('hidden');
            spinner.classList.remove('hidden');
        } else {
            btnDetect.disabled = false;
            btnText.classList.remove('hidden');
            spinner.classList.add('hidden');
        }
    }

    function hideElements() {
        errorBanner.classList.add('hidden');
        isMockBadge.classList.add('hidden');
        resultsDisplay.classList.add('hidden');
        metricsDashboard.classList.add('hidden');
        classBreakdown.classList.add('hidden');
    }

    function showError(msg) {
        errorMessage.textContent = msg;
        errorBanner.classList.remove('hidden');
    }

    function renderResults(data) {
        // 1. Show Mock mode warning if backend ran in mock fallback
        if (data.is_mock) {
            isMockBadge.classList.remove('hidden');
            showError(data.error_msg || "Executing in Mock-up Demo mode (No trained model checkpoint found). Bounding boxes shown are simulated.");
        } else if (data.error_msg) {
            showError(data.error_msg);
        }

        // 2. Load Result Image
        resultImg.src = data.result_url + '?t=' + new Date().getTime(); // Avoid browser caching
        placeholderMessage.classList.add('hidden');
        resultsDisplay.classList.remove('hidden');

        // 3. Update Dashboard Metrics
        metricLatency.textContent = data.inference_time;
        metricModel.textContent = data.model_used;
        metricCount.textContent = data.detections.length;
        metricsDashboard.classList.remove('hidden');

        // 4. Update Class Breakdown
        breakdownGrid.innerHTML = '';
        let hasDetections = false;
        
        for (const [className, count] of Object.entries(data.counts)) {
            hasDetections = true;
            const borderCol = CLASS_COLORS[className] || 'var(--panel-border)';
            
            const card = document.createElement('div');
            card.className = 'breakdown-card';
            card.style.borderLeftColor = borderCol;
            
            card.innerHTML = `
                <span class="breakdown-card-val">${count}</span>
                <span class="breakdown-card-label">${className}</span>
            `;
            breakdownGrid.appendChild(card);
        }

        if (hasDetections) {
            classBreakdown.classList.remove('hidden');
        }
    }
});
