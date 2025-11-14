/**
 * MediVision AI - Frontend Application
 * Human-Centered Medical Image Diagnosis Interface
 */

// API Configuration
const API_BASE_URL = 'http://localhost:5000/api';
const AUTH_TOKEN = 'demo-auth-token'; // In production, handle authentication properly

// Application State
const state = {
    currentImage: null,
    currentImageFile: null,
    latestPrediction: null,
    userRating: 0,
    metrics: null
};

// Initialize Application
document.addEventListener('DOMContentLoaded', () => {
    initializeEventListeners();
    loadSystemMetrics();
    showToast('Welcome to MediVision AI', 3000);
});

// Event Listeners
function initializeEventListeners() {
    // Navigation
    document.querySelectorAll('.nav-btn').forEach(btn => {
        btn.addEventListener('click', (e) => switchView(e.target.dataset.view));
    });

    // File Upload
    const uploadArea = document.getElementById('uploadArea');
    const fileInput = document.getElementById('fileInput');

    uploadArea.addEventListener('click', () => fileInput.click());

    uploadArea.addEventListener('dragover', (e) => {
        e.preventDefault();
        uploadArea.style.borderColor = 'var(--primary-color)';
    });

    uploadArea.addEventListener('dragleave', () => {
        uploadArea.style.borderColor = 'var(--border-color)';
    });

    uploadArea.addEventListener('drop', (e) => {
        e.preventDefault();
        uploadArea.style.borderColor = 'var(--border-color)';
        const file = e.dataTransfer.files[0];
        if (file && file.type.startsWith('image/')) {
            handleImageUpload(file);
        }
    });

    fileInput.addEventListener('change', (e) => {
        const file = e.target.files[0];
        if (file) {
            handleImageUpload(file);
        }
    });

    // Clear Image
    document.getElementById('clearImage').addEventListener('click', clearImage);

    // Analyze Button
    document.getElementById('analyzeBtn').addEventListener('click', analyzeImage);

    // Feedback
    document.querySelectorAll('.feedback-btn').forEach(btn => {
        btn.addEventListener('click', (e) => {
            document.querySelectorAll('.feedback-btn').forEach(b => b.classList.remove('selected'));
            e.currentTarget.classList.add('selected');
        });
    });

    // Rating Stars
    document.querySelectorAll('.rating-star').forEach(star => {
        star.addEventListener('click', (e) => {
            const rating = parseInt(e.target.dataset.rating);
            state.userRating = rating;
            updateStarRating(rating);
        });
    });

    // Submit Feedback
    document.getElementById('submitFeedback').addEventListener('click', submitFeedback);

    // Save Settings
    document.getElementById('saveSettings').addEventListener('click', saveSettings);
}

// Navigation
function switchView(viewName) {
    // Update navigation buttons
    document.querySelectorAll('.nav-btn').forEach(btn => {
        btn.classList.remove('active');
        if (btn.dataset.view === viewName) {
            btn.classList.add('active');
        }
    });

    // Update views
    document.querySelectorAll('.view').forEach(view => {
        view.classList.remove('active');
    });

    document.getElementById(`${viewName}-view`).classList.add('active');

    // Load metrics if switching to metrics view
    if (viewName === 'metrics') {
        loadSystemMetrics();
    }
}

// Image Upload Handling
function handleImageUpload(file) {
    if (!file.type.startsWith('image/')) {
        showToast('Please upload a valid image file', 3000, 'error');
        return;
    }

    state.currentImageFile = file;

    const reader = new FileReader();
    reader.onload = (e) => {
        state.currentImage = e.target.result;

        // Show preview
        const preview = document.getElementById('imagePreview');
        const previewImage = document.getElementById('previewImage');

        previewImage.src = e.target.result;
        preview.style.display = 'block';

        document.getElementById('uploadArea').style.display = 'none';
        document.getElementById('analyzeBtn').disabled = false;

        showToast('Image uploaded successfully', 2000, 'success');
    };

    reader.readAsDataURL(file);
}

function clearImage() {
    state.currentImage = null;
    state.currentImageFile = null;

    document.getElementById('imagePreview').style.display = 'none';
    document.getElementById('uploadArea').style.display = 'flex';
    document.getElementById('analyzeBtn').disabled = true;
    document.getElementById('resultsSection').style.display = 'none';
    document.getElementById('placeholderMessage').style.display = 'block';
}

// Image Analysis
async function analyzeImage() {
    if (!state.currentImage) {
        showToast('Please upload an image first', 3000, 'error');
        return;
    }

    showLoading(true);

    try {
        // Simulate API call (replace with actual API call in production)
        const results = await simulateAnalysis();

        state.latestPrediction = results;

        displayResults(results);

        showLoading(false);
        showToast('Analysis complete', 2000, 'success');
    } catch (error) {
        showLoading(false);
        showToast('Analysis failed: ' + error.message, 5000, 'error');
        console.error('Analysis error:', error);
    }
}

// Simulate Analysis (Demo Mode)
async function simulateAnalysis() {
    // Simulate API delay
    await new Promise(resolve => setTimeout(resolve, 3000));

    // Simulated results
    return {
        predictions: [
            {
                disease: 'Pneumonia',
                probability: 0.87,
                confidence: 'High'
            },
            {
                disease: 'Consolidation',
                probability: 0.52,
                confidence: 'Moderate'
            },
            {
                disease: 'Normal',
                probability: 0.13,
                confidence: 'Low'
            }
        ],
        overall_uncertainty: 0.15,
        individual_models: [
            {
                model: 'ResNet-152',
                top_prediction: 'Pneumonia',
                confidence: 0.89
            },
            {
                model: 'EfficientNet-B7',
                top_prediction: 'Pneumonia',
                confidence: 0.85
            }
        ],
        heatmap: state.currentImage, // Use original image as placeholder
        recommendations: [
            {
                priority: 'high',
                action: 'Clinical correlation recommended',
                description: 'Findings suggestive of Pneumonia. Consider clinical symptoms, laboratory tests, and patient history.'
            },
            {
                priority: 'medium',
                action: 'Additional testing',
                description: 'Consider PCR testing, blood work, and oxygen saturation monitoring.'
            }
        ],
        risk_assessment: {
            risk_level: 'High',
            urgency: 'Prompt evaluation recommended',
            factors: ['Pneumonia', '87.0% confidence']
        }
    };
}

// Display Results
function displayResults(results) {
    // Hide placeholder, show results
    document.getElementById('placeholderMessage').style.display = 'none';
    document.getElementById('resultsSection').style.display = 'block';

    // Risk Assessment Banner
    const riskBanner = document.getElementById('riskBanner');
    const riskLevel = results.risk_assessment.risk_level.toLowerCase();
    riskBanner.className = `risk-banner ${riskLevel}`;
    document.getElementById('riskLevel').textContent = results.risk_assessment.risk_level + ' Risk';
    document.getElementById('riskUrgency').textContent = results.risk_assessment.urgency;

    // Predictions
    const predictionsContainer = document.getElementById('predictionsContainer');
    predictionsContainer.innerHTML = '';

    results.predictions.forEach((pred, index) => {
        const predItem = document.createElement('div');
        predItem.className = 'prediction-item';
        predItem.innerHTML = `
            <div class="prediction-header">
                <span class="disease-name">${index + 1}. ${pred.disease}</span>
                <span class="probability">${(pred.probability * 100).toFixed(1)}%</span>
            </div>
            <span class="confidence-badge ${pred.confidence.toLowerCase().replace(' ', '-')}">${pred.confidence} Confidence</span>
        `;
        predictionsContainer.appendChild(predItem);
    });

    // Uncertainty
    const uncertaintyPercent = results.overall_uncertainty * 100;
    document.getElementById('uncertaintyFill').style.width = `${uncertaintyPercent}%`;
    document.getElementById('uncertaintyText').textContent =
        uncertaintyPercent < 20 ? 'Low' :
        uncertaintyPercent < 40 ? 'Moderate' : 'High';

    // Heatmap
    if (results.heatmap) {
        document.getElementById('heatmapImage').src = results.heatmap;
    }

    // Recommendations
    const recommendationsContainer = document.getElementById('recommendationsContainer');
    recommendationsContainer.innerHTML = '';

    results.recommendations.forEach(rec => {
        const recItem = document.createElement('div');
        recItem.className = `recommendation-item ${rec.priority}`;
        recItem.innerHTML = `
            <div class="recommendation-header">
                <span class="priority-badge ${rec.priority}">${rec.priority}</span>
                <strong>${rec.action}</strong>
            </div>
            <p>${rec.description}</p>
        `;
        recommendationsContainer.appendChild(recItem);
    });

    // Model Consensus
    const consensusContainer = document.getElementById('modelConsensusContainer');
    consensusContainer.innerHTML = '';

    results.individual_models.forEach(model => {
        const modelItem = document.createElement('div');
        modelItem.className = 'model-item';
        modelItem.innerHTML = `
            <div>
                <strong>${model.model}</strong>
                <p style="margin: 0; color: var(--text-secondary);">${model.top_prediction}</p>
            </div>
            <span style="font-weight: 600; color: var(--primary-color);">${(model.confidence * 100).toFixed(1)}%</span>
        `;
        consensusContainer.appendChild(modelItem);
    });

    // Scroll to results
    document.getElementById('resultsSection').scrollIntoView({ behavior: 'smooth', block: 'start' });
}

// Feedback Submission
async function submitFeedback() {
    if (!state.latestPrediction) {
        showToast('No prediction to provide feedback on', 3000, 'error');
        return;
    }

    const physicianDiagnosis = document.getElementById('physicianDiagnosis').value;
    const comments = document.getElementById('feedbackComments').value;
    const helpful = document.querySelector('.feedback-btn.selected');

    if (!physicianDiagnosis) {
        showToast('Please enter your diagnosis', 3000, 'error');
        return;
    }

    if (state.userRating === 0) {
        showToast('Please provide a rating', 3000, 'error');
        return;
    }

    const feedbackData = {
        prediction_id: Date.now().toString(),
        ai_prediction: state.latestPrediction.predictions[0].disease,
        physician_diagnosis: physicianDiagnosis,
        was_correct: physicianDiagnosis.toLowerCase() === state.latestPrediction.predictions[0].disease.toLowerCase(),
        confidence_rating: state.userRating,
        comments: comments,
        helpful: helpful ? helpful.dataset.helpful : null
    };

    try {
        // In production, send to API
        // await fetch(`${API_BASE_URL}/feedback`, {
        //     method: 'POST',
        //     headers: {
        //         'Content-Type': 'application/json',
        //         'Authorization': AUTH_TOKEN
        //     },
        //     body: JSON.stringify(feedbackData)
        // });

        showToast('Thank you for your feedback! This helps improve our AI model.', 4000, 'success');

        // Reset feedback form
        document.getElementById('physicianDiagnosis').value = '';
        document.getElementById('feedbackComments').value = '';
        document.querySelectorAll('.feedback-btn').forEach(btn => btn.classList.remove('selected'));
        updateStarRating(0);
        state.userRating = 0;
    } catch (error) {
        showToast('Failed to submit feedback', 3000, 'error');
        console.error('Feedback error:', error);
    }
}

// Rating Stars
function updateStarRating(rating) {
    document.querySelectorAll('.rating-star').forEach((star, index) => {
        if (index < rating) {
            star.classList.add('active');
        } else {
            star.classList.remove('active');
        }
    });
}

// System Metrics
async function loadSystemMetrics() {
    try {
        // Simulate loading metrics (replace with actual API call)
        const metrics = {
            performance_metrics: {
                total_predictions: 1247,
                accuracy: 94.3,
                user_corrections: 71,
                average_confidence: 0.87
            },
            prediction_distribution: {
                'Normal': 420,
                'Pneumonia': 215,
                'COVID-19': 98,
                'Lung Cancer': 67,
                'Atelectasis': 145,
                'Cardiomegaly': 102,
                'Other': 200
            }
        };

        state.metrics = metrics;
        displayMetrics(metrics);
    } catch (error) {
        console.error('Failed to load metrics:', error);
    }
}

function displayMetrics(metrics) {
    document.getElementById('totalPredictions').textContent = metrics.performance_metrics.total_predictions.toLocaleString();
    document.getElementById('accuracyMetric').textContent = metrics.performance_metrics.accuracy ? metrics.performance_metrics.accuracy.toFixed(1) + '%' : 'N/A';
    document.getElementById('avgConfidence').textContent = (metrics.performance_metrics.average_confidence * 100).toFixed(1) + '%';
    document.getElementById('feedbackCount').textContent = metrics.performance_metrics.user_corrections;

    // Simple chart visualization
    createPredictionChart(metrics.prediction_distribution);
}

function createPredictionChart(distribution) {
    // This is a simplified visualization
    // In production, use Chart.js or similar library

    const canvas = document.getElementById('predictionChart');
    const ctx = canvas.getContext('2d');

    // Set canvas size
    canvas.width = canvas.offsetWidth;
    canvas.height = 300;

    const entries = Object.entries(distribution);
    const max = Math.max(...entries.map(([_, count]) => count));
    const barWidth = canvas.width / entries.length;

    // Clear canvas
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    // Draw bars
    entries.forEach(([disease, count], index) => {
        const barHeight = (count / max) * (canvas.height - 40);
        const x = index * barWidth;
        const y = canvas.height - barHeight - 20;

        // Draw bar
        ctx.fillStyle = '#2563eb';
        ctx.fillRect(x + 10, y, barWidth - 20, barHeight);

        // Draw label
        ctx.fillStyle = '#111827';
        ctx.font = '12px sans-serif';
        ctx.textAlign = 'center';
        ctx.fillText(disease, x + barWidth / 2, canvas.height - 5);

        // Draw count
        ctx.fillText(count.toString(), x + barWidth / 2, y - 5);
    });
}

// Settings
function saveSettings() {
    const settings = {
        assistanceLevel: document.getElementById('assistanceLevel').value,
        urgentAlerts: document.getElementById('urgentAlerts').checked,
        lowConfidenceAlerts: document.getElementById('lowConfidenceAlerts').checked,
        similarCasesNotif: document.getElementById('similarCasesNotif').checked,
        showHeatmap: document.getElementById('showHeatmap').checked,
        showConsensus: document.getElementById('showConsensus').checked,
        highContrast: document.getElementById('highContrast').checked
    };

    // Save to localStorage
    localStorage.setItem('medivision_settings', JSON.stringify(settings));

    showToast('Settings saved successfully', 2000, 'success');
}

// UI Utilities
function showLoading(show) {
    const overlay = document.getElementById('loadingOverlay');
    if (show) {
        overlay.classList.add('active');
    } else {
        overlay.classList.remove('active');
    }
}

function showToast(message, duration = 3000, type = 'info') {
    const toast = document.getElementById('toast');
    toast.textContent = message;
    toast.classList.add('show');

    if (type === 'error') {
        toast.style.background = '#ef4444';
    } else if (type === 'success') {
        toast.style.background = '#10b981';
    } else {
        toast.style.background = '#1f2937';
    }

    setTimeout(() => {
        toast.classList.remove('show');
    }, duration);
}

// Keyboard Shortcuts
document.addEventListener('keydown', (e) => {
    // Ctrl/Cmd + U: Upload image
    if ((e.ctrlKey || e.metaKey) && e.key === 'u') {
        e.preventDefault();
        document.getElementById('fileInput').click();
    }

    // Ctrl/Cmd + Enter: Analyze image
    if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') {
        e.preventDefault();
        const analyzeBtn = document.getElementById('analyzeBtn');
        if (!analyzeBtn.disabled) {
            analyzeImage();
        }
    }

    // Escape: Clear image
    if (e.key === 'Escape' && state.currentImage) {
        clearImage();
    }
});

// Export functions for testing
if (typeof module !== 'undefined' && module.exports) {
    module.exports = {
        handleImageUpload,
        analyzeImage,
        displayResults,
        submitFeedback
    };
}
