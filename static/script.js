// Load available options (locations and property types)
async function loadOptions() {
    try {
        const response = await fetch('/api/options');
        const data = await response.json();
        
        // Populate location dropdown
        const locationSelect = document.getElementById('location');
        locationSelect.innerHTML = '';
        data.locations.forEach(location => {
            const option = document.createElement('option');
            option.value = location;
            option.textContent = location;
            locationSelect.appendChild(option);
        });
        
        // Populate property type dropdown
        const propertyTypeSelect = document.getElementById('property_type');
        propertyTypeSelect.innerHTML = '';
        data.property_types.forEach(propertyType => {
            const option = document.createElement('option');
            option.value = propertyType;
            option.textContent = propertyType;
            propertyTypeSelect.appendChild(option);
        });
    } catch (error) {
        console.error('Error loading options:', error);
    }
}

// Tab switching
function switchTab(tabName) {
    // Hide all tabs
    const tabs = document.querySelectorAll('.tab-content');
    tabs.forEach(tab => tab.classList.remove('active'));
    
    // Remove active from all buttons
    const buttons = document.querySelectorAll('.tab-button');
    buttons.forEach(button => button.classList.remove('active'));
    
    // Show selected tab
    document.getElementById(tabName).classList.add('active');
    
    // Mark button as active
    event.target.classList.add('active');
    
    // Load model info if needed
    if (tabName === 'info') {
        loadModelInfo();
    }
}

// Make single prediction
async function makePrediction() {
    const form = document.getElementById('predictionForm');
    const data = new FormData(form);
    
    // Convert to object
    const input = {
        area: parseFloat(data.get('area')),
        bedrooms: parseInt(data.get('bedrooms')),
        bathrooms: parseFloat(data.get('bathrooms')),
        age: parseFloat(data.get('age')),
        garage_spaces: parseInt(data.get('garage_spaces')),
        year_built: parseInt(data.get('year_built')),
        location: data.get('location'),
        property_type: data.get('property_type'),
        has_pool: parseInt(data.get('has_pool')),
        has_basement: parseInt(data.get('has_basement'))
    };
    
    try {
        const response = await fetch('/api/predict', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify(input)
        });
        
        const result = await response.json();
        
        if (result.status === 'success') {
            displayPredictionResults(result);
        } else {
            showError(result.message || 'Prediction failed');
        }
    } catch (error) {
        showError('Error making prediction: ' + error.message);
    }
}

// Display prediction results
function displayPredictionResults(result) {
    const resultsDiv = document.getElementById('predictionResults');
    const predictionValue = document.getElementById('predictionValue');
    const confidenceFill = document.getElementById('confidenceFill');
    const confidenceText = document.getElementById('confidenceText');
    const insightsDiv = document.getElementById('insights');
    
    // Update prediction value
    predictionValue.textContent = result.formatted_prediction;
    
    // Update confidence
    const confidence = Math.round(result.confidence * 100);
    confidenceFill.style.width = confidence + '%';
    confidenceText.textContent = confidence + '%';
    
    // Update insights
    if (result.insights && result.insights.length > 0) {
        insightsDiv.innerHTML = '<strong>Business Insights:</strong>' + 
            result.insights.map(insight => `<p>• ${insight}</p>`).join('');
    }
    
    // Show results
    resultsDiv.classList.remove('hidden');
    resultsDiv.scrollIntoView({ behavior: 'smooth' });
}

// Handle file upload for batch prediction
async function handleFileUpload() {
    const fileInput = document.getElementById('fileInput');
    const file = fileInput.files[0];
    
    if (!file) return;
    
    const formData = new FormData();
    formData.append('file', file);
    
    try {
        const response = await fetch('/api/batch-predict', {
            method: 'POST',
            body: formData
        });
        
        const result = await response.json();
        
        if (result.status === 'success') {
            displayBatchResults(result);
        } else {
            showError(result.message || 'Batch prediction failed');
        }
    } catch (error) {
        showError('Error uploading file: ' + error.message);
    }
}

// Display batch prediction results
function displayBatchResults(result) {
    const resultsDiv = document.getElementById('batchResults');
    const batchCount = document.getElementById('batchCount');
    const batchAvg = document.getElementById('batchAvg');
    const batchRange = document.getElementById('batchRange');
    
    batchCount.textContent = result.predictions.length;
    batchAvg.textContent = '₹' + Math.round(result.avg_prediction).toLocaleString('en-IN');
    batchRange.textContent = '₹' + Math.round(result.min_prediction).toLocaleString('en-IN') + 
                             ' - ₹' + Math.round(result.max_prediction).toLocaleString('en-IN');
    
    // Store filename for download
    window.currentDownloadFile = result.file;
    
    resultsDiv.classList.remove('hidden');
    resultsDiv.scrollIntoView({ behavior: 'smooth' });
}

// Download batch results
function downloadResults() {
    if (window.currentDownloadFile) {
        window.location.href = '/api/download/' + window.currentDownloadFile;
    }
}

// Load model info
async function loadModelInfo() {
    try {
        const response = await fetch('/api/model-info');
        const info = await response.json();
        
        const modelInfoDiv = document.getElementById('modelInfo');
        let html = '<h3>Current Model Configuration:</h3>';
        html += '<p><strong>Model Path:</strong> ' + info.model_path + '</p>';
        html += '<p><strong>Loaded At:</strong> ' + new Date(info.loaded_at).toLocaleString() + '</p>';
        
        html += '<h3>Input Features:</h3>';
        html += '<p><strong>Numeric Features:</strong> ' + info.numeric_features.join(', ') + '</p>';
        html += '<p><strong>Categorical Features:</strong> ' + info.categorical_features.join(', ') + '</p>';
        
        modelInfoDiv.innerHTML = html;
    } catch (error) {
        console.error('Error loading model info:', error);
    }
}

// Show error message
function showError(message) {
    alert('Error: ' + message);
    console.error(message);
}

// Initialize on page load
document.addEventListener('DOMContentLoaded', function() {
    // Set first tab as active
    document.querySelector('.tab-button').classList.add('active');
    
    // Load available options
    loadOptions();
});

// Format currency
function formatCurrency(value) {
    return '₹' + Math.round(value).toLocaleString('en-IN');
}
