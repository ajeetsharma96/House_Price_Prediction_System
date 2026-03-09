"""
Flask web application for house price prediction
"""
from flask import Flask, render_template, request, jsonify, send_file
import pandas as pd
import numpy as np
import sys
from pathlib import Path
import logging
from datetime import datetime

# Get project root
PROJECT_ROOT = Path(__file__).parent.parent

# Add paths
sys.path.insert(0, str(PROJECT_ROOT))

from config import config
from src.data_preprocessing import DataPreprocessor, FeatureEngineer, load_and_clean_data
from src.model_training import MLModelTrainer, evaluate_model, print_evaluation_report
from src.model_inference import ModelPredictor, validate_input

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize Flask app with correct paths
app = Flask(
    __name__,
    template_folder=str(PROJECT_ROOT / 'templates'),
    static_folder=str(PROJECT_ROOT / 'static')
)
app.config['MAX_CONTENT_LENGTH'] = config.MAX_UPLOAD_SIZE
app.config['DEBUG'] = config.DEBUG_MODE

# Global variables
predictor = None
model_info = {}


# ==================== Routes ====================

@app.route('/')
def index():
    """Home page"""
    return render_template('index.html')


@app.route('/api/predict', methods=['POST'])
def predict():
    """
    API endpoint for single prediction
    """
    try:
        data = request.get_json()
        
        # Validate input
        is_valid, cleaned_data, errors = validate_input(
            data,
            config.NUMERIC_FEATURES,
            config.CATEGORICAL_FEATURES
        )
        
        if not is_valid:
            return jsonify({
                'status': 'error',
                'message': 'Validation failed',
                'errors': errors
            }), 400
        
        # Make prediction
        if predictor is None:
            return jsonify({
                'status': 'error',
                'message': 'Model not loaded'
            }), 500
        
        result = predictor.predict_single(cleaned_data)
        
        return jsonify({
            'status': 'success',
            'prediction': result['prediction'],
            'confidence': result['confidence'],
            'formatted_prediction': f"Rs {result['prediction']:,.0f}",
            'insights': predictor._get_business_insights(
                cleaned_data, 
                result['prediction']
            )
        })
        
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        return jsonify({
            'status': 'error',
            'message': str(e)
        }), 500


@app.route('/api/batch-predict', methods=['POST'])
def batch_predict():
    """
    API endpoint for batch predictions
    """
    try:
        if 'file' not in request.files:
            return jsonify({
                'status': 'error',
                'message': 'No file provided'
            }), 400
        
        file = request.files['file']
        if file.filename == '':
            return jsonify({
                'status': 'error',
                'message': 'No file selected'
            }), 400
        
        # Read CSV
        df = pd.read_csv(file)
        
        if predictor is None:
            return jsonify({
                'status': 'error',
                'message': 'Model not loaded'
            }), 500
        
        # Make predictions
        results_df = predictor.predict_batch(df)
        
        # Save results
        output_filename = f"predictions_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        output_path = Path('data') / output_filename
        output_path.parent.mkdir(exist_ok=True)
        
        results_df.to_csv(output_path, index=False)
        
        return jsonify({
            'status': 'success',
            'message': f'Predictions completed for {len(results_df)} instances',
            'file': output_filename,
            'predictions': results_df['prediction'].tolist(),
            'avg_prediction': float(results_df['prediction'].mean()),
            'min_prediction': float(results_df['prediction'].min()),
            'max_prediction': float(results_df['prediction'].max())
        })
        
    except Exception as e:
        logger.error(f"Batch prediction error: {e}")
        return jsonify({
            'status': 'error',
            'message': str(e)
        }), 500


@app.route('/api/download/<filename>')
def download_file(filename):
    """Download prediction results"""
    try:
        file_path = Path('data') / filename
        if file_path.exists():
            return send_file(
                file_path,
                as_attachment=True,
                download_name=filename
            )
        return jsonify({
            'status': 'error',
            'message': 'File not found'
        }), 404
    except Exception as e:
        logger.error(f"Download error: {e}")
        return jsonify({
            'status': 'error',
            'message': str(e)
        }), 500


@app.route('/api/model-info')
def get_model_info():
    """Get model information"""
    return jsonify(model_info)


@app.route('/api/options')
def get_options():
    """Get available locations and property types"""
    return jsonify({
        'locations': config.LOCATIONS,
        'property_types': config.PROPERTY_TYPES
    })


@app.route('/api/health')
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': predictor is not None,
        'timestamp': datetime.now().isoformat()
    })


@app.errorhandler(400)
def bad_request(error):
    """Handle 400 errors"""
    return jsonify({'error': 'Bad request'}), 400


@app.errorhandler(404)
def not_found(error):
    """Handle 404 errors"""
    return jsonify({'error': 'Not found'}), 404


@app.errorhandler(500)
def internal_error(error):
    """Handle 500 errors"""
    logger.error(f"Internal error: {error}")
    return jsonify({'error': 'Internal server error'}), 500


# ==================== Helper Functions ====================

def load_model_from_disk(model_path=None):
    """Load trained model for predictions"""
    global predictor, model_info
    
    try:
        if model_path is None:
            # Try to find latest model using config's MODELS_DIR
            models_dir = config.MODELS_DIR
            if not models_dir.exists():
                logger.warning(f"No models directory found at {models_dir}")
                return False
            
            model_files = list(models_dir.glob('*model*.pkl'))
            if not model_files:
                logger.warning("No model files found")
                return False
            
            model_path = max(model_files, key=lambda p: p.stat().st_mtime)
        
        # Also find and load the preprocessor using config's MODELS_DIR
        preprocessor_path = config.MODELS_DIR / 'preprocessor.pkl'
        if not preprocessor_path.exists():
            logger.warning(f"No preprocessor file found at {preprocessor_path}")
            return False
        
        predictor = ModelPredictor(
            model_path=str(model_path),
            preprocessor_path=str(preprocessor_path)
        )
        
        model_info = {
            'model_path': str(model_path),
            'loaded_at': datetime.now().isoformat(),
            'numeric_features': config.NUMERIC_FEATURES,
            'categorical_features': config.CATEGORICAL_FEATURES
        }
        
        logger.info(f"Model loaded successfully from {model_path}")
        return True
        
    except Exception as e:
        logger.error(f"Error loading model: {e}")
        return False


# ==================== Main ====================

if __name__ == '__main__':
    # Try to load model on startup
    load_model_from_disk()
    
    # Run Flask app
    logger.info(f"Starting Flask app on http://localhost:{config.FLASK_PORT}")
    app.run(
        host='127.0.0.1',
        port=config.FLASK_PORT,
        debug=config.DEBUG_MODE
    )
