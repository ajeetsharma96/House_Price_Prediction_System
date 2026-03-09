"""
Configuration module for the ML project
"""
import os
from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / 'data'
MODELS_DIR = PROJECT_ROOT / 'models'
NOTEBOOKS_DIR = PROJECT_ROOT / 'notebooks'

# Data configuration
RANDOM_STATE = 42
TEST_SIZE = 0.2
VALIDATION_SIZE = 0.2

# Model configuration
ALGORITHMS = {
    'random_forest': {
        'name': 'Random Forest Regressor',
        'params': {
            'n_estimators': 200,
            'max_depth': 20,
            'min_samples_split': 3,
            'min_samples_leaf': 1,
            'max_features': 'sqrt',
            'random_state': RANDOM_STATE,
            'n_jobs': -1,
            'bootstrap': True,
            'oob_score': True
        }
    },
    'gradient_boosting': {
        'name': 'Gradient Boosting Regressor',
        'params': {
            'n_estimators': 200,
            'learning_rate': 0.05,
            'max_depth': 7,
            'min_samples_split': 3,
            'min_samples_leaf': 1,
            'subsample': 0.8,
            'random_state': RANDOM_STATE,
            'loss': 'huber'
        }
    },
    'xgboost': {
        'name': 'XGBoost Regressor',
        'params': {
            'n_estimators': 200,
            'max_depth': 7,
            'learning_rate': 0.05,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'random_state': RANDOM_STATE,
            'n_jobs': -1,
            'reg_alpha': 0.1,
            'reg_lambda': 1.0
        }
    }
}

# Feature configuration
NUMERIC_FEATURES = ['area', 'bedrooms', 'bathrooms', 'age', 'garage_spaces', 'year_built']
CATEGORICAL_FEATURES = ['location', 'property_type', 'has_pool', 'has_basement']

# Location options
LOCATIONS = ['Suburb', 'Downtown', 'Outskirts', 'CityCenter']

# Property type options
PROPERTY_TYPES = ['Apartment', 'House', 'Condo']

# Feature engineering config
FEATURE_ENGINEERING = {
    'polynomial_features': True,
    'interaction_features': True,
    'location_aware_features': True,
    'scale_features': True,
    'polynomial_degree': 2
}

# Web app configuration
FLASK_PORT = 5000
DEBUG_MODE = False
MAX_UPLOAD_SIZE = 16 * 1024 * 1024  # 16 MB

# Model evaluation metrics
EVALUATION_METRICS = ['mae', 'rmse', 'r2', 'mape']
