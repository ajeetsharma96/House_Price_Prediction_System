"""
Quick validation that models are working correctly
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

from model_inference import ModelPredictor
from config import config

print("\n[VALIDATION] Testing model and preprocessor loading...")

try:
    predictor = ModelPredictor(
        model_path=str(config.MODELS_DIR / 'ensemble_model.pkl'),
        preprocessor_path=str(config.MODELS_DIR / 'preprocessor.pkl')
    )
    print("[OK] Models loaded successfully")
except Exception as e:
    print(f"[ERROR] Failed to load models: {e}")
    sys.exit(1)

print("\n[VALIDATION] Testing prediction with sample data...")

test_cases = [
    {
        'location': 'Downtown',
        'data': {'area': 2000, 'bedrooms': 4, 'bathrooms': 3, 'age': 10, 
                'garage_spaces': 2, 'year_built': 2010, 'location': 'Downtown', 
                'property_type': 'House', 'has_pool': 1, 'has_basement': 1}
    },
    {
        'location': 'Suburb',
        'data': {'area': 2000, 'bedrooms': 4, 'bathrooms': 3, 'age': 10, 
                'garage_spaces': 2, 'year_built': 2010, 'location': 'Suburb', 
                'property_type': 'House', 'has_pool': 1, 'has_basement': 1}
    },
    {
        'location': 'Outskirts',
        'data': {'area': 2000, 'bedrooms': 4, 'bathrooms': 3, 'age': 10, 
                'garage_spaces': 2, 'year_built': 2010, 'location': 'Outskirts', 
                'property_type': 'House', 'has_pool': 1, 'has_basement': 1}
    }
]

try:
    for test in test_cases:
        result = predictor.predict_single(test['data'])
        print(f"[OK] {test['location']:12}: Rs {result['prediction']:>12,.0f}")
    print("\n[SUCCESS] All validations passed! Model is ready for deployment.")
except Exception as e:
    print(f"[ERROR] Prediction failed: {e}")
    sys.exit(1)
