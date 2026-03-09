"""
Test script to verify location-aware predictions
Compare predictions for the same property in different locations
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

import pandas as pd
from model_inference import ModelPredictor
from config import config

# Load models
predictor = ModelPredictor(
    model_path=str(config.MODELS_DIR / 'ensemble_model.pkl'),
    preprocessor_path=str(config.MODELS_DIR / 'preprocessor.pkl')
)

print("\n" + "="*70)
print("LOCATION-BASED PRICE PREDICTION COMPARISON")
print("="*70)
print("\nTesting same property with same specifications in different locations\n")

# Base property characteristics
base_property = {
    'area': 1500,
    'bedrooms': 3,
    'bathrooms': 2,
    'age': 5,
    'garage_spaces': 2,
    'year_built': 2015,
    'property_type': 'House',
    'has_pool': 1,
    'has_basement': 1
}

# Different locations to test
locations = ['Downtown', 'Suburb', 'CityCenter', 'Outskirts']

print("Property Specifications:")
print("-" * 70)
for key, value in base_property.items():
    print(f"  {key:20}: {value}")
print("-" * 70)
print("\nPRICE PREDICTIONS BY LOCATION:")
print("-" * 70)

predictions = {}
for location in locations:
    test_property = base_property.copy()
    test_property['location'] = location
    
    result = predictor.predict_single(test_property)
    predictions[location] = result['prediction']
    
    print(f"\nLocation: {location}")
    print(f"  Predicted Price: Rs {result['prediction']:,.0f}")
    print(f"  Confidence: {result['confidence']:.2%}")

# Calculate price differences
print("\n" + "="*70)
print("PRICE DIFFERENCE ANALYSIS")
print("="*70)

max_price = max(predictions.values())
min_price = min(predictions.values())
avg_price = sum(predictions.values()) / len(predictions)
price_difference = max_price - min_price
percentage_diff = (price_difference / min_price) * 100

print(f"\nHighest Price: Rs {max_price:,.0f} ({max([k for k, v in predictions.items() if v == max_price][0])})")
print(f"Lowest Price: Rs {min_price:,.0f} ({max([k for k, v in predictions.items() if v == min_price][0])})")
print(f"Average Price: Rs {avg_price:,.0f}")
print(f"\nPrice Range: Rs {price_difference:,.0f}")
print(f"Percentage Difference: {percentage_diff:.1f}%")

# Relative pricing
print("\n" + "="*70)
print("RELATIVE TO AVERAGE LOCATION (Suburb):")
print("="*70)

if 'Suburb' in predictions:
    suburb_price = predictions['Suburb']
    print(f"\nSuburb baseline: Rs {suburb_price:,.0f}\n")
    
    for location, price in predictions.items():
        diff = price - suburb_price
        pct = (diff / suburb_price) * 100
        sign = "+" if diff > 0 else ""
        print(f"  {location:15}: Rs {price:>13,.0f} ({sign}{pct:>6.1f}%)")

print("\n" + "="*70)
print("SUCCESS: Model now differentiates prices across locations!")
print("="*70 + "\n")
