"""Test script for the Flask API"""
import requests
import json

# Test health endpoint
print("Testing /api/health...")
response = requests.get('http://localhost:5000/api/health')
print(f"Status: {response.status_code}")
print(f"Response: {response.json()}\n")

# Test options endpoint
print("Testing /api/options...")
response = requests.get('http://localhost:5000/api/options')
print(f"Status: {response.status_code}")
print(f"Response: {response.json()}\n")

# Test prediction endpoint
print("Testing /api/predict...")
data = {
    "area": 1500,
    "bedrooms": 3,
    "bathrooms": 2,
    "age": 5,
    "garage_spaces": 2,
    "year_built": 2015,
    "location": "Downtown",
    "property_type": "House",
    "has_pool": 0,
    "has_basement": 1
}
response = requests.post('http://localhost:5000/api/predict', json=data)
print(f"Status: {response.status_code}")
print(f"Response: {json.dumps(response.json(), indent=2)}\n")

# Test model info endpoint
print("Testing /api/model-info...")
response = requests.get('http://localhost:5000/api/model-info')
print(f"Status: {response.status_code}")
print(f"Response: {response.json()}\n")

