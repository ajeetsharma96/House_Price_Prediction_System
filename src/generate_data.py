"""
Generate sample house price dataset
"""
import pandas as pd
import numpy as np
from pathlib import Path


def generate_sample_dataset(n_samples=1000, random_state=42):
    """
    Generate synthetic house price dataset
    
    Args:
        n_samples: Number of samples to generate
        random_state: Random seed
        
    Returns:
        DataFrame: Generated dataset
    """
    np.random.seed(random_state)
    
    # Generate features
    data = {
        'area': np.random.uniform(800, 5000, n_samples),
        'bedrooms': np.random.choice([1, 2, 3, 4, 5], n_samples),
        'bathrooms': np.random.choice([1, 1.5, 2, 2.5, 3], n_samples),
        'age': np.random.uniform(0, 50, n_samples),
        'garage_spaces': np.random.choice([0, 1, 2, 3], n_samples),
        'year_built': np.random.uniform(1970, 2024, n_samples),
        'location': np.random.choice(['Downtown', 'Suburb', 'CityCenter', 'Outskirts'], n_samples),
        'property_type': np.random.choice(['House', 'Apartment', 'Condo'], n_samples),
        'has_pool': np.random.choice([0, 1], n_samples),
        'has_basement': np.random.choice([0, 1], n_samples)
    }
    
    df = pd.DataFrame(data)
    
    # Generate target (price) with realistic relationship
    base_price = 5000000  # Base price
    
    # Area contribution (main driver)
    price = base_price + (df['area'] * 3000)
    
    # Bedroom contribution
    price += df['bedrooms'] * 800000
    
    # Bathroom contribution
    price += df['bathrooms'] * 600000
    
    # Location contribution
    location_multiplier = df['location'].map({
        'CityCenter': 1.3,
        'Downtown': 1.15,
        'Suburb': 0.9,
        'Outskirts': 0.7
    })
    price *= location_multiplier
    
    # Property type contribution
    property_multiplier = df['property_type'].map({
        'House': 1.1,
        'Condo': 0.95,
        'Apartment': 0.8
    })
    price *= property_multiplier
    
    # Age depreciation (2% per year)
    price *= (0.98 ** df['age'])
    
    # Amenities
    price += df['has_pool'] * 500000
    price += df['has_basement'] * 300000
    price += df['garage_spaces'] * 200000
    
    # Add some noise
    noise = np.random.normal(0, price.mean() * 0.1, n_samples)
    price = price + noise
    
    # Ensure positive prices
    price = np.maximum(price, 500000)
    
    df['price'] = price.round(0)
    
    return df


def save_sample_data(output_path='data/house_data.csv', n_samples=1000):
    """
    Generate and save sample dataset
    
    Args:
        output_path: Where to save the CSV
        n_samples: Number of samples to generate
    """
    df = generate_sample_dataset(n_samples=n_samples)
    
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    
    print(f"Sample dataset generated: {output_path}")
    print(f"Shape: {df.shape}")
    print(f"\nFirst few rows:")
    print(df.head())
    print(f"\nStatistics:")
    print(df.describe())
    
    return output_path


if __name__ == '__main__':
    save_sample_data(n_samples=1000)
