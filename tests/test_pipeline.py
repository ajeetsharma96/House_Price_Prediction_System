"""
Unit tests for ML pipeline
"""
import unittest
import numpy as np
import pandas as pd
import sys
from pathlib import Path
import tempfile

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))
sys.path.insert(0, str(Path(__file__).parent.parent / 'config'))

from data_preprocessing import DataPreprocessor, FeatureEngineer, load_and_clean_data
from model_training import MLModelTrainer, evaluate_model
from model_inference import ModelPredictor, validate_input
import config


class TestDataPreprocessing(unittest.TestCase):
    """Test data preprocessing module"""
    
    def setUp(self):
        """Set up test data"""
        self.X = pd.DataFrame({
            'area': [1000, 1500, 2000],
            'bedrooms': [2, 3, 4],
            'bathrooms': [1, 2, 2],
            'age': [5, 10, 15],
            'location': ['Downtown', 'Suburb', 'Downtown'],
            'property_type': ['House', 'Apartment', 'House']
        })
    
    def test_preprocessor_initialization(self):
        """Test preprocessor initialization"""
        preprocessor = DataPreprocessor(
            config.NUMERIC_FEATURES,
            config.CATEGORICAL_FEATURES
        )
        self.assertIsNotNone(preprocessor)
    
    def test_preprocessor_fit(self):
        """Test preprocessor fitting"""
        preprocessor = DataPreprocessor(
            ['area', 'bedrooms', 'bathrooms', 'age'],
            ['location', 'property_type']
        )
        preprocessor.fit(self.X)
        self.assertIsNotNone(preprocessor.feature_names)
    
    def test_preprocessor_transform(self):
        """Test preprocessor transformation"""
        preprocessor = DataPreprocessor(
            ['area', 'bedrooms', 'bathrooms', 'age'],
            ['location', 'property_type']
        )
        preprocessor.fit(self.X)
        X_transformed = preprocessor.transform(self.X)
        self.assertEqual(X_transformed.shape[0], self.X.shape[0])
    
    def test_feature_engineer_interactions(self):
        """Test interaction feature generation"""
        df_enhanced = FeatureEngineer.add_interaction_features(
            self.X,
            ['area', 'bedrooms', 'bathrooms']
        )
        self.assertGreater(df_enhanced.shape[1], self.X.shape[1])


class TestModelTraining(unittest.TestCase):
    """Test model training module"""
    
    def setUp(self):
        """Set up test data"""
        np.random.seed(42)
        self.X_train = pd.DataFrame(
            np.random.randn(100, 5),
            columns=['f1', 'f2', 'f3', 'f4', 'f5']
        )
        self.y_train = np.random.randn(100) * 1000000 + 5000000
    
    def test_trainer_initialization(self):
        """Test model trainer initialization"""
        trainer = MLModelTrainer()
        self.assertIsNotNone(trainer)
    
    def test_trainer_model_initialization(self):
        """Test model initialization"""
        trainer = MLModelTrainer()
        trainer.initialize_models(config.ALGORITHMS)
        self.assertGreater(len(trainer.models), 0)
    
    def test_evaluate_model(self):
        """Test model evaluation"""
        y_true = np.array([1000000, 2000000, 3000000])
        y_pred = np.array([1100000, 2050000, 2950000])
        
        metrics = evaluate_model(y_true, y_pred)
        
        self.assertIn('mae', metrics)
        self.assertIn('rmse', metrics)
        self.assertIn('r2', metrics)
        self.assertGreater(metrics['mae'], 0)


class TestModelInference(unittest.TestCase):
    """Test model inference module"""
    
    def test_input_validation(self):
        """Test input validation"""
        input_data = {
            'area': 1500,
            'bedrooms': 3,
            'bathrooms': 2,
            'age': 5,
            'location': 'Downtown',
            'property_type': 'House'
        }
        
        is_valid, cleaned, errors = validate_input(
            input_data,
            config.NUMERIC_FEATURES[:4],
            ['location', 'property_type']
        )
        
        # Should fail due to missing features
        self.assertFalse(is_valid)
    
    def test_input_validation_success(self):
        """Test successful input validation"""
        input_data = {
            'area': 1500,
            'bedrooms': 3,
            'bathrooms': 2,
            'age': 5,
            'location': 'Downtown',
            'property_type': 'House'
        }
        
        is_valid, cleaned, errors = validate_input(
            input_data,
            ['area', 'bedrooms', 'bathrooms', 'age'],
            ['location', 'property_type']
        )
        
        self.assertTrue(is_valid)
        self.assertEqual(len(errors), 0)


class TestIntegration(unittest.TestCase):
    """Integration tests for ML pipeline"""
    
    def test_end_to_end_pipeline(self):
        """Test complete ML pipeline"""
        # Generate data
        np.random.seed(42)
        X = pd.DataFrame(
            np.random.randn(50, 4),
            columns=['f1', 'f2', 'f3', 'f4']
        )
        y = np.random.randn(50) * 1000000 + 5000000
        
        # Train model
        from sklearn.ensemble import RandomForestRegressor
        model = RandomForestRegressor(n_estimators=10, random_state=42)
        model.fit(X, y)
        
        # Make prediction
        y_pred = model.predict(X)
        
        # Evaluate
        metrics = evaluate_model(y, y_pred)
        
        self.assertGreater(metrics['r2'], 0)
        self.assertGreater(metrics['mae'], 0)


def run_tests():
    """Run all tests"""
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    
    suite.addTests(loader.loadTestsFromTestCase(TestDataPreprocessing))
    suite.addTests(loader.loadTestsFromTestCase(TestModelTraining))
    suite.addTests(loader.loadTestsFromTestCase(TestModelInference))
    suite.addTests(loader.loadTestsFromTestCase(TestIntegration))
    
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    return result.wasSuccessful()


if __name__ == '__main__':
    run_tests()
