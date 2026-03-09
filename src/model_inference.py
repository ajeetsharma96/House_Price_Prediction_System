"""
Model inference and prediction module
"""
import numpy as np
import pandas as pd
import pickle
import logging
from pathlib import Path
from typing import Union, Dict, List

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ModelPredictor:
    """
    Handle model predictions and inference
    """
    
    def __init__(self, model_path=None, preprocessor_path=None):
        """
        Initialize predictor with model and preprocessor
        
        Args:
            model_path: Path to saved model
            preprocessor_path: Path to saved preprocessor
        """
        self.model = None
        self.preprocessor = None
        
        if model_path:
            self.load_model(model_path)
        if preprocessor_path:
            self.load_preprocessor(preprocessor_path)
    
    def load_model(self, model_path):
        """
        Load trained model from disk
        
        Args:
            model_path: Path to saved model
        """
        try:
            with open(model_path, 'rb') as f:
                self.model = pickle.load(f)
            logger.info(f"Model loaded from {model_path}")
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            raise
    
    def load_preprocessor(self, preprocessor_path):
        """
        Load preprocessor from disk
        
        Args:
            preprocessor_path: Path to saved preprocessor
        """
        try:
            # Import the class first to make pickle work
            import sys
            from pathlib import Path
            project_root = Path(__file__).parent.parent
            sys.path.insert(0, str(project_root / 'src'))
            
            with open(preprocessor_path, 'rb') as f:
                self.preprocessor = pickle.load(f)
            logger.info(f"Preprocessor loaded from {preprocessor_path}")
        except Exception as e:
            logger.error(f"Error loading preprocessor: {e}")
            # Don't raise - allow predictions without preprocessor if model supports it
            self.preprocessor = None
    
    def predict_single(self, input_data: Dict) -> Dict:
        """
        Make prediction for single instance
        
        Args:
            input_data: Dictionary with feature values
            
        Returns:
            dict: Prediction result with confidence
        """
        if self.model is None:
            raise ValueError("Model not loaded")
        
        try:
            # Convert to DataFrame
            df = pd.DataFrame([input_data])
            
            # Preprocess
            if self.preprocessor:
                X = self.preprocessor.transform(df)
            else:
                X = df.values
            
            # Predict
            prediction = self.model.predict(X)[0]
            
            # Get feature importance if available
            importance = None
            if hasattr(self.model, 'feature_importances_'):
                importance = dict(zip(
                    range(len(self.model.feature_importances_)),
                    self.model.feature_importances_
                ))
            
            result = {
                'prediction': float(prediction),
                'confidence': self._calculate_confidence(prediction),
                'input': input_data,
                'feature_importance': importance
            }
            
            logger.info(f"Prediction: Rs {prediction:,.2f}")
            return result
            
        except Exception as e:
            logger.error(f"Error making prediction: {e}")
            raise
    
    def predict_batch(self, input_data: Union[pd.DataFrame, List[Dict]]) -> pd.DataFrame:
        """
        Make predictions for multiple instances
        
        Args:
            input_data: DataFrame or list of dictionaries
            
        Returns:
            DataFrame: Predictions for each instance
        """
        if self.model is None:
            raise ValueError("Model not loaded")
        
        try:
            # Convert to DataFrame if needed
            if isinstance(input_data, list):
                df = pd.DataFrame(input_data)
            else:
                df = input_data.copy()
            
            # Preprocess
            if self.preprocessor:
                X = self.preprocessor.transform(df)
            else:
                X = df.values
            
            # Predict
            predictions = self.model.predict(X)
            
            # Create results DataFrame
            results_df = df.copy()
            results_df['prediction'] = predictions
            results_df['confidence'] = results_df['prediction'].apply(
                self._calculate_confidence
            )
            
            logger.info(f"Batch predictions completed for {len(results_df)} instances")
            return results_df
            
        except Exception as e:
            logger.error(f"Error making batch predictions: {e}")
            raise
    
    def _calculate_confidence(self, prediction):
        """
        Calculate confidence score for prediction
        
        Args:
            prediction: Predicted value
            
        Returns:
            float: Confidence score (0-1)
        """
        # Simple confidence based on prediction range
        # In production, use prediction intervals or uncertainty quantification
        return min(0.95, 0.5 + abs(prediction) / (abs(prediction) + 1000000))
    
    def explain_prediction(self, input_data: Dict) -> Dict:
        """
        Generate explanation for prediction
        
        Args:
            input_data: Dictionary with feature values
            
        Returns:
            dict: Prediction with explanation
        """
        prediction = self.predict_single(input_data)
        
        explanation = {
            'prediction': prediction['prediction'],
            'input_features': input_data,
            'feature_importance': prediction['feature_importance'],
            'business_insights': self._get_business_insights(input_data, prediction['prediction'])
        }
        
        return explanation
    
    def _get_business_insights(self, input_data: Dict, prediction: float) -> List[str]:
        """
        Extract business insights from prediction
        
        Args:
            input_data: Input features
            prediction: Predicted price
            
        Returns:
            list: Business insights
        """
        insights = []
        
        if 'area' in input_data and 'bedrooms' in input_data:
            price_per_sqft = prediction / (input_data['area'] + 1)
            insights.append(f"Price per sqft: Rs {price_per_sqft:,.0f}")
        
        if 'bedrooms' in input_data:
            price_per_bed = prediction / (input_data['bedrooms'] + 1)
            insights.append(f"Price per bedroom: Rs {price_per_bed:,.0f}")
        
        if 'location' in input_data:
            insights.append(f"Location: {input_data['location']}")
        
        if 'property_type' in input_data:
            insights.append(f"Property type: {input_data['property_type']}")
        
        return insights


def validate_input(input_data: Dict, numeric_features: List, categorical_features: List) -> tuple:
    """
    Validate and clean input data
    
    Args:
        input_data: Input dictionary to validate
        numeric_features: List of numeric feature names
        categorical_features: List of categorical feature names
        
    Returns:
        tuple: (valid: bool, cleaned_data: dict, errors: list)
    """
    errors = []
    cleaned_data = input_data.copy()
    
    # Check numeric features
    for feature in numeric_features:
        if feature not in input_data:
            errors.append(f"Missing numeric feature: {feature}")
        else:
            try:
                cleaned_data[feature] = float(input_data[feature])
                if cleaned_data[feature] < 0:
                    errors.append(f"{feature} cannot be negative")
            except (ValueError, TypeError):
                errors.append(f"Invalid value for {feature}: {input_data[feature]}")
    
    # Check categorical features
    for feature in categorical_features:
        if feature not in input_data:
            errors.append(f"Missing categorical feature: {feature}")
        else:
            # Convert numeric values to proper categorical strings for boolean-like features
            if feature in ['has_pool', 'has_basement']:
                if input_data[feature] in ['0', 0, 'No', 'no', 'NO', False]:
                    cleaned_data[feature] = 'No'
                elif input_data[feature] in ['1', 1, 'Yes', 'yes', 'YES', True]:
                    cleaned_data[feature] = 'Yes'
                else:
                    errors.append(f"Invalid value for {feature}: {input_data[feature]}")
            elif not isinstance(input_data[feature], str):
                errors.append(f"{feature} must be a string")
    
    is_valid = len(errors) == 0
    return is_valid, cleaned_data, errors
