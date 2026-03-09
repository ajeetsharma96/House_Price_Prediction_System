"""
Data preprocessing and feature engineering module
"""
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
import logging
from pathlib import Path

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DataPreprocessor:
    """
    Handles complete data preprocessing pipeline including
    cleaning, transformation, and feature engineering
    """
    
    def __init__(self, numeric_features, categorical_features, random_state=42):
        """
        Initialize preprocessor with feature specifications
        
        Args:
            numeric_features: List of numeric column names
            categorical_features: List of categorical column names
            random_state: Random seed for reproducibility
        """
        self.numeric_features = numeric_features
        self.categorical_features = categorical_features
        self.random_state = random_state
        self.preprocessor = None
        self.feature_names = None
        
    def build_preprocessor(self):
        """
        Build sklearn preprocessing pipeline
        
        Returns:
            ColumnTransformer: Fitted preprocessor object
        """
        # Numeric preprocessing
        numeric_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ])
        
        # Categorical preprocessing
        categorical_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
            ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
        ])
        
        # Combine preprocessors
        self.preprocessor = ColumnTransformer(
            transformers=[
                ('num', numeric_transformer, self.numeric_features),
                ('cat', categorical_transformer, self.categorical_features)
            ],
            remainder='drop'
        )
        
        return self.preprocessor
    
    def fit(self, X):
        """
        Fit the preprocessor on training data
        
        Args:
            X: Feature DataFrame
            
        Returns:
            self: Instance for method chaining
        """
        if self.preprocessor is None:
            self.build_preprocessor()
        
        self.preprocessor.fit(X)
        
        # Get feature names after transformation
        self._get_feature_names()
        logger.info(f"Preprocessor fitted. Total features: {len(self.feature_names)}")
        
        return self
    
    def transform(self, X):
        """
        Transform data using fitted preprocessor
        
        Args:
            X: Feature DataFrame
            
        Returns:
            np.ndarray: Transformed features
        """
        if self.preprocessor is None:
            raise ValueError("Preprocessor not fitted. Call fit() first.")
        
        return self.preprocessor.transform(X)
    
    def fit_transform(self, X):
        """
        Fit and transform data in one step
        
        Args:
            X: Feature DataFrame
            
        Returns:
            np.ndarray: Transformed features
        """
        self.fit(X)
        return self.transform(X)
    
    def _get_feature_names(self):
        """Extract feature names from transformers"""
        feature_names = []
        
        # Numeric features
        feature_names.extend(self.numeric_features)
        
        # Categorical features (after one-hot encoding)
        try:
            encoder = self.preprocessor.transformers_[1][1].named_steps['onehot']
            cat_names = encoder.get_feature_names_out(self.categorical_features)
            feature_names.extend(cat_names)
        except (IndexError, AttributeError):
            feature_names.extend(self.categorical_features)
        
        self.feature_names = feature_names
    
    def get_feature_names(self):
        """Get transformed feature names"""
        return self.feature_names


class FeatureEngineer:
    """
    Advanced feature engineering techniques
    """
    
    @staticmethod
    def add_interaction_features(df, numeric_features):
        """
        Create interaction features from numeric features
        
        Args:
            df: DataFrame with features
            numeric_features: List of numeric column names
            
        Returns:
            DataFrame: Data with new interaction features
        """
        df_copy = df.copy()
        
        # Create interactions between key numeric features
        if len(numeric_features) >= 2:
            # Area and bedrooms interaction (price per bedroom-sq ft)
            if 'area' in numeric_features and 'bedrooms' in numeric_features:
                df_copy['area_per_bedroom'] = df_copy['area'] / (df_copy['bedrooms'] + 1)
            
            # Bathrooms to bedrooms ratio
            if 'bedrooms' in numeric_features and 'bathrooms' in numeric_features:
                df_copy['bath_bed_ratio'] = df_copy['bathrooms'] / (df_copy['bedrooms'] + 1)
            
            # Price per square foot proxy
            if 'area' in numeric_features:
                df_copy['area_squared'] = df_copy['area'] ** 2
                df_copy['area_sqrt'] = np.sqrt(df_copy['area'])
            
            # Property age interactions
            if 'age' in numeric_features:
                df_copy['age_squared'] = df_copy['age'] ** 2
                df_copy['age_category'] = pd.cut(df_copy['age'], bins=[0, 10, 20, 50], labels=['new', 'moderate', 'old'])
        
        logger.info(f"Added interaction features. New shape: {df_copy.shape}")
        return df_copy
    
    @staticmethod
    def add_polynomial_features(df, features, degree=2):
        """
        Create polynomial features
        
        Args:
            df: DataFrame with features
            features: List of feature names for polynomial expansion
            degree: Degree of polynomial
            
        Returns:
            DataFrame: Data with polynomial features
        """
        df_copy = df.copy()
        
        for feature in features:
            if feature in df_copy.columns:
                for d in range(2, degree + 1):
                    df_copy[f'{feature}_poly_{d}'] = df_copy[feature] ** d
        
        logger.info(f"Added polynomial features. New shape: {df_copy.shape}")
        return df_copy
    
    @staticmethod
    def add_location_aware_features(df, location_col='location', area_col='area', 
                                     bedrooms_col='bedrooms', price_col=None):
        """
        Create location-aware features that help distinguish prices by location
        
        Args:
            df: DataFrame with features
            location_col: Name of location column
            area_col: Name of area column
            bedrooms_col: Name of bedrooms column
            price_col: Name of price column (for location multipliers)
            
        Returns:
            DataFrame: Data with location-aware features
        """
        df_copy = df.copy()
        
        # Location encoding and impact analysis
        if location_col in df_copy.columns:
            # Calculate location-based statistics for better feature generation
            location_stats = {}
            if price_col and price_col in df_copy.columns:
                location_stats = df_copy.groupby(location_col)[price_col].agg(['mean', 'std', 'median']).to_dict()
                
                # Add location price multiplier
                df_copy['location_price_multiplier'] = df_copy[location_col].map(
                    df_copy.groupby(location_col)[price_col].mean() / df_copy[price_col].mean()
                )
                
                # Add location premium indicator
                avg_price = df_copy[price_col].mean()
                df_copy['location_premium'] = df_copy[location_col].map(
                    df_copy.groupby(location_col)[price_col].mean()
                ) > avg_price
            
            # Location-area interaction
            if area_col in df_copy.columns:
                location_area_mean = df_copy.groupby(location_col)[area_col].mean()
                df_copy['location_typical_area'] = df_copy[location_col].map(location_area_mean)
                df_copy['area_vs_location_typical'] = df_copy[area_col] / (df_copy['location_typical_area'] + 1)
            
            # Location-bedrooms interaction
            if bedrooms_col in df_copy.columns:
                location_bed_mean = df_copy.groupby(location_col)[bedrooms_col].mean()
                df_copy['location_typical_bedrooms'] = df_copy[location_col].map(location_bed_mean)
                df_copy['bedrooms_vs_location_typical'] = df_copy[bedrooms_col] - df_copy['location_typical_bedrooms']
        
        logger.info(f"Added location-aware features. New shape: {df_copy.shape}")
        return df_copy


def load_and_clean_data(file_path):
    """
    Load and perform initial data cleaning
    
    Args:
        file_path: Path to CSV file
        
    Returns:
        DataFrame: Cleaned data
    """
    logger.info(f"Loading data from {file_path}")
    df = pd.read_csv(file_path)
    
    # Remove duplicates
    initial_rows = len(df)
    df = df.drop_duplicates()
    logger.info(f"Removed {initial_rows - len(df)} duplicate rows")
    
    # Remove rows with missing targets
    if 'price' in df.columns:
        df = df.dropna(subset=['price'])
        logger.info(f"Removed rows with missing prices")
    
    # Log missing values
    missing_values = df.isnull().sum()
    if missing_values.sum() > 0:
        logger.info("Missing values per column:\n{missing_values[missing_values > 0]}")
    
    return df


def split_features_target(df, target_column='price'):
    """
    Separate features and target variable
    
    Args:
        df: DataFrame with all data
        target_column: Name of target column
        
    Returns:
        tuple: (X, y) - Features and target
    """
    if target_column not in df.columns:
        raise ValueError(f"Target column '{target_column}' not found in DataFrame")
    
    X = df.drop(target_column, axis=1)
    y = df[target_column]
    
    logger.info(f"Data split - Features: {X.shape}, Target: {y.shape}")
    return X, y
