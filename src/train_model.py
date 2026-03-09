"""
Main training script to train and save models
"""
import sys
from pathlib import Path
import argparse

# Add paths
sys.path.insert(0, str(Path(__file__).parent / '../src'))
sys.path.insert(0, str(Path(__file__).parent / '../config'))

import pandas as pd
from sklearn.model_selection import train_test_split

from data_preprocessing import DataPreprocessor, FeatureEngineer, load_and_clean_data, split_features_target
from model_training import MLModelTrainer, print_evaluation_report
from model_inference import ModelPredictor
import config


def train_pipeline(data_path=None, save_models=True):
    """
    Complete ML training pipeline
    
    Args:
        data_path: Path to data CSV
        save_models: Whether to save trained models
    """
    
    # ==================== Data Loading ====================
    print("\n" + "="*60)
    print("PHASE 1: DATA LOADING AND CLEANING")
    print("="*60)
    
    if data_path is None:
        data_path = config.DATA_DIR / 'house_data.csv'
    
    if not Path(data_path).exists():
        print(f"ERROR: Data file not found at {data_path}")
        print("Run: python src/generate_data.py")
        return
    
    df = load_and_clean_data(data_path)
    print(f"[OK] Loaded {len(df)} samples with {df.shape[1]} features")
    print(f"Data shape: {df.shape}")
    
    # ==================== Feature Engineering ====================
    print("\n" + "="*60)
    print("PHASE 2: FEATURE ENGINEERING")
    print("="*60)
    
    # Add location-aware features (requires merged dataframe with target)
    print("Adding location-aware features...")
    df = FeatureEngineer.add_location_aware_features(
        df, 
        location_col='location',
        area_col='area',
        bedrooms_col='bedrooms',
        price_col='price'
    )
    
    # Add interaction features
    print("Adding interaction features...")
    df = FeatureEngineer.add_interaction_features(df, config.NUMERIC_FEATURES)
    
    # Add polynomial features if enabled
    if config.FEATURE_ENGINEERING.get('polynomial_features', False):
        print("Adding polynomial features...")
        df = FeatureEngineer.add_polynomial_features(
            df, 
            ['area', 'age', 'bedrooms', 'bathrooms'],
            degree=config.FEATURE_ENGINEERING.get('polynomial_degree', 2)
        )
    
    # Split features and target
    X, y = split_features_target(df, 'price')
    
    print(f"[OK] Feature engineering completed")
    print(f"Final features: {X.shape[1]}")
    
    # ==================== Data Splitting ====================
    print("\n" + "="*60)
    print("PHASE 3: DATA SPLITTING")
    print("="*60)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE
    )
    
    print(f"[OK] Train set: {X_train.shape}")
    print(f"[OK] Test set: {X_test.shape}")
    
    # ==================== Data Preprocessing ====================
    print("\n" + "="*60)
    print("PHASE 4: DATA PREPROCESSING")
    print("="*60)
    
    # Initialize and fit preprocessor
    preprocessor = DataPreprocessor(
        config.NUMERIC_FEATURES,
        config.CATEGORICAL_FEATURES,
        random_state=config.RANDOM_STATE
    )
    
    X_train_transformed = preprocessor.fit_transform(X_train)
    X_test_transformed = preprocessor.transform(X_test)
    
    print(f"[OK] Preprocessing complete")
    print(f"Transform shape: {X_train_transformed.shape}")
    
    # Save preprocessor
    import pickle
    preprocessor_path = config.MODELS_DIR / 'preprocessor.pkl'
    config.MODELS_DIR.mkdir(exist_ok=True)
    with open(preprocessor_path, 'wb') as f:
        pickle.dump(preprocessor, f)
    print(f"[OK] Preprocessor saved to {preprocessor_path}")
    
    # ==================== Model Training ====================
    print("\n" + "="*60)
    print("PHASE 5: MODEL TRAINING AND EVALUATION")
    print("="*60)
    
    trainer = MLModelTrainer(random_state=config.RANDOM_STATE)
    trainer.initialize_models(config.ALGORITHMS)
    
    results = trainer.train_models(
        X_train_transformed, y_train,
        X_test_transformed, y_test
    )
    
    # Create ensemble model for better predictions
    print("\n" + "="*60)
    print("CREATING ENSEMBLE MODEL")
    print("="*60)
    
    print("Training ensemble of top models...")
    ensemble_model = trainer.train_ensemble(
        X_train_transformed, y_train,
        X_test_transformed, y_test,
        top_n=2
    )
    
    # Display model comparison
    print("\n[INFO] MODEL COMPARISON (Including Ensemble)")
    comparison_df = trainer.get_model_comparison()
    print(comparison_df.to_string())
    
    # ==================== Feature Importance ====================
    print("\n" + "="*60)
    print("PHASE 6: FEATURE IMPORTANCE ANALYSIS")
    print("="*60)
    
    importance_df = trainer.get_feature_importance(top_n=10)
    if importance_df is not None:
        print(f"\n[INFO] TOP 10 MOST IMPORTANT FEATURES:")
        print(importance_df.to_string(index=False))
    
    # ==================== Model Evaluation ====================
    print("\n" + "="*60)
    print("PHASE 7: DETAILED MODEL EVALUATION")
    print("="*60)
    
    best_model = trainer.best_model
    y_pred_test = best_model.predict(X_test_transformed)
    
    from model_training import evaluate_model
    metrics = evaluate_model(y_test, y_pred_test)
    print_evaluation_report(trainer.best_model_name, metrics)
    
    # ==================== Model Persistence ====================
    if save_models:
        print("\n" + "="*60)
        print("PHASE 8: MODEL PERSISTENCE")
        print("="*60)
        
        print(f"Saving best model: {trainer.best_model_name}")
        model_path = trainer.save_model(output_path=str(config.MODELS_DIR / f'{trainer.best_model_name}_model.pkl'))
        print(f"[OK] Best model saved to {model_path}")
        print(f"[OK] Model type: {trainer.best_model_name}")
    
    # ==================== Sample Prediction ====================
    print("\n" + "="*60)
    print("PHASE 9: SAMPLE PREDICTION")
    print("="*60)
    
    sample_input = {
        'area': 1500,
        'bedrooms': 3,
        'bathrooms': 2,
        'age': 5,
        'garage_spaces': 2,
        'year_built': 2015,
        'location': 'Downtown',
        'property_type': 'House',
        'has_pool': 0,
        'has_basement': 1
    }
    
    print(f"\n[SAMPLE] INPUT:")
    for key, value in sample_input.items():
        print(f"  {key}: {value}")
    
    # Create prediction DataFrame
    sample_df = pd.DataFrame([sample_input])
    sample_transformed = preprocessor.transform(sample_df)
    prediction = best_model.predict(sample_transformed)[0]
    
    print(f"\n[RESULT] PREDICTION: Rs {prediction:,.0f}")
    print(f"   Price per sqft: Rs {prediction / sample_input['area']:,.0f}")
    print(f"   Price per bedroom: Rs {prediction / (sample_input['bedrooms'] + 1):,.0f}")
    
    # ==================== Summary ====================
    print("\n" + "="*60)
    print("[SUCCESS] TRAINING PIPELINE COMPLETED SUCCESSFULLY")
    print("="*60)
    print(f"\n[SUMMARY]:")
    print(f"  • Training samples: {len(X_train)}")
    print(f"  • Test samples: {len(X_test)}")
    print(f"  • Total features: {X_train_transformed.shape[1]}")
    print(f"  • Best model: {trainer.best_model_name}")
    print(f"  • Test R² Score: {metrics['r2']:.4f}")
    print(f"  • Test MAE: Rs {metrics['mae']:,.0f}")
    print(f"  • Test RMSE: Rs {metrics['rmse']:,.0f}")
    
    return trainer, preprocessor, results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train ML models for house price prediction')
    parser.add_argument('--data', type=str, help='Path to data CSV file')
    parser.add_argument('--no-save', action='store_true', help='Do not save models')
    args = parser.parse_args()
    
    train_pipeline(
        data_path=args.data,
        save_models=not args.no_save
    )
