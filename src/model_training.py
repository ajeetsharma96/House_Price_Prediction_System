"""
Model training and evaluation module
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, VotingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, mean_absolute_percentage_error
from sklearn.pipeline import Pipeline
import pickle
import logging
from pathlib import Path
from datetime import datetime

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class MLModelTrainer:
    """
    Train and evaluate multiple ML models
    """
    
    def __init__(self, random_state=42):
        """
        Initialize trainer
        
        Args:
            random_state: Random seed for reproducibility
        """
        self.random_state = random_state
        self.models = {}
        self.trained_models = {}
        self.results = {}
        self.best_model = None
        self.best_model_name = None
        
    def initialize_models(self, algorithms_config):
        """
        Initialize models from configuration
        
        Args:
            algorithms_config: Dictionary with algorithm configurations
        """
        for algo_name, algo_info in algorithms_config.items():
            try:
                if algo_name == 'random_forest':
                    self.models[algo_name] = RandomForestRegressor(**algo_info['params'])
                elif algo_name == 'gradient_boosting':
                    self.models[algo_name] = GradientBoostingRegressor(**algo_info['params'])
                elif algo_name == 'xgboost':
                    try:
                        from xgboost import XGBRegressor
                        self.models[algo_name] = XGBRegressor(**algo_info['params'])
                    except ImportError:
                        logger.warning("XGBoost not installed, skipping XGBRegressor")
                        continue
            except Exception as e:
                logger.error(f"Error initializing {algo_name}: {e}")
        
        logger.info(f"Initialized {len(self.models)} models: {list(self.models.keys())}")
    
    def train_models(self, X_train, y_train, X_test=None, y_test=None):
        """
        Train all models
        
        Args:
            X_train: Training features
            y_train: Training target
            X_test: Test features (optional)
            y_test: Test target (optional)
            
        Returns:
            dict: Training results
        """
        logger.info(f"Starting model training on {len(X_train)} samples")
        
        for model_name, model in self.models.items():
            logger.info(f"Training {model_name}...")
            
            # Train model
            model.fit(X_train, y_train)
            self.trained_models[model_name] = model
            
            # Cross-validation
            cv_scores = cross_val_score(
                model, X_train, y_train, 
                cv=5, 
                scoring='r2',
                n_jobs=-1
            )
            
            # Predictions
            y_pred_train = model.predict(X_train)
            
            # Store results
            self.results[model_name] = {
                'model': model,
                'cv_score_mean': cv_scores.mean(),
                'cv_score_std': cv_scores.std(),
                'train_r2': r2_score(y_train, y_pred_train),
                'train_mae': mean_absolute_error(y_train, y_pred_train)
            }
            
            # Test evaluation if provided
            if X_test is not None and y_test is not None:
                y_pred_test = model.predict(X_test)
                self.results[model_name].update({
                    'test_r2': r2_score(y_test, y_pred_test),
                    'test_mae': mean_absolute_error(y_test, y_pred_test),
                    'test_rmse': np.sqrt(mean_squared_error(y_test, y_pred_test)),
                    'test_mape': mean_absolute_percentage_error(y_test, y_pred_test)
                })
            
            logger.info(f"{model_name} - CV R²: {cv_scores.mean():.4f} (±{cv_scores.std():.4f})")
        
        # Select best model
        self._select_best_model()
        
        return self.results
    
    def _select_best_model(self):
        """Select best model based on R² score"""
        if not self.results:
            raise ValueError("No trained models available")
        
        # Use test R² if available, otherwise CV score
        best_score = -np.inf
        for model_name, metrics in self.results.items():
            score = metrics.get('test_r2', metrics.get('cv_score_mean', -np.inf))
            if score > best_score:
                best_score = score
                self.best_model_name = model_name
        
        self.best_model = self.trained_models[self.best_model_name]
        logger.info(f"Best model selected: {self.best_model_name} (R²: {best_score:.4f})")
    
    def get_model_comparison(self):
        """
        Get comparison of all models
        
        Returns:
            DataFrame: Model comparison metrics
        """
        comparison_data = []
        
        for model_name, metrics in self.results.items():
            comparison_data.append({
                'Model': model_name,
                'CV R² Mean': metrics.get('cv_score_mean', None),
                'CV R² Std': metrics.get('cv_score_std', None),
                'Train R²': metrics.get('train_r2', None),
                'Train MAE': metrics.get('train_mae', None),
                'Test R²': metrics.get('test_r2', None),
                'Test MAE': metrics.get('test_mae', None),
                'Test RMSE': metrics.get('test_rmse', None),
                'Test MAPE': metrics.get('test_mape', None)
            })
        
        return pd.DataFrame(comparison_data)
    
    def get_feature_importance(self, model_name=None, top_n=10):
        """
        Extract feature importance from tree-based models
        
        Args:
            model_name: Name of model (uses best if not specified)
            top_n: Number of top features to return
            
        Returns:
            DataFrame: Feature importance ranking
        """
        if model_name is None:
            model_name = self.best_model_name
        
        model = self.trained_models.get(model_name)
        if model is None:
            raise ValueError(f"Model {model_name} not trained")
        
        if not hasattr(model, 'feature_importances_'):
            logger.warning(f"{model_name} doesn't support feature importance extraction")
            return None
        
        importance_df = pd.DataFrame({
            'feature': range(len(model.feature_importances_)),
            'importance': model.feature_importances_
        }).sort_values('importance', ascending=False).head(top_n)
        
        return importance_df
    
    def save_model(self, model_name=None, output_path=None):
        """
        Save trained model to disk
        
        Args:
            model_name: Name of model to save (uses best if not specified)
            output_path: Path to save model
            
        Returns:
            str: Path where model was saved
        """
        if model_name is None:
            model_name = self.best_model_name
        
        model = self.trained_models.get(model_name)
        if model is None:
            raise ValueError(f"Model {model_name} not trained")
        
        if output_path is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_path = f"models/{model_name}_model_{timestamp}.pkl"
        
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'wb') as f:
            pickle.dump(model, f)
        
        logger.info(f"Model {model_name} saved to {output_path}")
        return output_path
    
    def load_model(self, model_path):
        """
        Load model from disk
        
        Args:
            model_path: Path to saved model
            
        Returns:
            Loaded model object
        """
        with open(model_path, 'rb') as f:
            model = pickle.load(f)
        
        logger.info(f"Model loaded from {model_path}")
        return model
    
    def train_ensemble(self, X_train, y_train, X_test=None, y_test=None, top_n=2):
        """
        Create ensemble of top performing models
        
        Args:
            X_train: Training features
            y_train: Training target
            X_test: Test features (optional)
            y_test: Test target (optional)
            top_n: Number of top models to ensemble
            
        Returns:
            VotingRegressor: Ensemble model
        """
        # Train individual models first if not already trained
        if not self.trained_models:
            self.train_models(X_train, y_train, X_test, y_test)
        
        # Get top models by R² score
        top_models = sorted(
            self.results.items(), 
            key=lambda x: x[1].get('test_r2', x[1].get('cv_score_mean', -np.inf)), 
            reverse=True
        )[:top_n]
        
        # Create voting ensemble
        estimators = [
            (name, self.trained_models[name]) 
            for name, _ in top_models
        ]
        
        ensemble = VotingRegressor(estimators=estimators, n_jobs=-1)
        ensemble.fit(X_train, y_train)
        
        # Evaluate ensemble
        y_pred_train = ensemble.predict(X_train)
        ensemble_results = {
            'ensemble': {
                'model': ensemble,
                'cv_score_mean': np.mean([metrics.get('cv_score_mean', -np.inf) for _ , metrics in top_models]),
                'cv_score_std': np.mean([metrics.get('cv_score_std', 0) for _ , metrics in top_models]),
                'train_r2': r2_score(y_train, y_pred_train),
                'train_mae': mean_absolute_error(y_train, y_pred_train)
            }
        }
        
        if X_test is not None and y_test is not None:
            y_pred_test = ensemble.predict(X_test)
            ensemble_results['ensemble'].update({
                'test_r2': r2_score(y_test, y_pred_test),
                'test_mae': mean_absolute_error(y_test, y_pred_test),
                'test_rmse': np.sqrt(mean_squared_error(y_test, y_pred_test))
            })
        
        self.trained_models['ensemble'] = ensemble
        self.results['ensemble'] = ensemble_results['ensemble']
        self.best_model = ensemble
        self.best_model_name = 'ensemble'
        
        logger.info(f"Ensemble model created from top {top_n} models")
        return ensemble


def evaluate_model(y_true, y_pred):
    """
    Comprehensive model evaluation
    
    Args:
        y_true: True target values
        y_pred: Predicted values
        
    Returns:
        dict: All evaluation metrics
    """
    metrics = {
        'mae': mean_absolute_error(y_true, y_pred),
        'rmse': np.sqrt(mean_squared_error(y_true, y_pred)),
        'r2': r2_score(y_true, y_pred),
        'mape': mean_absolute_percentage_error(y_true, y_pred)
    }
    
    # Calculate residuals
    residuals = y_true - y_pred
    metrics['residual_mean'] = np.mean(residuals)
    metrics['residual_std'] = np.std(residuals)
    
    return metrics


def print_evaluation_report(model_name, metrics):
    """
    Print formatted evaluation report
    
    Args:
        model_name: Name of the model
        metrics: Dictionary of evaluation metrics
    """
    report = f"""
    ═══════════════════════════════════════════════════
    MODEL EVALUATION REPORT: {model_name}
    ═══════════════════════════════════════════════════
    
    📊 PERFORMANCE METRICS:
    • Mean Absolute Error (MAE):        Rs {metrics['mae']:,.2f}
    • Root Mean Squared Error (RMSE):   Rs {metrics['rmse']:,.2f}
    • R² Score:                         {metrics['r2']:.4f}
    • Mean Absolute Percentage Error:   {metrics['mape']:.2f}%
    
    📈 RESIDUAL ANALYSIS:
    • Mean Residual:                    {metrics['residual_mean']:,.2f}
    • Std Dev Residual:                 {metrics['residual_std']:,.2f}
    ═══════════════════════════════════════════════════
    """
    print(report)
