```markdown
# Machine Learning Fundamentals - End-to-End Project

## Project Overview

This is a comprehensive machine learning system built for house price prediction. It follows the complete ML workflow from data collection through model deployment.

## Project Structure

```
project/
├── data/                  # Datasets
├── notebooks/             # Jupyter notebooks for exploration
├── src/                   # Source code
│   ├── data_preprocessing.py    # Data cleaning and feature engineering
│   ├── model_training.py        # Model training and evaluation
│   ├── model_inference.py       # Predictions and inference
│   ├── web_app.py               # Flask web application
│   ├── train_model.py           # Training script
│   └── generate_data.py         # Data generator
├── models/                # Trained model files
├── tests/                 # Test suite
├── config/                # Configuration files
├── templates/             # HTML templates
├── static/                # CSS and JavaScript
└── README.md              # This file
```

## Technologies Used

- **Data Processing**: pandas, numpy, scikit-learn
- **Machine Learning**: scikit-learn, XGBoost, ensemble methods
- **Web Framework**: Flask
- **Experimentation**: Jupyter Notebook
- **Testing**: pytest, unittest

## Key Features

### 1. Data Preprocessing Pipeline
- Missing value handling
- Feature scaling and normalization  
- Categorical encoding (one-hot encoding)
- Interaction feature generation
- Data validation and cleaning

### 2. Machine Learning Models
- **Random Forest Regressor**: Baseline ensemble model
- **Gradient Boosting Regressor**: Boosted ensemble model
- **XGBoost Regressor**: Advanced gradient boosting
- Model comparison and selection

### 3. Model Evaluation
- Multiple metrics: MAE, RMSE, R² Score, MAPE
- Cross-validation (5-fold)
- Train/test evaluation
- Residual analysis

### 4. Feature Importance Analysis
- Model-based feature importance extraction
- Business insights from predictions
- Feature visualization

### 5. Web Interface
- Single property prediction form
- Batch prediction with CSV upload
- Model information dashboard
- Real-time predictions via REST API

### 6. Production Readiness
- Model serialization and versioning
- Input validation and error handling
- Comprehensive logging
- Modular code structure
- Test coverage

## Getting Started

### Installation

1. Install dependencies:
```bash
pip install pandas numpy scikit-learn flask xgboost jupyter
```

2. Initialize the project:
```bash
python initialize_project.py
```

This will:
- Generate sample dataset
- Train multiple ML models  
- Save trained models
- Display comprehensive training report

### Training Models

```bash
# Automatic training (with sample data)
python initialize_project.py

# Manual training with custom data
python src/train_model.py --data path/to/data.csv

# Training without saving models
python src/train_model.py --no-save
```

### Running the Web Application

```bash
python -m src.web_app
```

Then open http://localhost:5000 in your browser.

### Running Tests

```bash
python -m pytest tests/
# or
python tests/test_pipeline.py
```

## Usage Examples

### Single Prediction (Python)

```python
from src.model_inference import ModelPredictor
from sklearn.preprocessing import StandardScaler

# Load model
predictor = ModelPredictor('models/random_forest_model.pkl')

# Make prediction
input_data = {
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

result = predictor.predict_single(input_data)
print(f"Predicted Price: ₹{result['prediction']:,.0f}")
```

### Batch Prediction (Python)

```python
import pandas as pd

# Load data
df = pd.read_csv('properties.csv')

# Make batch predictions
results = predictor.predict_batch(df)

# Save results
results.to_csv('predictions.csv', index=False)
```

### API Usage (REST)

```bash
# Single prediction
curl -X POST http://localhost:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{
    "area": 1500,
    "bedrooms": 3,
    "bathrooms": 2,
    ...
  }'

# Health check
curl http://localhost:5000/api/health

# Model info
curl http://localhost:5000/api/model-info
```

## Data Format

### Input CSV Format

```csv
area,bedrooms,bathrooms,age,garage_spaces,year_built,location,property_type,has_pool,has_basement
1500,3,2,5,2,2015,Downtown,House,0,1
2000,4,3,10,3,2010,CityCenter,Apartment,1,1
```

### Features Description

**Numeric Features:**
- `area`: Property size in square feet (100-5000)
- `bedrooms`: Number of bedrooms (1-5)
- `bathrooms`: Number of bathrooms (0.5-3)
- `age`: Age of property in years (0-50)
- `garage_spaces`: Number of garage spaces (0-3)
- `year_built`: Year property was built (1900-2024)

**Categorical Features:**
- `location`: Downtown, Suburb, CityCenter, Outskirts
- `property_type`: House, Apartment, Condo
- `has_pool`: Binary (0/1)
- `has_basement`: Binary (0/1)

**Target:**
- `price`: House price in rupees

## Model Performance

### Example Results

```
═══════════════════════════════════════════════════
MODEL EVALUATION REPORT: RandomForestRegressor
═══════════════════════════════════════════════════

📊 PERFORMANCE METRICS:
• Mean Absolute Error (MAE):        ₹425,000
• Root Mean Squared Error (RMSE):   ₹550,000
• R² Score:                         0.8523
• Mean Absolute Percentage Error:   8.50%

📈 RESIDUAL ANALYSIS:
• Mean Residual:                    12,500
• Std Dev Residual:                 400,000
═══════════════════════════════════════════════════
```

## Feature Importance

Top features for price prediction:
1. Area (sqft): 45%
2. Location_CityCenter: 22%
3. Property Age: 15%
4. Bedrooms: 10%
5. Bathrooms: 8%

## Configuration

Edit `config/config.py` to customize:

```python
# Test-train split ratio
TEST_SIZE = 0.2

# Random state for reproducibility
RANDOM_STATE = 42

# Algorithm parameters
ALGORITHMS = {
    'random_forest': {...},
    'gradient_boosting': {...},
    'xgboost': {...}
}

# Web app port
FLASK_PORT = 5000
```

## Workflow Steps

### Week 1: Problem Definition & Data Preparation
1. Identify business problem (house price prediction)
2. Collect/generate dataset
3. Exploratory data analysis (EDA)
4. Data quality assessment

### Week 2: Feature Engineering & Model Selection
4. Feature creation and selection
5. Algorithm selection
6. Baseline model creation
7. Feature importance analysis

### Week 3: Model Training & Evaluation
8. Train multiple algorithms
9. Hyperparameter tuning
10. Cross-validation
11. Performance comparison

### Week 4: Model Optimization & Interpretation
12. Feature importance analysis
13. Model interpretation
14. Business insights extraction
15. Performance improvement

### Week 5: Deployment Preparation
16. Build web interface
17. Model serialization
18. API development
19. Error handling

### Week 6: Production Integration
20. Input validation
21. Comprehensive testing
22. Documentation
23. Deployment readiness

## Best Practices Implemented

✅ **Modular Code Structure**: Separation of concerns
✅ **Comprehensive Logging**: All operations tracked
✅ **Error Handling**: Robust error management
✅ **Input Validation**: Type and range checking
✅ **Code Documentation**: Docstrings and comments
✅ **Testing**: Unit and integration tests
✅ **Configuration Management**: Centralized config
✅ **Model Versioning**: Timestamped model saves
✅ **Reproducibility**: Fixed random seeds
✅ **Scalability**: Pipeline supports batch processing

## Troubleshooting

### Model not loading
- Check if model files exist in `models/` directory
- Verify the preprocessor is also saved
- Check file permissions

### Web app connection refused
- Ensure Flask is running on correct port
- Check if port 5000 is available
- Try different port in config.py

### Prediction errors
- Validate input format matches training data
- Check feature value ranges
- Ensure categorical values match training categories

## Future Enhancements

- [ ] Time series forecasting
- [ ] Real estate market analysis
- [ ] Location-based clustering
- [ ] Image-based property valuation
- [ ] Dashboard with analytics
- [ ] Mobile app interface
- [ ] Docker containerization
- [ ] Kubernetes deployment
- [ ] Model monitoring and drift detection
- [ ] A/B testing framework

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make improvements
4. Add tests for new features
5. Submit pull request

## License

MIT License - See LICENSE file

## Contact & Support

For questions or issues:
1. Check the troubleshooting section
2. Review test cases for usage examples
3. Consult the inline code documentation

---

**Last Updated**: February 16, 2026
**Status**: Production Ready ✅
```
```

