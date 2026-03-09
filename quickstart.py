#!/usr/bin/env python
"""
Quick Start Guide for Machine Learning Fundamentals Project
Run this script to set up and start the project
"""

import sys
from pathlib import Path

def print_header(text):
    print("\n" + "="*70)
    print(f"  {text}")
    print("="*70)

def install_dependencies():
    """Install required packages"""
    print_header("STEP 1: Installing Dependencies")
    import subprocess
    try:
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "-r", "requirements.txt"],
            cwd=Path(__file__).parent
        )
        print("✓ Dependencies installed successfully")
        return True
    except Exception as e:
        print(f"✗ Error installing dependencies: {e}")
        return False

def generate_data():
    """Generate sample dataset"""
    print_header("STEP 2: Generating Sample Dataset")
    try:
        from src.generate_data import save_sample_data
        save_sample_data('data/house_data.csv', n_samples=1000)
        print("✓ Sample dataset generated")
        return True
    except Exception as e:
        print(f"✗ Error generating data: {e}")
        return False

def train_models():
    """Train ML models"""
    print_header("STEP 3: Training Machine Learning Models")
    try:
        from src.train_model import train_pipeline
        train_pipeline('data/house_data.csv', save_models=True)
        print("✓ Models trained and saved")
        return True
    except Exception as e:
        print(f"✗ Error training models: {e}")
        return False

def run_tests():
    """Run test suite"""
    print_header("STEP 4: Running Test Suite")
    try:
        from tests.test_pipeline import run_tests
        success = run_tests()
        if success:
            print("✓ All tests passed")
        return success
    except Exception as e:
        print(f"✗ Error running tests: {e}")
        return False

def start_web_app():
    """Start Flask web application"""
    print_header("STEP 5: Starting Web Application")
    print("\n🌐 Web Application Starting...")
    print("   Open your browser and visit: http://localhost:5000")
    print("\n   Press Ctrl+C to stop the server\n")
    
    try:
        from src.web_app import app
        app.run(host='127.0.0.1', port=5000, debug=False)
    except Exception as e:
        print(f"✗ Error starting web app: {e}")

def print_instructions():
    """Print usage instructions"""
    print_header("✅ PROJECT SETUP COMPLETE!")
    
    print("""
📝 QUICK START GUIDE:

1. INSTALL DEPENDENCIES:
   pip install -r requirements.txt

2. INITIALIZE PROJECT (Generate data + Train models):
   python initialize_project.py

3. START WEB APPLICATION:
   python -m src.web_app
   
   Then open: http://localhost:5000

4. RUN TESTS:
   python -m pytest tests/
   
5. EXPLORE IN JUPYTER:
   jupyter notebook notebooks/

📊 AVAILABLE NOTEBOOKS:
   • notebooks/01_exploratory_analysis.ipynb - EDA and visualization
   • notebooks/02_feature_engineering.ipynb - Pipeline demonstration
   • notebooks/03_model_training.ipynb - Training and evaluation

🔧 MAIN SCRIPTS:
   • src/train_model.py - Train models with custom data
   • src/generate_data.py - Generate sample datasets
   • src/web_app.py - Flask web application
   • initialize_project.py - One-click project initialization

📂 PROJECT STRUCTURE:
   data/          - Datasets
   models/        - Trained models and preprocessor
   notebooks/     - Jupyter notebooks
   src/           - Source code modules
   tests/         - Test suite
   config/        - Configuration files
   templates/     - HTML templates
   static/        - CSS/JS files

🚀 API ENDPOINTS:
   POST /api/predict              - Single prediction
   POST /api/batch-predict        - Batch predictions
   GET /api/model-info            - Model information
   GET /api/health                - Health check

💡 FOR MORE INFORMATION:
   See README.md for complete documentation
    """)

if __name__ == '__main__':
    print("""
╔══════════════════════════════════════════════════════════════════════╗
║                                                                      ║
║      🏠 MACHINE LEARNING FUNDAMENTALS - QUICK START                 ║
║      End-to-End ML System for House Price Prediction               ║
║                                                                      ║
╚══════════════════════════════════════════════════════════════════════╝
    """)
    
    # Check if this is first run
    if not Path('data/house_data.csv').exists():
        print("\n🔍 First-time setup detected. Running initialization...\n")
        
        if not install_dependencies():
            sys.exit(1)
        
        if not generate_data():
            sys.exit(1)
        
        if not train_models():
            sys.exit(1)
        
        if not run_tests():
            print("⚠ Some tests failed, but project is ready to use")
    
    print_instructions()
    
    # Optionally start web app
    response = input("\n🌐 Do you want to start the web application now? (y/n): ").lower()
    if response == 'y':
        start_web_app()
