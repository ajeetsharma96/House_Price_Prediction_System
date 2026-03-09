"""
Initialize project: generate data and train models
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / 'src'))
sys.path.insert(0, str(Path(__file__).parent / 'config'))

from src.generate_data import save_sample_data
from src.train_model import train_pipeline
import config


def initialize_project():
    """Initialize project by generating data and training models"""
    
    print("\n" + "="*70)
    print("🚀 INITIALIZING MACHINE LEARNING PROJECT")
    print("="*70)
    
    # Step 1: Generate sample data
    print("\n📊 Step 1: Generating sample dataset...")
    data_path = save_sample_data(
        output_path=str(config.DATA_DIR / 'house_data.csv'),
        n_samples=1000
    )
    
    # Step 2: Train models
    print("\n🤖 Step 2: Training ML models...")
    train_pipeline(data_path=data_path, save_models=True)
    
    print("\n" + "="*70)
    print("✅ PROJECT INITIALIZATION COMPLETE!")
    print("="*70)
    print("\n📁 Project Structure:")
    print("  ✓ data/ - Contains house_data.csv")
    print("  ✓ models/ - Contains trained models and preprocessor")
    print("  ✓ src/ - Contains all source code")
    print("  ✓ tests/ - Contains test suite")
    print("  ✓ notebooks/ - Jupyter notebooks for exploration")
    print("\n🌐 To start web server:")
    print("  python -m src.web_app")
    print("\n🧪 To run tests:")
    print("  python -m pytest tests/")
    print("\n📓 To explore in Jupyter:")
    print("  jupyter notebook notebooks/01_exploratory_analysis.ipynb")
    print("="*70 + "\n")


if __name__ == '__main__':
    initialize_project()
