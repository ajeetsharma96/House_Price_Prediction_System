import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / 'src'))
sys.path.insert(0, str(Path(__file__).parent / 'config'))

from src.generate_data import save_sample_data
import config

# Generate sample data if not exists
data_dir = config.DATA_DIR
if not (data_dir / 'house_data.csv').exists():
    print("Generating sample dataset...")
    save_sample_data(str(data_dir / 'house_data.csv'), n_samples=1000)
