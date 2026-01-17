# Table-to-Text Generation

A production-ready system for converting structured tabular data into natural language text using state-of-the-art transformer models.

## Features

- **Modern Architecture**: Built with PyTorch, Transformers, and Hugging Face libraries
- **Multiple Data Formats**: Support for dictionaries, pandas DataFrames, and CSV/JSON files
- **Flexible Models**: Easy integration with various transformer models (T5, BART, etc.)
- **Web Interface**: User-friendly Streamlit web application
- **Comprehensive Evaluation**: Built-in metrics (ROUGE, BLEU) for text quality assessment
- **Configuration Management**: YAML-based configuration with environment variable overrides
- **Synthetic Data Generation**: Built-in tools for creating sample datasets
- **Type Safety**: Full type hints and modern Python practices
- **Testing**: Comprehensive test suite with pytest
- **Documentation**: Detailed docstrings and examples

## Table of Contents

- [Installation](#installation)
- [Quick Start](#quick-start)
- [Usage Examples](#usage-examples)
- [Web Interface](#web-interface)
- [Configuration](#configuration)
- [API Reference](#api-reference)
- [Testing](#testing)
- [Contributing](#contributing)
- [License](#license)

## 🛠️ Installation

### Prerequisites

- Python 3.8 or higher
- pip or conda package manager

### Install Dependencies

```bash
# Clone the repository
git clone https://github.com/kryptologyst/Table-to-Text-Generation.git
cd Table-to-Text-Generation

# Install dependencies
pip install -r requirements.txt
```

### Optional: Create Virtual Environment

```bash
# Create virtual environment
python -m venv venv

# Activate virtual environment
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

## Quick Start

### Basic Usage

```python
from src.table_to_text import TableToTextGenerator, TableToTextConfig

# Create configuration
config = TableToTextConfig(
    model_name="t5-small",
    max_length=150,
    num_return_sequences=2
)

# Initialize generator
generator = TableToTextGenerator(config)

# Sample data
data = {
    'product': ['Laptop', 'Smartphone', 'Tablet'],
    'sales': [5000, 7000, 3000],
    'profit': [1500, 2000, 1000]
}

# Generate text
generated_texts = generator.generate_text(data)

# Display results
for i, text in enumerate(generated_texts, 1):
    print(f"{i}. {text}")
```

### Using the Web Interface

```bash
# Start the Streamlit web application
streamlit run web_app/app.py
```

Then open your browser to `http://localhost:8501`

## Usage Examples

### Example 1: Sales Data

```python
from src.table_to_text import TableToTextGenerator, TableToTextConfig
import pandas as pd

# Create generator
config = TableToTextConfig(model_name="t5-small")
generator = TableToTextGenerator(config)

# Sales data as DataFrame
sales_df = pd.DataFrame({
    'product': ['Laptop', 'Smartphone', 'Tablet'],
    'sales': [5000, 7000, 3000],
    'profit': [1500, 2000, 1000],
    'region': ['North', 'South', 'East']
})

# Generate text
texts = generator.generate_text(sales_df)
print(texts[0])
# Output: "Laptop sales in North region reached 5,000 units, generating a profit of $1,500."
```

### Example 2: Financial Data

```python
# Financial data
financial_data = [
    {
        'company': 'TechCorp',
        'revenue': 10000000,
        'profit': 2000000,
        'sector': 'Technology',
        'year': 2023
    },
    {
        'company': 'FinanceInc',
        'revenue': 5000000,
        'profit': 1000000,
        'sector': 'Finance',
        'year': 2023
    }
]

# Generate text with custom prompt
custom_prompt = "Summarize the financial performance: {data}"
texts = generator.generate_text(financial_data, custom_prompt)
print(texts[0])
```

### Example 3: Using Synthetic Data

```python
from src.data_utils import DatasetGenerator, DatasetManager

# Generate synthetic datasets
generator = DatasetGenerator()
sales_data = generator.generate_sales_data(50)
financial_data = generator.generate_financial_data(25)

# Save datasets
manager = DatasetManager()
manager.save_dataset(sales_data, "sales_dataset.json")
manager.save_dataset(financial_data, "financial_dataset.json")

# Load and use datasets
loaded_data = manager.load_dataset("sales_dataset.json")
texts = generator.generate_text(loaded_data[0].table_data)
```

## Web Interface

The Streamlit web interface provides an intuitive way to interact with the system:

### Features:
- **Data Input**: Generate sample data or upload your own CSV/JSON files
- **Text Generation**: Configure parameters and generate text
- **Visualizations**: Interactive charts and graphs
- **Results Export**: Download generated texts as JSON

### Starting the Web App:

```bash
streamlit run web_app/app.py
```

### Web Interface Screenshots:

1. **Data Input Tab**: Generate or upload tabular data
2. **Text Generation Tab**: Configure parameters and generate text
3. **Results Tab**: View and download generated texts
4. **Visualizations Tab**: Interactive data visualizations

## Configuration

### Configuration File

Create a `config/config.yaml` file:

```yaml
model:
  model_name: "t5-small"
  max_length: 150
  num_return_sequences: 2
  temperature: 0.8
  do_sample: true
  device: "auto"
  batch_size: 1

data:
  data_dir: "data"
  train_ratio: 0.7
  val_ratio: 0.15
  test_ratio: 0.15
  max_samples: 1000
  seed: 42

logging:
  level: "INFO"
  format: "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
  file: null
  console: true

web:
  host: "localhost"
  port: 8501
  debug: false
  theme: "light"
```

### Environment Variables

Override configuration with environment variables:

```bash
export MODEL_NAME="t5-base"
export MODEL_MAX_LENGTH="200"
export MODEL_TEMPERATURE="0.9"
export LOG_LEVEL="DEBUG"
export WEB_PORT="8080"
```

## API Reference

### TableToTextGenerator

Main class for table-to-text generation.

#### Methods:

- `__init__(config: TableToTextConfig)`: Initialize the generator
- `generate_text(data, prompt_template=None)`: Generate text from tabular data
- `format_table_as_text(data)`: Convert data to text format
- `evaluate_generation(generated_texts, reference_texts)`: Evaluate text quality
- `save_model(output_dir)`: Save model to disk
- `load_model(model_path)`: Load model from disk

### DatasetGenerator

Generate synthetic datasets for training and testing.

#### Methods:

- `generate_sales_data(num_records)`: Generate sales data
- `generate_financial_data(num_records)`: Generate financial data
- `generate_sports_data(num_records)`: Generate sports data
- `create_combined_dataset()`: Create combined dataset

### DatasetManager

Manage dataset operations.

#### Methods:

- `save_dataset(dataset, filename, format)`: Save dataset to file
- `load_dataset(filename)`: Load dataset from file
- `split_dataset(dataset, train_ratio, val_ratio, test_ratio)`: Split dataset

## Testing

Run the comprehensive test suite:

```bash
# Run all tests
pytest tests/

# Run with coverage
pytest tests/ --cov=src --cov-report=html

# Run specific test file
pytest tests/test_table_to_text.py

# Run with verbose output
pytest tests/ -v
```

### Test Coverage

The test suite covers:
- Unit tests for all classes and methods
- Integration tests for end-to-end workflows
- Mock tests for external dependencies
- Configuration management tests
- Data processing tests

## 📁 Project Structure

```
table-to-text-generation/
├── src/
│   ├── table_to_text.py      # Main table-to-text generation module
│   ├── data_utils.py         # Data utilities and dataset generation
│   └── config_manager.py     # Configuration management
├── web_app/
│   └── app.py               # Streamlit web application
├── tests/
│   └── test_table_to_text.py # Comprehensive test suite
├── data/                    # Data directory (created automatically)
├── models/                  # Saved models directory
├── config/                  # Configuration files
├── requirements.txt         # Python dependencies
├── .gitignore              # Git ignore file
└── README.md               # This file
```

## 🔧 Development

### Code Style

The project follows PEP 8 style guidelines and uses:
- Type hints for all functions and methods
- Comprehensive docstrings
- Black for code formatting
- Flake8 for linting
- MyPy for type checking

### Running Linters

```bash
# Format code
black src/ tests/ web_app/

# Check linting
flake8 src/ tests/ web_app/

# Type checking
mypy src/
```

## Advanced Usage

### Custom Model Integration

```python
# Use a different model
config = TableToTextConfig(model_name="facebook/bart-base")
generator = TableToTextGenerator(config)
```

### Batch Processing

```python
# Process multiple datasets
datasets = [dataset1, dataset2, dataset3]
all_results = []

for dataset in datasets:
    results = generator.generate_text(dataset)
    all_results.extend(results)
```

### Model Fine-tuning

```python
# Save and load custom models
generator.save_model("models/my_custom_model")
generator.load_model("models/my_custom_model")
```

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

### Development Setup

```bash
# Install development dependencies
pip install -r requirements.txt

# Install pre-commit hooks
pre-commit install

# Run tests before committing
pytest tests/
```

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- [Hugging Face](https://huggingface.co/) for the Transformers library
- [Streamlit](https://streamlit.io/) for the web interface framework
- [PyTorch](https://pytorch.org/) for the deep learning framework
- The open-source community for inspiration and contributions

## Future Enhancements

- [ ] Support for more transformer models
- [ ] Advanced fine-tuning capabilities
- [ ] Multi-language support
- [ ] Real-time data processing
- [ ] API endpoint for production deployment
- [ ] Docker containerization
- [ ] Cloud deployment guides

# Table-to-Text-Generation
