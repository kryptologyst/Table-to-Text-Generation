#!/usr/bin/env python3
"""
Example script demonstrating Table-to-Text Generation

This script shows how to use the table-to-text generation system
with various data types and configurations.
"""

import json
from pathlib import Path

from src.table_to_text import TableToTextGenerator, TableToTextConfig
from src.data_utils import DatasetGenerator, DatasetManager


def example_basic_usage():
    """Demonstrate basic usage of the table-to-text generator."""
    print("=" * 60)
    print("EXAMPLE 1: Basic Usage")
    print("=" * 60)
    
    # Create configuration
    config = TableToTextConfig(
        model_name="t5-small",
        max_length=100,
        num_return_sequences=1,
        temperature=0.7
    )
    
    # Initialize generator
    print("Loading model...")
    generator = TableToTextGenerator(config)
    
    # Sample sales data
    sales_data = {
        'product': ['Laptop', 'Smartphone', 'Tablet'],
        'sales': [5000, 7000, 3000],
        'profit': [1500, 2000, 1000],
        'region': ['North', 'South', 'East']
    }
    
    print("\nSample Data:")
    for i, (product, sales, profit, region) in enumerate(zip(
        sales_data['product'], sales_data['sales'], 
        sales_data['profit'], sales_data['region']
    )):
        print(f"  {product}: {sales} units, ${profit} profit, {region} region")
    
    # Generate text
    print("\nGenerating text...")
    generated_texts = generator.generate_text(sales_data)
    
    print("\nGenerated Text:")
    for i, text in enumerate(generated_texts, 1):
        print(f"  {i}. {text}")


def example_synthetic_data():
    """Demonstrate using synthetic data generation."""
    print("\n" + "=" * 60)
    print("EXAMPLE 2: Synthetic Data Generation")
    print("=" * 60)
    
    # Create data generator
    data_generator = DatasetGenerator(seed=42)
    
    # Generate different types of data
    print("Generating synthetic datasets...")
    sales_data = data_generator.generate_sales_data(5)
    financial_data = data_generator.generate_financial_data(3)
    sports_data = data_generator.generate_sports_data(3)
    
    # Display sample data
    print(f"\nGenerated {len(sales_data)} sales records:")
    for i, pair in enumerate(sales_data[:2], 1):
        print(f"  {i}. {pair.text_description}")
    
    print(f"\nGenerated {len(financial_data)} financial records:")
    for i, pair in enumerate(financial_data[:2], 1):
        print(f"  {i}. {pair.text_description}")
    
    print(f"\nGenerated {len(sports_data)} sports records:")
    for i, pair in enumerate(sports_data[:2], 1):
        print(f"  {i}. {pair.text_description}")


def example_custom_prompts():
    """Demonstrate using custom prompt templates."""
    print("\n" + "=" * 60)
    print("EXAMPLE 3: Custom Prompt Templates")
    print("=" * 60)
    
    # Create generator
    config = TableToTextConfig(model_name="t5-small")
    generator = TableToTextGenerator(config)
    
    # Sample financial data
    financial_data = {
        'company': 'TechCorp',
        'revenue': 10000000,
        'profit': 2000000,
        'sector': 'Technology',
        'year': 2023
    }
    
    print("Sample Data:")
    for key, value in financial_data.items():
        print(f"  {key}: {value}")
    
    # Different prompt templates
    prompts = [
        "Convert this data to natural language: {data}",
        "Summarize the financial performance: {data}",
        "Write a business report about: {data}",
        "Create a news headline for: {data}"
    ]
    
    print("\nGenerated Text with Different Prompts:")
    for i, prompt in enumerate(prompts, 1):
        print(f"\n  Prompt {i}: {prompt}")
        texts = generator.generate_text(financial_data, prompt)
        print(f"  Generated: {texts[0]}")


def example_data_management():
    """Demonstrate data management features."""
    print("\n" + "=" * 60)
    print("EXAMPLE 4: Data Management")
    print("=" * 60)
    
    # Create data generator and manager
    data_generator = DatasetGenerator(seed=42)
    data_manager = DatasetManager("example_data")
    
    # Generate and save datasets
    print("Creating and saving datasets...")
    sales_data = data_generator.generate_sales_data(10)
    financial_data = data_generator.generate_financial_data(5)
    
    data_manager.save_dataset(sales_data, "example_sales.json")
    data_manager.save_dataset(financial_data, "example_financial.json")
    
    # Create combined dataset
    combined_data = sales_data + financial_data
    data_manager.save_dataset(combined_data, "example_combined.json")
    
    # Split dataset
    train_set, val_set, test_set = data_manager.split_dataset(combined_data)
    
    print(f"Created datasets:")
    print(f"  Sales: {len(sales_data)} records")
    print(f"  Financial: {len(financial_data)} records")
    print(f"  Combined: {len(combined_data)} records")
    print(f"  Train: {len(train_set)} records")
    print(f"  Validation: {len(val_set)} records")
    print(f"  Test: {len(test_set)} records")
    
    # Load and display sample
    print("\nLoading sample data...")
    loaded_data = data_manager.load_dataset("example_sales.json")
    print(f"Loaded {len(loaded_data)} sales records")
    
    # Clean up
    import shutil
    shutil.rmtree("example_data", ignore_errors=True)
    print("Cleaned up example data directory")


def example_evaluation():
    """Demonstrate text evaluation capabilities."""
    print("\n" + "=" * 60)
    print("EXAMPLE 5: Text Evaluation")
    print("=" * 60)
    
    # Create generator
    config = TableToTextConfig(model_name="t5-small")
    generator = TableToTextGenerator(config)
    
    # Sample data
    sample_data = {
        'product': 'Laptop',
        'sales': 5000,
        'profit': 1500,
        'region': 'North'
    }
    
    # Generate multiple texts
    print("Generating multiple text variations...")
    generated_texts = generator.generate_text(sample_data)
    
    # Create reference texts (simulated)
    reference_texts = [
        "Laptop sales in North region reached 5,000 units, generating a profit of $1,500.",
        "The North region sold 5,000 laptops with a profit margin of $1,500."
    ]
    
    print(f"Generated {len(generated_texts)} texts")
    print(f"Reference texts: {len(reference_texts)}")
    
    # Evaluate (this will work if we have matching lengths)
    if len(generated_texts) == len(reference_texts):
        print("\nEvaluating text quality...")
        metrics = generator.evaluate_generation(generated_texts, reference_texts)
        
        print("\nEvaluation Metrics:")
        for metric, value in metrics.items():
            print(f"  {metric}: {value:.4f}")
    else:
        print("Skipping evaluation due to length mismatch")


def example_model_management():
    """Demonstrate model saving and loading."""
    print("\n" + "=" * 60)
    print("EXAMPLE 6: Model Management")
    print("=" * 60)
    
    # Create generator
    config = TableToTextConfig(model_name="t5-small")
    generator = TableToTextGenerator(config)
    
    # Sample data for testing
    test_data = {'product': 'Test', 'value': 100}
    
    # Generate text with original model
    print("Generating text with original model...")
    original_texts = generator.generate_text(test_data)
    print(f"Original: {original_texts[0]}")
    
    # Save model
    print("\nSaving model...")
    model_path = "example_model"
    generator.save_model(model_path)
    print(f"Model saved to {model_path}/")
    
    # Create new generator and load saved model
    print("\nLoading saved model...")
    new_generator = TableToTextGenerator(config)
    new_generator.load_model(model_path)
    
    # Generate text with loaded model
    print("Generating text with loaded model...")
    loaded_texts = new_generator.generate_text(test_data)
    print(f"Loaded: {loaded_texts[0]}")
    
    # Clean up
    import shutil
    shutil.rmtree(model_path, ignore_errors=True)
    print("Cleaned up example model directory")


def main():
    """Run all examples."""
    print("Table-to-Text Generation Examples")
    print("This script demonstrates various features of the system.")
    print("\nNote: This will download the T5-small model on first run.")
    
    try:
        example_basic_usage()
        example_synthetic_data()
        example_custom_prompts()
        example_data_management()
        example_evaluation()
        example_model_management()
        
        print("\n" + "=" * 60)
        print("All examples completed successfully!")
        print("=" * 60)
        
    except Exception as e:
        print(f"\nError running examples: {e}")
        print("Make sure all dependencies are installed:")
        print("pip install -r requirements.txt")


if __name__ == "__main__":
    main()
