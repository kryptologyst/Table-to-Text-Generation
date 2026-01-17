"""
Command Line Interface for Table-to-Text Generation

This module provides a CLI for easy interaction with the table-to-text
generation system from the command line.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

import pandas as pd

from src.table_to_text import TableToTextGenerator, TableToTextConfig
from src.data_utils import DatasetGenerator, DatasetManager
from src.config_manager import ConfigManager


def create_parser() -> argparse.ArgumentParser:
    """Create command line argument parser."""
    parser = argparse.ArgumentParser(
        description="Table-to-Text Generation CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Generate text from sample data
  python cli.py generate --sample sales

  # Generate text from CSV file
  python cli.py generate --input data.csv

  # Generate text with custom parameters
  python cli.py generate --sample financial --model t5-base --max-length 200

  # Create sample datasets
  python cli.py create-data --type sales --count 100

  # Evaluate generated text
  python cli.py evaluate --generated generated.json --reference reference.json
        """
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Available commands')
    
    # Generate command
    generate_parser = subparsers.add_parser('generate', help='Generate text from tabular data')
    generate_parser.add_argument('--input', '-i', help='Input CSV or JSON file')
    generate_parser.add_argument('--sample', '-s', choices=['sales', 'financial', 'sports'], 
                                help='Generate sample data')
    generate_parser.add_argument('--model', '-m', default='t5-small', 
                                help='Model name (default: t5-small)')
    generate_parser.add_argument('--max-length', '-l', type=int, default=150,
                                help='Maximum length of generated text (default: 150)')
    generate_parser.add_argument('--num-sequences', '-n', type=int, default=2,
                                help='Number of sequences to generate (default: 2)')
    generate_parser.add_argument('--temperature', '-t', type=float, default=0.8,
                                help='Sampling temperature (default: 0.8)')
    generate_parser.add_argument('--output', '-o', help='Output file for generated text')
    generate_parser.add_argument('--prompt', '-p', help='Custom prompt template')
    
    # Create data command
    create_data_parser = subparsers.add_parser('create-data', help='Create sample datasets')
    create_data_parser.add_argument('--type', '-t', choices=['sales', 'financial', 'sports', 'all'],
                                   default='all', help='Type of data to create')
    create_data_parser.add_argument('--count', '-c', type=int, default=100,
                                   help='Number of records to create')
    create_data_parser.add_argument('--output-dir', '-o', default='data',
                                   help='Output directory')
    
    # Evaluate command
    evaluate_parser = subparsers.add_parser('evaluate', help='Evaluate generated text')
    evaluate_parser.add_argument('--generated', '-g', required=True,
                                help='File containing generated texts')
    evaluate_parser.add_argument('--reference', '-r', required=True,
                                help='File containing reference texts')
    evaluate_parser.add_argument('--output', '-o', help='Output file for metrics')
    
    # Config command
    config_parser = subparsers.add_parser('config', help='Configuration management')
    config_parser.add_argument('--create', action='store_true',
                              help='Create default configuration file')
    config_parser.add_argument('--show', action='store_true',
                              help='Show current configuration')
    
    # Web command
    web_parser = subparsers.add_parser('web', help='Start web interface')
    web_parser.add_argument('--port', '-p', type=int, default=8501,
                           help='Port for web interface (default: 8501)')
    web_parser.add_argument('--host', '-h', default='localhost',
                           help='Host for web interface (default: localhost)')
    
    return parser


def generate_text_command(args) -> None:
    """Handle the generate text command."""
    # Create configuration
    config = TableToTextConfig(
        model_name=args.model,
        max_length=args.max_length,
        num_return_sequences=args.num_sequences,
        temperature=args.temperature
    )
    
    # Initialize generator
    print(f"Loading model: {args.model}")
    generator = TableToTextGenerator(config)
    
    # Get input data
    if args.sample:
        print(f"Generating {args.sample} sample data...")
        data_generator = DatasetGenerator()
        
        if args.sample == 'sales':
            sample_data = data_generator.generate_sales_data(5)
        elif args.sample == 'financial':
            sample_data = data_generator.generate_financial_data(5)
        elif args.sample == 'sports':
            sample_data = data_generator.generate_sports_data(5)
        
        # Generate text for each sample
        all_results = []
        for i, pair in enumerate(sample_data):
            print(f"Processing sample {i+1}/{len(sample_data)}...")
            texts = generator.generate_text(
                pair.table_data, 
                args.prompt
            )
            all_results.extend(texts)
    
    elif args.input:
        print(f"Loading data from {args.input}")
        
        # Load data based on file extension
        input_path = Path(args.input)
        if input_path.suffix == '.csv':
            df = pd.read_csv(input_path)
            all_results = generator.generate_text(df, args.prompt)
        elif input_path.suffix == '.json':
            with open(input_path, 'r') as f:
                data = json.load(f)
            all_results = generator.generate_text(data, args.prompt)
        else:
            print("Error: Unsupported file format. Use CSV or JSON.")
            return
    
    else:
        print("Error: Please specify either --sample or --input")
        return
    
    # Display results
    print("\nGenerated Text:")
    print("=" * 50)
    for i, text in enumerate(all_results, 1):
        print(f"{i}. {text}")
    
    # Save results if output file specified
    if args.output:
        output_data = {
            'generated_texts': all_results,
            'config': {
                'model': args.model,
                'max_length': args.max_length,
                'num_sequences': args.num_sequences,
                'temperature': args.temperature
            }
        }
        
        with open(args.output, 'w') as f:
            json.dump(output_data, f, indent=2)
        
        print(f"\nResults saved to {args.output}")


def create_data_command(args) -> None:
    """Handle the create data command."""
    print(f"Creating {args.type} data with {args.count} records...")
    
    generator = DatasetGenerator()
    manager = DatasetManager(args.output_dir)
    
    if args.type == 'sales':
        data = generator.generate_sales_data(args.count)
        manager.save_dataset(data, "sales_data.json")
    elif args.type == 'financial':
        data = generator.generate_financial_data(args.count)
        manager.save_dataset(data, "financial_data.json")
    elif args.type == 'sports':
        data = generator.generate_sports_data(args.count)
        manager.save_dataset(data, "sports_data.json")
    elif args.type == 'all':
        sales_data = generator.generate_sales_data(args.count // 3)
        financial_data = generator.generate_financial_data(args.count // 3)
        sports_data = generator.generate_sports_data(args.count // 3)
        
        manager.save_dataset(sales_data, "sales_data.json")
        manager.save_dataset(financial_data, "financial_data.json")
        manager.save_dataset(sports_data, "sports_data.json")
        
        # Create combined dataset
        combined_data = sales_data + financial_data + sports_data
        manager.save_dataset(combined_data, "combined_dataset.json")
    
    print(f"Data created successfully in {args.output_dir}/")


def evaluate_command(args) -> None:
    """Handle the evaluate command."""
    print("Loading generated and reference texts...")
    
    # Load generated texts
    with open(args.generated, 'r') as f:
        generated_data = json.load(f)
    
    # Load reference texts
    with open(args.reference, 'r') as f:
        reference_data = json.load(f)
    
    # Extract texts
    if isinstance(generated_data, list):
        generated_texts = generated_data
    else:
        generated_texts = generated_data.get('generated_texts', [])
    
    if isinstance(reference_data, list):
        reference_texts = reference_data
    else:
        reference_texts = reference_data.get('reference_texts', [])
    
    if len(generated_texts) != len(reference_texts):
        print("Error: Number of generated and reference texts must match")
        return
    
    # Initialize generator for evaluation
    config = TableToTextConfig()
    generator = TableToTextGenerator(config)
    
    # Evaluate
    print("Evaluating text quality...")
    metrics = generator.evaluate_generation(generated_texts, reference_texts)
    
    # Display results
    print("\nEvaluation Metrics:")
    print("=" * 30)
    for metric, value in metrics.items():
        print(f"{metric}: {value:.4f}")
    
    # Save results if output file specified
    if args.output:
        output_data = {
            'metrics': metrics,
            'num_samples': len(generated_texts)
        }
        
        with open(args.output, 'w') as f:
            json.dump(output_data, f, indent=2)
        
        print(f"\nMetrics saved to {args.output}")


def config_command(args) -> None:
    """Handle the config command."""
    manager = ConfigManager()
    
    if args.create:
        config = manager.load_config("default_config.yaml")
        print("Default configuration created at config/default_config.yaml")
    
    elif args.show:
        config = manager.load_config()
        print("Current Configuration:")
        print("=" * 30)
        print(json.dumps(config.to_dict(), indent=2))
    
    else:
        print("Use --create to create default config or --show to display current config")


def web_command(args) -> None:
    """Handle the web command."""
    import subprocess
    
    print(f"Starting web interface on {args.host}:{args.port}")
    print("Press Ctrl+C to stop the server")
    
    try:
        subprocess.run([
            'streamlit', 'run', 'web_app/app.py',
            '--server.port', str(args.port),
            '--server.address', args.host
        ])
    except KeyboardInterrupt:
        print("\nWeb interface stopped")
    except FileNotFoundError:
        print("Error: Streamlit not found. Please install it with: pip install streamlit")


def main():
    """Main CLI function."""
    parser = create_parser()
    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        return
    
    try:
        if args.command == 'generate':
            generate_text_command(args)
        elif args.command == 'create-data':
            create_data_command(args)
        elif args.command == 'evaluate':
            evaluate_command(args)
        elif args.command == 'config':
            config_command(args)
        elif args.command == 'web':
            web_command(args)
    
    except KeyboardInterrupt:
        print("\nOperation cancelled by user")
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
