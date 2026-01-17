"""
Table-to-Text Generation Module

This module provides functionality to convert structured tabular data into natural language text
using state-of-the-art transformer models. It supports various data formats and provides
flexible text generation capabilities.
"""

import logging
import json
from typing import Dict, List, Optional, Union, Any
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import torch
from transformers import (
    AutoTokenizer, 
    AutoModelForSeq2SeqLM, 
    pipeline,
    Pipeline
)
from datasets import Dataset
import evaluate

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class TableToTextConfig:
    """Configuration class for Table-to-Text generation."""
    model_name: str = "t5-small"
    max_length: int = 100
    num_return_sequences: int = 1
    temperature: float = 0.7
    do_sample: bool = True
    device: str = "auto"


class TableToTextGenerator:
    """
    A modern table-to-text generation class using transformer models.
    
    This class provides methods to convert tabular data into natural language text
    using state-of-the-art sequence-to-sequence models.
    """
    
    def __init__(self, config: Optional[TableToTextConfig] = None):
        """
        Initialize the Table-to-Text generator.
        
        Args:
            config: Configuration object for the generator
        """
        self.config = config or TableToTextConfig()
        self.tokenizer = None
        self.model = None
        self.pipeline = None
        self.metrics = {}
        
        self._load_model()
    
    def _load_model(self) -> None:
        """Load the transformer model and tokenizer."""
        try:
            logger.info(f"Loading model: {self.config.model_name}")
            
            # Load tokenizer and model
            self.tokenizer = AutoTokenizer.from_pretrained(self.config.model_name)
            self.model = AutoModelForSeq2SeqLM.from_pretrained(self.config.model_name)
            
            # Create pipeline
            self.pipeline = pipeline(
                "text2text-generation",
                model=self.model,
                tokenizer=self.tokenizer,
                device=self.config.device
            )
            
            logger.info("Model loaded successfully")
            
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            raise
    
    def format_table_as_text(self, data: Union[Dict, pd.DataFrame, List[Dict]]) -> str:
        """
        Convert tabular data into a text prompt for the model.
        
        Args:
            data: Tabular data in various formats (dict, DataFrame, or list of dicts)
            
        Returns:
            Formatted text string ready for model input
        """
        if isinstance(data, dict):
            # Handle simple dictionary format
            if all(isinstance(v, list) for v in data.values()):
                # Multi-row data
                rows = []
                for i in range(len(next(iter(data.values())))):
                    row_data = {k: v[i] for k, v in data.items()}
                    rows.append(self._format_row(row_data))
                return " ".join(rows)
            else:
                # Single row data
                return self._format_row(data)
        
        elif isinstance(data, pd.DataFrame):
            # Handle pandas DataFrame
            rows = []
            for _, row in data.iterrows():
                rows.append(self._format_row(row.to_dict()))
            return " ".join(rows)
        
        elif isinstance(data, list):
            # Handle list of dictionaries
            rows = []
            for row in data:
                rows.append(self._format_row(row))
            return " ".join(rows)
        
        else:
            raise ValueError(f"Unsupported data type: {type(data)}")
    
    def _format_row(self, row_data: Dict[str, Any]) -> str:
        """Format a single row of data into text."""
        formatted_items = []
        for key, value in row_data.items():
            formatted_items.append(f"{key}: {value}")
        return ", ".join(formatted_items)
    
    def generate_text(self, 
                     data: Union[Dict, pd.DataFrame, List[Dict]], 
                     prompt_template: Optional[str] = None) -> List[str]:
        """
        Generate text from tabular data.
        
        Args:
            data: Tabular data to convert to text
            prompt_template: Optional custom prompt template
            
        Returns:
            List of generated text sequences
        """
        try:
            # Format the data as text
            formatted_data = self.format_table_as_text(data)
            
            # Create input prompt
            if prompt_template:
                input_text = prompt_template.format(data=formatted_data)
            else:
                input_text = f"Convert this data to natural language: {formatted_data}"
            
            logger.info(f"Generating text for input: {input_text[:100]}...")
            
            # Generate text using the pipeline
            results = self.pipeline(
                input_text,
                max_length=self.config.max_length,
                num_return_sequences=self.config.num_return_sequences,
                temperature=self.config.temperature,
                do_sample=self.config.do_sample
            )
            
            # Extract generated text
            generated_texts = [result['generated_text'] for result in results]
            
            logger.info(f"Generated {len(generated_texts)} text sequences")
            return generated_texts
            
        except Exception as e:
            logger.error(f"Error generating text: {e}")
            raise
    
    def evaluate_generation(self, 
                           generated_texts: List[str], 
                           reference_texts: List[str]) -> Dict[str, float]:
        """
        Evaluate the quality of generated text using various metrics.
        
        Args:
            generated_texts: List of generated text sequences
            reference_texts: List of reference text sequences
            
        Returns:
            Dictionary of evaluation metrics
        """
        try:
            # Load evaluation metrics
            rouge = evaluate.load("rouge")
            bleu = evaluate.load("bleu")
            
            # Calculate ROUGE scores
            rouge_scores = rouge.compute(
                predictions=generated_texts,
                references=reference_texts
            )
            
            # Calculate BLEU scores
            bleu_scores = bleu.compute(
                predictions=generated_texts,
                references=reference_texts
            )
            
            # Combine metrics
            self.metrics = {
                'rouge1': rouge_scores['rouge1'],
                'rouge2': rouge_scores['rouge2'],
                'rougeL': rouge_scores['rougeL'],
                'bleu': bleu_scores['bleu']
            }
            
            logger.info(f"Evaluation metrics: {self.metrics}")
            return self.metrics
            
        except Exception as e:
            logger.error(f"Error evaluating generation: {e}")
            return {}
    
    def save_model(self, output_dir: str) -> None:
        """Save the model and tokenizer to disk."""
        try:
            output_path = Path(output_dir)
            output_path.mkdir(parents=True, exist_ok=True)
            
            self.model.save_pretrained(output_path)
            self.tokenizer.save_pretrained(output_path)
            
            # Save configuration
            config_dict = {
                'model_name': self.config.model_name,
                'max_length': self.config.max_length,
                'num_return_sequences': self.config.num_return_sequences,
                'temperature': self.config.temperature,
                'do_sample': self.config.do_sample,
                'device': self.config.device
            }
            
            with open(output_path / 'config.json', 'w') as f:
                json.dump(config_dict, f, indent=2)
            
            logger.info(f"Model saved to {output_path}")
            
        except Exception as e:
            logger.error(f"Error saving model: {e}")
            raise
    
    def load_model(self, model_path: str) -> None:
        """Load a saved model from disk."""
        try:
            model_path = Path(model_path)
            
            self.tokenizer = AutoTokenizer.from_pretrained(model_path)
            self.model = AutoModelForSeq2SeqLM.from_pretrained(model_path)
            
            self.pipeline = pipeline(
                "text2text-generation",
                model=self.model,
                tokenizer=self.tokenizer,
                device=self.config.device
            )
            
            # Load configuration
            config_file = model_path / 'config.json'
            if config_file.exists():
                with open(config_file, 'r') as f:
                    config_dict = json.load(f)
                    self.config = TableToTextConfig(**config_dict)
            
            logger.info(f"Model loaded from {model_path}")
            
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            raise


def create_sample_data() -> Dict[str, List]:
    """
    Create sample tabular data for demonstration.
    
    Returns:
        Dictionary containing sample sales data
    """
    return {
        'product': ['Product A', 'Product B', 'Product C', 'Product D'],
        'sales': [5000, 7000, 3000, 4500],
        'profit': [1500, 2000, 1000, 1350],
        'region': ['North', 'South', 'East', 'West'],
        'quarter': ['Q1', 'Q1', 'Q1', 'Q1']
    }


def main():
    """Main function to demonstrate the Table-to-Text generator."""
    # Create configuration
    config = TableToTextConfig(
        model_name="t5-small",
        max_length=150,
        num_return_sequences=2,
        temperature=0.8
    )
    
    # Initialize generator
    generator = TableToTextGenerator(config)
    
    # Create sample data
    sample_data = create_sample_data()
    
    # Generate text
    generated_texts = generator.generate_text(sample_data)
    
    # Display results
    print("Sample Data:")
    for i, (product, sales, profit) in enumerate(zip(
        sample_data['product'], 
        sample_data['sales'], 
        sample_data['profit']
    )):
        print(f"  {product}: {sales} units, ${profit} profit")
    
    print("\nGenerated Text:")
    for i, text in enumerate(generated_texts, 1):
        print(f"  {i}. {text}")
    
    # Save model
    generator.save_model("models/table_to_text_model")


if __name__ == "__main__":
    main()
