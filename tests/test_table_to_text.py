"""
Test suite for Table-to-Text Generation

This module contains comprehensive tests for all components
of the table-to-text generation system.
"""

import pytest
import pandas as pd
import torch
from unittest.mock import Mock, patch
from typing import Dict, List

from table_to_text import TableToTextGenerator, TableToTextConfig
from data_utils import DatasetGenerator, DatasetManager, TableTextPair
from config_manager import AppConfig, ConfigManager


class TestTableToTextConfig:
    """Test cases for TableToTextConfig."""
    
    def test_default_config(self):
        """Test default configuration values."""
        config = TableToTextConfig()
        
        assert config.model_name == "t5-small"
        assert config.max_length == 100
        assert config.num_return_sequences == 1
        assert config.temperature == 0.7
        assert config.do_sample is True
        assert config.device == "auto"
    
    def test_custom_config(self):
        """Test custom configuration values."""
        config = TableToTextConfig(
            model_name="t5-base",
            max_length=200,
            temperature=0.9
        )
        
        assert config.model_name == "t5-base"
        assert config.max_length == 200
        assert config.temperature == 0.9


class TestTableToTextGenerator:
    """Test cases for TableToTextGenerator."""
    
    @pytest.fixture
    def mock_generator(self):
        """Create a mock generator for testing."""
        with patch('table_to_text.AutoTokenizer'), \
             patch('table_to_text.AutoModelForSeq2SeqLM'), \
             patch('table_to_text.pipeline') as mock_pipeline:
            
            mock_pipeline.return_value = Mock()
            config = TableToTextConfig()
            generator = TableToTextGenerator(config)
            return generator
    
    def test_init(self, mock_generator):
        """Test generator initialization."""
        assert mock_generator.config is not None
        assert mock_generator.pipeline is not None
    
    def test_format_table_as_text_dict(self, mock_generator):
        """Test formatting dictionary data as text."""
        data = {
            'product': ['Product A', 'Product B'],
            'sales': [100, 200],
            'profit': [50, 100]
        }
        
        result = mock_generator.format_table_as_text(data)
        
        assert isinstance(result, str)
        assert 'Product A' in result
        assert 'Product B' in result
        assert '100' in result
        assert '200' in result
    
    def test_format_table_as_text_dataframe(self, mock_generator):
        """Test formatting DataFrame as text."""
        df = pd.DataFrame({
            'product': ['Product A', 'Product B'],
            'sales': [100, 200],
            'profit': [50, 100]
        })
        
        result = mock_generator.format_table_as_text(df)
        
        assert isinstance(result, str)
        assert 'Product A' in result
        assert 'Product B' in result
    
    def test_format_table_as_text_list(self, mock_generator):
        """Test formatting list of dictionaries as text."""
        data = [
            {'product': 'Product A', 'sales': 100, 'profit': 50},
            {'product': 'Product B', 'sales': 200, 'profit': 100}
        ]
        
        result = mock_generator.format_table_as_text(data)
        
        assert isinstance(result, str)
        assert 'Product A' in result
        assert 'Product B' in result
    
    def test_generate_text(self, mock_generator):
        """Test text generation."""
        # Mock the pipeline response
        mock_generator.pipeline.return_value = [
            {'generated_text': 'This is generated text about the data.'}
        ]
        
        data = {'product': 'Product A', 'sales': 100}
        result = mock_generator.generate_text(data)
        
        assert isinstance(result, list)
        assert len(result) == 1
        assert result[0] == 'This is generated text about the data.'
    
    def test_evaluate_generation(self, mock_generator):
        """Test evaluation of generated text."""
        generated_texts = ["Generated text 1", "Generated text 2"]
        reference_texts = ["Reference text 1", "Reference text 2"]
        
        with patch('table_to_text.evaluate.load') as mock_load:
            mock_rouge = Mock()
            mock_bleu = Mock()
            
            mock_rouge.compute.return_value = {
                'rouge1': 0.8,
                'rouge2': 0.7,
                'rougeL': 0.75
            }
            
            mock_bleu.compute.return_value = {'bleu': 0.6}
            
            mock_load.side_effect = lambda x: mock_rouge if x == "rouge" else mock_bleu
            
            result = mock_generator.evaluate_generation(generated_texts, reference_texts)
            
            assert 'rouge1' in result
            assert 'rouge2' in result
            assert 'rougeL' in result
            assert 'bleu' in result


class TestDatasetGenerator:
    """Test cases for DatasetGenerator."""
    
    @pytest.fixture
    def generator(self):
        """Create a dataset generator for testing."""
        return DatasetGenerator(seed=42)
    
    def test_init(self, generator):
        """Test generator initialization."""
        assert generator is not None
    
    def test_generate_sales_data(self, generator):
        """Test sales data generation."""
        data = generator.generate_sales_data(5)
        
        assert len(data) == 5
        assert all(isinstance(pair, TableTextPair) for pair in data)
        assert all('product' in pair.table_data for pair in data)
        assert all('sales' in pair.table_data for pair in data)
        assert all('profit' in pair.table_data for pair in data)
    
    def test_generate_financial_data(self, generator):
        """Test financial data generation."""
        data = generator.generate_financial_data(3)
        
        assert len(data) == 3
        assert all(isinstance(pair, TableTextPair) for pair in data)
        assert all('company' in pair.table_data for pair in data)
        assert all('revenue' in pair.table_data for pair in data)
        assert all('profit' in pair.table_data for pair in data)
    
    def test_generate_sports_data(self, generator):
        """Test sports data generation."""
        data = generator.generate_sports_data(4)
        
        assert len(data) == 4
        assert all(isinstance(pair, TableTextPair) for pair in data)
        assert all('team' in pair.table_data for pair in data)
        assert all('wins' in pair.table_data for pair in data)
        assert all('losses' in pair.table_data for pair in data)
    
    def test_create_combined_dataset(self, generator):
        """Test combined dataset creation."""
        data = generator.create_combined_dataset()
        
        assert len(data) > 0
        assert all(isinstance(pair, TableTextPair) for pair in data)
        
        # Check that we have different data types
        data_types = set(pair.metadata.get('data_type') for pair in data)
        assert len(data_types) > 1


class TestDatasetManager:
    """Test cases for DatasetManager."""
    
    @pytest.fixture
    def manager(self, tmp_path):
        """Create a dataset manager for testing."""
        return DatasetManager(str(tmp_path))
    
    @pytest.fixture
    def sample_data(self):
        """Create sample data for testing."""
        return [
            TableTextPair(
                table_data={'product': 'A', 'sales': 100},
                text_description='Product A sold 100 units',
                metadata={'data_type': 'test'}
            ),
            TableTextPair(
                table_data={'product': 'B', 'sales': 200},
                text_description='Product B sold 200 units',
                metadata={'data_type': 'test'}
            )
        ]
    
    def test_init(self, manager):
        """Test manager initialization."""
        assert manager.data_dir.exists()
    
    def test_save_load_json(self, manager, sample_data):
        """Test saving and loading JSON datasets."""
        filename = "test_dataset.json"
        
        # Save dataset
        manager.save_dataset(sample_data, filename, "json")
        
        # Load dataset
        loaded_data = manager.load_dataset(filename)
        
        assert len(loaded_data) == len(sample_data)
        assert all(isinstance(pair, TableTextPair) for pair in loaded_data)
        assert loaded_data[0].table_data == sample_data[0].table_data
    
    def test_save_load_csv(self, manager, sample_data):
        """Test saving and loading CSV datasets."""
        filename = "test_dataset.csv"
        
        # Save dataset
        manager.save_dataset(sample_data, filename, "csv")
        
        # Load dataset
        loaded_data = manager.load_dataset(filename)
        
        assert len(loaded_data) == len(sample_data)
        assert all(isinstance(pair, TableTextPair) for pair in loaded_data)
    
    def test_split_dataset(self, manager, sample_data):
        """Test dataset splitting."""
        train, val, test = manager.split_dataset(sample_data, 0.5, 0.25, 0.25)
        
        assert len(train) + len(val) + len(test) == len(sample_data)
        assert len(train) > 0
        assert len(val) > 0
        assert len(test) > 0


class TestConfigManager:
    """Test cases for ConfigManager."""
    
    @pytest.fixture
    def manager(self, tmp_path):
        """Create a config manager for testing."""
        return ConfigManager(str(tmp_path))
    
    def test_init(self, manager):
        """Test manager initialization."""
        assert manager.config_dir.exists()
    
    def test_load_default_config(self, manager):
        """Test loading default configuration."""
        config = manager.load_config()
        
        assert isinstance(config, AppConfig)
        assert config.model.model_name == "t5-small"
        assert config.data.data_dir == "data"
    
    def test_save_load_config(self, manager):
        """Test saving and loading configuration."""
        config_dict = {
            'model': {'model_name': 't5-base', 'max_length': 200},
            'data': {'data_dir': 'custom_data'},
            'logging': {'level': 'DEBUG'},
            'web': {'port': 8080}
        }
        
        # Save configuration
        manager.save_config(config_dict, "test_config.yaml")
        
        # Load configuration
        config = manager.load_config("test_config.yaml")
        
        assert config.model.model_name == "t5-base"
        assert config.model.max_length == 200
        assert config.data.data_dir == "custom_data"
        assert config.logging.level == "DEBUG"
        assert config.web.port == 8080


class TestIntegration:
    """Integration tests."""
    
    def test_end_to_end_workflow(self):
        """Test complete end-to-end workflow."""
        # This test would require actual model loading, so we'll mock it
        with patch('table_to_text.AutoTokenizer'), \
             patch('table_to_text.AutoModelForSeq2SeqLM'), \
             patch('table_to_text.pipeline') as mock_pipeline:
            
            mock_pipeline.return_value = Mock()
            mock_pipeline.return_value.return_value = [
                {'generated_text': 'Generated text about the data'}
            ]
            
            # Create generator
            config = TableToTextConfig()
            generator = TableToTextGenerator(config)
            
            # Create sample data
            data_generator = DatasetGenerator()
            sample_data = data_generator.generate_sales_data(2)
            
            # Generate text
            results = []
            for pair in sample_data:
                texts = generator.generate_text(pair.table_data)
                results.extend(texts)
            
            assert len(results) > 0
            assert all(isinstance(text, str) for text in results)


if __name__ == "__main__":
    pytest.main([__file__])
