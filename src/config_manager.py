"""
Configuration management for Table-to-Text Generation

This module provides configuration management using YAML files
and environment variables.
"""

import os
import yaml
from typing import Dict, Any, Optional
from pathlib import Path
from dataclasses import dataclass, asdict


@dataclass
class ModelConfig:
    """Model configuration parameters."""
    model_name: str = "t5-small"
    max_length: int = 150
    num_return_sequences: int = 2
    temperature: float = 0.8
    do_sample: bool = True
    device: str = "auto"
    batch_size: int = 1


@dataclass
class DataConfig:
    """Data configuration parameters."""
    data_dir: str = "data"
    train_ratio: float = 0.7
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    max_samples: int = 1000
    seed: int = 42


@dataclass
class LoggingConfig:
    """Logging configuration parameters."""
    level: str = "INFO"
    format: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    file: Optional[str] = None
    console: bool = True


@dataclass
class WebConfig:
    """Web interface configuration parameters."""
    host: str = "localhost"
    port: int = 8501
    debug: bool = False
    theme: str = "light"


@dataclass
class AppConfig:
    """Main application configuration."""
    model: ModelConfig
    data: DataConfig
    logging: LoggingConfig
    web: WebConfig
    
    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> 'AppConfig':
        """Create AppConfig from dictionary."""
        return cls(
            model=ModelConfig(**config_dict.get('model', {})),
            data=DataConfig(**config_dict.get('data', {})),
            logging=LoggingConfig(**config_dict.get('logging', {})),
            web=WebConfig(**config_dict.get('web', {}))
        )
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert AppConfig to dictionary."""
        return {
            'model': asdict(self.model),
            'data': asdict(self.data),
            'logging': asdict(self.logging),
            'web': asdict(self.web)
        }


class ConfigManager:
    """Configuration manager for loading and saving configurations."""
    
    def __init__(self, config_dir: str = "config"):
        """Initialize the configuration manager."""
        self.config_dir = Path(config_dir)
        self.config_dir.mkdir(exist_ok=True)
    
    def load_config(self, config_file: str = "config.yaml") -> AppConfig:
        """
        Load configuration from YAML file.
        
        Args:
            config_file: Name of the configuration file
            
        Returns:
            AppConfig object
        """
        config_path = self.config_dir / config_file
        
        if config_path.exists():
            with open(config_path, 'r') as f:
                config_dict = yaml.safe_load(f)
        else:
            # Create default configuration
            config_dict = self._get_default_config()
            self.save_config(config_dict, config_file)
        
        # Override with environment variables
        config_dict = self._apply_env_overrides(config_dict)
        
        return AppConfig.from_dict(config_dict)
    
    def save_config(self, config: Dict[str, Any], config_file: str = "config.yaml") -> None:
        """
        Save configuration to YAML file.
        
        Args:
            config: Configuration dictionary
            config_file: Name of the configuration file
        """
        config_path = self.config_dir / config_file
        
        with open(config_path, 'w') as f:
            yaml.dump(config, f, default_flow_style=False, indent=2)
    
    def _get_default_config(self) -> Dict[str, Any]:
        """Get default configuration dictionary."""
        return {
            'model': {
                'model_name': 't5-small',
                'max_length': 150,
                'num_return_sequences': 2,
                'temperature': 0.8,
                'do_sample': True,
                'device': 'auto',
                'batch_size': 1
            },
            'data': {
                'data_dir': 'data',
                'train_ratio': 0.7,
                'val_ratio': 0.15,
                'test_ratio': 0.15,
                'max_samples': 1000,
                'seed': 42
            },
            'logging': {
                'level': 'INFO',
                'format': '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
                'file': None,
                'console': True
            },
            'web': {
                'host': 'localhost',
                'port': 8501,
                'debug': False,
                'theme': 'light'
            }
        }
    
    def _apply_env_overrides(self, config_dict: Dict[str, Any]) -> Dict[str, Any]:
        """Apply environment variable overrides to configuration."""
        env_mappings = {
            'MODEL_NAME': ('model', 'model_name'),
            'MODEL_MAX_LENGTH': ('model', 'max_length'),
            'MODEL_TEMPERATURE': ('model', 'temperature'),
            'DATA_DIR': ('data', 'data_dir'),
            'LOG_LEVEL': ('logging', 'level'),
            'WEB_HOST': ('web', 'host'),
            'WEB_PORT': ('web', 'port'),
            'WEB_DEBUG': ('web', 'debug')
        }
        
        for env_var, (section, key) in env_mappings.items():
            if env_var in os.environ:
                value = os.environ[env_var]
                
                # Convert string values to appropriate types
                if key in ['max_length', 'num_return_sequences', 'batch_size', 'port']:
                    value = int(value)
                elif key in ['temperature', 'train_ratio', 'val_ratio', 'test_ratio']:
                    value = float(value)
                elif key in ['do_sample', 'console', 'debug']:
                    value = value.lower() in ('true', '1', 'yes', 'on')
                
                config_dict[section][key] = value
        
        return config_dict


def get_config(config_file: str = "config.yaml") -> AppConfig:
    """
    Get application configuration.
    
    Args:
        config_file: Name of the configuration file
        
    Returns:
        AppConfig object
    """
    manager = ConfigManager()
    return manager.load_config(config_file)


def create_sample_config():
    """Create a sample configuration file."""
    manager = ConfigManager()
    config = manager.load_config("sample_config.yaml")
    
    print("Sample configuration created at config/sample_config.yaml")
    print("You can modify this file to customize your settings.")


if __name__ == "__main__":
    create_sample_config()
