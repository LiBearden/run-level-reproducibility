"""
Configuration management utilities.

This module provides functions and classes for loading and managing
configuration files (YAML, JSON) used in experiments.
"""

from pathlib import Path
from typing import Any, Dict, Optional
import yaml
import json


def load_config(config_path: Path) -> Dict[str, Any]:
    """
    Load a configuration file (YAML or JSON).
    
    Args:
        config_path: Path to the configuration file
    
    Returns:
        Dictionary containing configuration values
    
    Raises:
        ValueError: If the file format is not supported
        FileNotFoundError: If the config file does not exist
    """
    config_path = Path(config_path)
    
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    
    suffix = config_path.suffix.lower()
    
    with open(config_path, 'r') as f:
        if suffix in ['.yaml', '.yml']:
            return yaml.safe_load(f) or {}
        elif suffix == '.json':
            return json.load(f)
        else:
            raise ValueError(f"Unsupported config file format: {suffix}")


class ConfigManager:
    """
    Manages configuration for experiments.
    
    This class provides a convenient interface for loading, accessing,
    and merging configuration files.
    """
    
    def __init__(self, config_path: Optional[Path] = None) -> None:
        """
        Initialize the configuration manager.
        
        Args:
            config_path: Optional path to a configuration file to load
        """
        self.config: Dict[str, Any] = {}
        if config_path is not None:
            self.load(config_path)
    
    def load(self, config_path: Path) -> None:
        """
        Load a configuration file.
        
        Args:
            config_path: Path to the configuration file
        """
        self.config = load_config(config_path)
    
    def get(self, key: str, default: Any = None) -> Any:
        """
        Get a configuration value by key.
        
        Args:
            key: Configuration key (supports dot notation, e.g., 'model.name')
            default: Default value if key is not found
        
        Returns:
            Configuration value or default
        """
        keys = key.split('.')
        value = self.config
        
        for k in keys:
            if isinstance(value, dict) and k in value:
                value = value[k]
            else:
                return default
        
        return value
    
    def update(self, updates: Dict[str, Any]) -> None:
        """
        Update configuration with new values.
        
        Args:
            updates: Dictionary of configuration updates
        """
        self.config.update(updates)
    
    def save(self, save_path: Path) -> None:
        """
        Save current configuration to a file.
        
        Args:
            save_path: Path where the configuration should be saved
        """
        save_path = Path(save_path)
        suffix = save_path.suffix.lower()
        
        with open(save_path, 'w') as f:
            if suffix in ['.yaml', '.yml']:
                yaml.dump(self.config, f, default_flow_style=False)
            elif suffix == '.json':
                json.dump(self.config, f, indent=2)
            else:
                raise ValueError(f"Unsupported config file format: {suffix}")


