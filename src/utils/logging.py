"""
Logging utilities for experiments.

This module provides lightweight logging functionality for tracking
experiments, metrics, and execution paths.
"""

import logging
from pathlib import Path
from typing import Optional


def setup_logger(
    name: str,
    log_file: Optional[Path] = None,
    level: int = logging.INFO,
    format_string: Optional[str] = None
) -> logging.Logger:
    """
    Set up a logger with file and console handlers.
    
    Args:
        name: Logger name
        log_file: Optional path to log file
        level: Logging level (default: INFO)
        format_string: Optional custom format string
    
    Returns:
        Configured logger instance
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)
    
    # Remove existing handlers to avoid duplicates
    logger.handlers.clear()
    
    # Default format
    if format_string is None:
        format_string = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    
    formatter = logging.Formatter(format_string)
    
    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    # File handler (if log_file is provided)
    if log_file is not None:
        log_file = Path(log_file)
        log_file.parent.mkdir(parents=True, exist_ok=True)
        
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    return logger


def get_logger(name: str) -> logging.Logger:
    """
    Get an existing logger or create a new one.
    
    Args:
        name: Logger name
    
    Returns:
        Logger instance
    """
    return logging.getLogger(name)


class ExperimentLogger:
    """
    Logger specifically designed for experiment tracking.
    
    This class provides convenient methods for logging experiment metadata,
    metrics, and results.
    """
    
    def __init__(self, experiment_name: str, log_dir: Path) -> None:
        """
        Initialize the experiment logger.
        
        Args:
            experiment_name: Name of the experiment
            log_dir: Directory where log files should be stored
        """
        self.experiment_name = experiment_name
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        log_file = self.log_dir / f"{experiment_name}.log"
        self.logger = setup_logger(f"experiment.{experiment_name}", log_file)
    
    def log_config(self, config: dict) -> None:
        """
        Log experiment configuration.
        
        Args:
            config: Configuration dictionary
        """
        self.logger.info(f"Experiment configuration: {config}")
    
    def log_metric(self, metric_name: str, value: float) -> None:
        """
        Log a metric value.
        
        Args:
            metric_name: Name of the metric
            value: Metric value
        """
        self.logger.info(f"Metric - {metric_name}: {value:.4f}")
    
    def log_results(self, results: dict) -> None:
        """
        Log experiment results.
        
        Args:
            results: Dictionary containing experiment results
        """
        self.logger.info(f"Experiment results: {results}")


