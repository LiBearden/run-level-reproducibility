"""
Model interfaces and wrappers.

This module defines base classes and interfaces for models used in experiments,
providing a unified interface for different model types.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional


class BaseModel(ABC):
    """
    Abstract base class for models used in experiments.
    
    This class defines the interface that all models must implement,
    ensuring consistency across different model types.
    """
    
    def __init__(self, config: Dict[str, Any]) -> None:
        """
        Initialize the model.
        
        Args:
            config: Configuration dictionary containing model parameters
        """
        self.config = config
        self.model = None
    
    @abstractmethod
    def load(self, model_path: Optional[str] = None) -> None:
        """
        Load the model from a file or initialize it.
        
        Args:
            model_path: Optional path to a saved model file
        """
        pass
    
    @abstractmethod
    def predict(self, inputs: List[Any]) -> List[Any]:
        """
        Generate predictions for given inputs.
        
        Args:
            inputs: List of input samples
        
        Returns:
            List of predictions
        """
        pass
    
    @abstractmethod
    def save(self, save_path: str) -> None:
        """
        Save the model to a file.
        
        Args:
            save_path: Path where the model should be saved
        """
        pass


class ModelWrapper:
    """
    Wrapper for external models (e.g., from HuggingFace, OpenAI).
    
    This class provides a unified interface for working with external models,
    abstracting away model-specific details.
    """
    
    def __init__(self, model_name: str, model_type: str, config: Optional[Dict[str, Any]] = None) -> None:
        """
        Initialize the model wrapper.
        
        Args:
            model_name: Name or identifier of the model
            model_type: Type of model (e.g., 'huggingface', 'openai', 'custom')
            config: Optional configuration dictionary
        """
        self.model_name = model_name
        self.model_type = model_type
        self.config = config or {}
        self.model = None
    
    def load(self) -> None:
        """
        Load the external model.
        
        This method handles model-specific loading logic based on model_type.
        """
        # TODO: Implement model loading based on model_type
        raise NotImplementedError("Model loading not yet implemented")
    
    def predict(self, inputs: List[Any]) -> List[Any]:
        """
        Generate predictions using the wrapped model.
        
        Args:
            inputs: List of input samples
        
        Returns:
            List of predictions
        """
        if self.model is None:
            raise ValueError("Model must be loaded before prediction")
        # TODO: Implement prediction logic
        raise NotImplementedError("Prediction not yet implemented")
    
    def get_embeddings(self, inputs: List[Any]) -> List[List[float]]:
        """
        Extract embeddings from the model.
        
        Args:
            inputs: List of input samples
        
        Returns:
            List of embedding vectors
        """
        if self.model is None:
            raise ValueError("Model must be loaded before extracting embeddings")
        # TODO: Implement embedding extraction
        raise NotImplementedError("Embedding extraction not yet implemented")


