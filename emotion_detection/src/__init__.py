"""
Emotion Detection System - Source Package

This package contains all the core modules for emotion detection from customer feedback.

Modules:
    - data_preprocessing: Data loading, cleaning, and preparation
    - model_builder: RNN and LSTM model architectures
    - evaluation: Model evaluation and metrics
    - visualization: Visualization utilities
    - prediction_system: Real-time prediction and inference

Usage:
    >>> from data_preprocessing import EmotionDataPreprocessor
    >>> from model_builder import EmotionDetectionModels
    >>> from evaluation import EmotionDetectionEvaluator
    >>> from visualization import EmotionVisualization
    >>> from prediction_system import EmotionPredictor

Author: Deep Learning Project
Version: 1.0
License: MIT
"""

__version__ = "1.0.0"
__author__ = "AI ML Team"
__description__ = "Emotion Detection from Customer Feedback using RNN/LSTM"

# Import main classes for easier access
try:
    from .data_preprocessing import EmotionDataPreprocessor
    from .model_builder import EmotionDetectionModels
    from .evaluation import EmotionDetectionEvaluator, ModelComparator
    from .visualization import EmotionVisualization
    from .prediction_system import EmotionPredictor
    
    __all__ = [
        'EmotionDataPreprocessor',
        'EmotionDetectionModels',
        'EmotionDetectionEvaluator',
        'ModelComparator',
        'EmotionVisualization',
        'EmotionPredictor'
    ]
except ImportError as e:
    print(f"Warning: Could not import all modules - {e}")
    __all__ = []
