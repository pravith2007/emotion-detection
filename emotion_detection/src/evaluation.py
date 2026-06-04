"""
Evaluation and Analysis Module for Emotion Detection
Handles model evaluation, metrics calculation, and reporting
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    confusion_matrix, classification_report, accuracy_score,
    precision_score, recall_score, f1_score, roc_auc_score,
    roc_curve, auc
)
from sklearn.preprocessing import label_binarize
import tensorflow as tf
from tensorflow import keras
from typing import Dict, Tuple, List
import json
import os


class EmotionDetectionEvaluator:
    """
    Evaluate emotion detection models and generate comprehensive reports
    """
    
    def __init__(self):
        """Initialize evaluator"""
        self.emotion_labels = {
            0: 'joy',
            1: 'Satisfied',
            2: 'Neutral',
            3: 'Frustrated',
            4: 'Anger',
            5: 'sad'
        }
        self.results = {}
        
    def evaluate_model(
        self,
        model: keras.Model,
        X_test: np.ndarray,
        y_test: np.ndarray,
        model_name: str = 'Model'
    ) -> Dict:
        """
        Comprehensive model evaluation
        
        Args:
            model: Trained model to evaluate
            X_test: Test features
            y_test: Test labels
            model_name: Name of the model
            
        Returns:
            Dictionary containing all evaluation metrics
        """
        print(f"\n{'='*60}")
        print(f"EVALUATING {model_name}")
        print(f"{'='*60}\n")
        
        # Get predictions
        y_pred_proba = model.predict(X_test, verbose=0)
        y_pred = np.argmax(y_pred_proba, axis=1)
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        precision_macro = precision_score(y_test, y_pred, average='macro', zero_division=0)
        recall_macro = recall_score(y_test, y_pred, average='macro', zero_division=0)
        f1_macro = f1_score(y_test, y_pred, average='macro', zero_division=0)
        
        # Per-class metrics
        precision_per_class = precision_score(y_test, y_pred, average=None, zero_division=0)
        recall_per_class = recall_score(y_test, y_pred, average=None, zero_division=0)
        f1_per_class = f1_score(y_test, y_pred, average=None, zero_division=0)
        
        # Confusion Matrix
        cm = confusion_matrix(y_test, y_pred)
        
        # Classification Report
        class_report = classification_report(
            y_test, y_pred,
            target_names=list(self.emotion_labels.values()),
            zero_division=0
        )
        
        # Store results
        results = {
            'model_name': model_name,
            'accuracy': accuracy,
            'precision_macro': precision_macro,
            'recall_macro': recall_macro,
            'f1_macro': f1_macro,
            'precision_per_class': precision_per_class,
            'recall_per_class': recall_per_class,
            'f1_per_class': f1_per_class,
            'confusion_matrix': cm,
            'y_pred': y_pred,
            'y_pred_proba': y_pred_proba,
            'y_test': y_test
        }
        
        self.results[model_name] = results
        
        # Print results
        self._print_metrics(results, class_report)
        
        return results
    
    def _print_metrics(self, results: Dict, class_report: str):
        """
        Print evaluation metrics
        
        Args:
            results: Dictionary of results
            class_report: Classification report string
        """
        print(f"Overall Accuracy: {results['accuracy']:.4f}")
        print(f"Precision (macro): {results['precision_macro']:.4f}")
        print(f"Recall (macro): {results['recall_macro']:.4f}")
        print(f"F1-Score (macro): {results['f1_macro']:.4f}")
        
        print("\n" + "-"*60)
        print("CLASSIFICATION REPORT")
        print("-"*60)
        print(class_report)
        
        print("\n" + "-"*60)
        print("CONFUSION MATRIX")
        print("-"*60)
        cm = results['confusion_matrix']
        emotion_names = list(self.emotion_labels.values())
        
        # Create DataFrame for better visualization
        cm_df = pd.DataFrame(cm, 
                            index=[f'True {name}' for name in emotion_names],
                            columns=[f'Pred {name}' for name in emotion_names])
        print(cm_df)
        
        print("\n" + "-"*60)
        print("PER-CLASS METRICS")
        print("-"*60)
        for emotion_id, emotion_name in self.emotion_labels.items():
            print(f"\n{emotion_name}:")
            print(f"  Precision: {results['precision_per_class'][emotion_id]:.4f}")
            print(f"  Recall: {results['recall_per_class'][emotion_id]:.4f}")
            print(f"  F1-Score: {results['f1_per_class'][emotion_id]:.4f}")
    
    def compare_models(self) -> pd.DataFrame:
        """
        Compare metrics across all evaluated models
        
        Returns:
            DataFrame containing comparison of model metrics
        """
        comparison_data = []
        
        for model_name, results in self.results.items():
            comparison_data.append({
                'Model': model_name,
                'Accuracy': results['accuracy'],
                'Precision': results['precision_macro'],
                'Recall': results['recall_macro'],
                'F1-Score': results['f1_macro']
            })
        
        comparison_df = pd.DataFrame(comparison_data)
        
        print("\n" + "="*60)
        print("MODEL COMPARISON")
        print("="*60)
        print(comparison_df.to_string(index=False))
        print()
        
        return comparison_df
    
    def get_confusion_matrix(self, model_name: str) -> np.ndarray:
        """
        Get confusion matrix for a specific model
        
        Args:
            model_name: Name of the model
            
        Returns:
            Confusion matrix
        """
        if model_name in self.results:
            return self.results[model_name]['confusion_matrix']
        return None
    
    def get_per_class_metrics(self, model_name: str) -> Dict:
        """
        Get per-class metrics for a specific model
        
        Args:
            model_name: Name of the model
            
        Returns:
            Dictionary of per-class metrics
        """
        if model_name in self.results:
            results = self.results[model_name]
            metrics = {}
            for emotion_id, emotion_name in self.emotion_labels.items():
                metrics[emotion_name] = {
                    'precision': float(results['precision_per_class'][emotion_id]),
                    'recall': float(results['recall_per_class'][emotion_id]),
                    'f1_score': float(results['f1_per_class'][emotion_id])
                }
            return metrics
        return None
    
    def save_results(self, filepath: str):
        """
        Save evaluation results to JSON file
        
        Args:
            filepath: Path to save results
        """
        # Prepare data for JSON serialization
        json_results = {}
        for model_name, results in self.results.items():
            json_results[model_name] = {
                'accuracy': float(results['accuracy']),
                'precision_macro': float(results['precision_macro']),
                'recall_macro': float(results['recall_macro']),
                'f1_macro': float(results['f1_macro']),
                'precision_per_class': [float(x) for x in results['precision_per_class']],
                'recall_per_class': [float(x) for x in results['recall_per_class']],
                'f1_per_class': [float(x) for x in results['f1_per_class']],
                'confusion_matrix': results['confusion_matrix'].tolist()
            }
        
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, 'w') as f:
            json.dump(json_results, f, indent=4)
        
        print(f"Results saved to {filepath}")
    
    def get_model_metrics_summary(self, model_name: str) -> pd.DataFrame:
        """
        Get summary metrics for a model
        
        Args:
            model_name: Name of the model
            
        Returns:
            DataFrame with overall metrics
        """
        if model_name not in self.results:
            return None
        
        results = self.results[model_name]
        summary = pd.DataFrame({
            'Metric': ['Accuracy', 'Precision (Macro)', 'Recall (Macro)', 'F1-Score (Macro)'],
            'Value': [
                results['accuracy'],
                results['precision_macro'],
                results['recall_macro'],
                results['f1_macro']
            ]
        })
        
        return summary


class ModelComparator:
    """
    Compare and analyze multiple models
    """
    
    def __init__(self):
        """Initialize comparator"""
        self.comparison_data = []
        
    def add_model_results(self, model_name: str, results: Dict):
        """
        Add model results for comparison
        
        Args:
            model_name: Name of the model
            results: Dictionary of evaluation results
        """
        self.comparison_data.append({
            'Model': model_name,
            'Accuracy': results['accuracy'],
            'Precision': results['precision_macro'],
            'Recall': results['recall_macro'],
            'F1-Score': results['f1_macro']
        })
    
    def get_best_model(self, metric: str = 'F1-Score') -> str:
        """
        Get best model based on metric
        
        Args:
            metric: Metric to use for comparison
            
        Returns:
            Name of best model
        """
        if not self.comparison_data:
            return None
        
        df = pd.DataFrame(self.comparison_data)
        best_idx = df[metric].idxmax()
        return df.loc[best_idx, 'Model']
    
    def get_comparison_df(self) -> pd.DataFrame:
        """
        Get comparison DataFrame
        
        Returns:
            DataFrame with model comparisons
        """
        return pd.DataFrame(self.comparison_data)
