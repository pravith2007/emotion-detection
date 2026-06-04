"""
Visualization Module for Emotion Detection
Creates plots and visualizations for results analysis
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List
import os


class EmotionVisualization:
    """
    Create visualizations for emotion detection project
    """
    
    def __init__(self, output_dir: str = 'visualizations'):
        """
        Initialize visualization handler
        
        Args:
            output_dir: Directory to save visualizations
        """
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        
        # Set style
        sns.set_style("whitegrid")
        plt.rcParams['figure.figsize'] = (12, 6)
        
        self.emotion_labels = {
            0: 'joy',
            1: 'Satisfied',
            2: 'Neutral',
            3: 'Frustrated',
            4: 'Anger',
            5: 'sad'
        }
        
        self.emotion_colors = {
            0: '#FFD700',  # joy - Gold
            1: '#90EE90',  # Satisfied - Light Green
            2: '#87CEEB',  # Neutral - Sky Blue
            3: '#FFA500',  # Frustrated - Orange
            4: '#FF6347',  # Anger - Red
            5: '#9370DB'   # sad - Purple
        }
    
    def plot_training_history(
        self,
        history: Dict,
        model_name: str = 'model'
    ):
        """
        Plot training and validation accuracy and loss
        
        Args:
            history: Training history dictionary
            model_name: Name of the model
        """
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Accuracy plot
        axes[0].plot(history['accuracy'], label='Training Accuracy', linewidth=2)
        axes[0].plot(history['val_accuracy'], label='Validation Accuracy', linewidth=2)
        axes[0].set_title(f'{model_name} - Accuracy', fontsize=14, fontweight='bold')
        axes[0].set_xlabel('Epoch', fontsize=12)
        axes[0].set_ylabel('Accuracy', fontsize=12)
        axes[0].legend(fontsize=10)
        axes[0].grid(True, alpha=0.3)
        
        # Loss plot
        axes[1].plot(history['loss'], label='Training Loss', linewidth=2)
        axes[1].plot(history['val_loss'], label='Validation Loss', linewidth=2)
        axes[1].set_title(f'{model_name} - Loss', fontsize=14, fontweight='bold')
        axes[1].set_xlabel('Epoch', fontsize=12)
        axes[1].set_ylabel('Loss', fontsize=12)
        axes[1].legend(fontsize=10)
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        filename = os.path.join(self.output_dir, f'{model_name}_training_history.png')
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"Saved: {filename}")
        plt.close()
    
    def plot_confusion_matrix(
        self,
        cm: np.ndarray,
        model_name: str = 'model'
    ):
        """
        Plot confusion matrix as heatmap
        
        Args:
            cm: Confusion matrix
            model_name: Name of the model
        """
        emotion_names = list(self.emotion_labels.values())
        
        plt.figure(figsize=(10, 8))
        sns.heatmap(
            cm,
            annot=True,
            fmt='d',
            cmap='Blues',
            xticklabels=emotion_names,
            yticklabels=emotion_names,
            cbar_kws={'label': 'Count'}
        )
        
        plt.title(f'{model_name} - Confusion Matrix', fontsize=14, fontweight='bold')
        plt.xlabel('Predicted Emotion', fontsize=12)
        plt.ylabel('True Emotion', fontsize=12)
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        
        plt.tight_layout()
        filename = os.path.join(self.output_dir, f'{model_name}_confusion_matrix.png')
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"Saved: {filename}")
        plt.close()
    
    def plot_emotion_distribution(
        self,
        y_data: np.ndarray,
        title: str = 'Emotion Distribution'
    ):
        """
        Plot emotion distribution in dataset
        
        Args:
            y_data: Array of emotion labels
            title: Plot title
        """
        unique, counts = np.unique(y_data, return_counts=True)
        emotion_names = [self.emotion_labels[emotion_id] for emotion_id in unique]
        colors = [self.emotion_colors[emotion_id] for emotion_id in unique]
        
        plt.figure(figsize=(10, 6))
        bars = plt.bar(emotion_names, counts, color=colors, edgecolor='black', linewidth=1.5)
        
        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            plt.text(
                bar.get_x() + bar.get_width()/2., height,
                f'{int(height)}',
                ha='center', va='bottom', fontsize=10, fontweight='bold'
            )
        
        plt.title(title, fontsize=14, fontweight='bold')
        plt.xlabel('Emotion', fontsize=12)
        plt.ylabel('Count', fontsize=12)
        plt.xticks(rotation=45, ha='right')
        plt.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        filename = os.path.join(self.output_dir, f'{title.lower().replace(" ", "_")}.png')
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"Saved: {filename}")
        plt.close()
    
    def plot_model_comparison(
        self,
        comparison_df: pd.DataFrame
    ):
        """
        Plot model comparison metrics
        
        Args:
            comparison_df: DataFrame with model metrics
        """
        metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        axes = axes.ravel()
        
        for idx, metric in enumerate(metrics):
            axes[idx].bar(
                comparison_df['Model'],
                comparison_df[metric],
                color='steelblue',
                edgecolor='black',
                linewidth=1.5
            )
            axes[idx].set_title(f'{metric} Comparison', fontsize=12, fontweight='bold')
            axes[idx].set_ylabel(metric, fontsize=11)
            axes[idx].set_ylim([0, 1])
            axes[idx].grid(axis='y', alpha=0.3)
            
            # Add value labels
            for i, v in enumerate(comparison_df[metric]):
                axes[idx].text(i, v + 0.02, f'{v:.4f}', ha='center', fontsize=9)
            
            plt.setp(axes[idx].xaxis.get_majorticklabels(), rotation=45, ha='right')
        
        plt.tight_layout()
        filename = os.path.join(self.output_dir, 'model_comparison.png')
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"Saved: {filename}")
        plt.close()
    
    def plot_per_class_metrics(
        self,
        metrics_dict: Dict,
        model_name: str = 'model'
    ):
        """
        Plot per-class precision, recall, and F1-score
        
        Args:
            metrics_dict: Dictionary with per-class metrics
            model_name: Name of the model
        """
        emotions = list(metrics_dict.keys())
        precision = [metrics_dict[e]['precision'] for e in emotions]
        recall = [metrics_dict[e]['recall'] for e in emotions]
        f1_score = [metrics_dict[e]['f1_score'] for e in emotions]
        
        x = np.arange(len(emotions))
        width = 0.25
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        bars1 = ax.bar(x - width, precision, width, label='Precision', edgecolor='black')
        bars2 = ax.bar(x, recall, width, label='Recall', edgecolor='black')
        bars3 = ax.bar(x + width, f1_score, width, label='F1-Score', edgecolor='black')
        
        ax.set_title(f'{model_name} - Per-Class Metrics', fontsize=14, fontweight='bold')
        ax.set_xlabel('Emotion', fontsize=12)
        ax.set_ylabel('Score', fontsize=12)
        ax.set_xticks(x)
        ax.set_xticklabels(emotions, rotation=45, ha='right')
        ax.legend(fontsize=10)
        ax.set_ylim([0, 1.1])
        ax.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        filename = os.path.join(self.output_dir, f'{model_name}_per_class_metrics.png')
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"Saved: {filename}")
        plt.close()
    
    def plot_prediction_confidence(
        self,
        y_pred_proba: np.ndarray,
        y_test: np.ndarray,
        model_name: str = 'model'
    ):
        """
        Plot prediction confidence distribution
        
        Args:
            y_pred_proba: Probability predictions
            y_test: True labels
            model_name: Name of the model
        """
        max_proba = np.max(y_pred_proba, axis=1)
        
        plt.figure(figsize=(10, 6))
        
        # Plot histogram
        plt.hist(max_proba, bins=30, edgecolor='black', alpha=0.7, color='steelblue')
        
        # Add vertical line for mean
        mean_confidence = np.mean(max_proba)
        plt.axvline(mean_confidence, color='red', linestyle='--', linewidth=2,
                   label=f'Mean: {mean_confidence:.4f}')
        
        plt.title(f'{model_name} - Prediction Confidence Distribution',
                 fontsize=14, fontweight='bold')
        plt.xlabel('Confidence Score', fontsize=12)
        plt.ylabel('Frequency', fontsize=12)
        plt.legend(fontsize=10)
        plt.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        filename = os.path.join(self.output_dir, f'{model_name}_confidence_distribution.png')
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"Saved: {filename}")
        plt.close()
    
    def plot_roc_curves(
        self,
        y_test: np.ndarray,
        y_pred_proba: np.ndarray,
        model_name: str = 'model'
    ):
        """
        Plot ROC curves for multiclass classification
        
        Args:
            y_test: True labels
            y_pred_proba: Probability predictions
            model_name: Name of the model
        """
        from sklearn.preprocessing import label_binarize
        from sklearn.metrics import roc_curve, auc
        
        # Binarize the output
        y_bin = label_binarize(y_test, classes=[0, 1, 2, 3, 4, 5])
        
        fig, ax = plt.subplots(figsize=(10, 8))
        
        emotion_names = list(self.emotion_labels.values())
        
        for i in range(6):
            if i < len(y_pred_proba[0]):
                fpr, tpr, _ = roc_curve(y_bin[:, i], y_pred_proba[:, i])
                roc_auc = auc(fpr, tpr)
                ax.plot(fpr, tpr, linewidth=2, label=f'{emotion_names[i]} (AUC = {roc_auc:.2f})')
        
        # Plot diagonal
        ax.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random Classifier')
        
        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.05])
        ax.set_xlabel('False Positive Rate', fontsize=12)
        ax.set_ylabel('True Positive Rate', fontsize=12)
        ax.set_title(f'{model_name} - ROC Curves (One-vs-Rest)', fontsize=14, fontweight='bold')
        ax.legend(loc="lower right", fontsize=9)
        ax.grid(alpha=0.3)
        
        plt.tight_layout()
        filename = os.path.join(self.output_dir, f'{model_name}_roc_curves.png')
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"Saved: {filename}")
        plt.close()
