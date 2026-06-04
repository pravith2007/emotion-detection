"""
LSTM Model Training Script for Emotion Detection
Trains an LSTM model on customer feedback data for emotion classification
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import pickle
import json
from datetime import datetime

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from data_preprocessing import EmotionDataPreprocessor
from model_builder import EmotionDetectionModels
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from tqdm import tqdm

# Set random seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)


class LSTMTrainer:
    """
    Trainer for LSTM-based emotion detection model
    """
    
    def __init__(self, 
                 data_path: str = 'data/Reviews.csv',
                 model_dir: str = 'models',
                 vocab_size: int = 5000,
                 max_sequence_length: int = 100,
                 embedding_dim: int = 128,
                 batch_size: int = 32,
                 epochs: int = 20,
                 validation_split: float = 0.2,
                 model_type: str = 'lstm'):
        """
        Initialize LSTM Trainer
        
        Args:
            data_path: Path to the data CSV file
            model_dir: Directory to save models
            vocab_size: Size of vocabulary
            max_sequence_length: Maximum sequence length
            embedding_dim: Embedding dimension
            batch_size: Batch size for training
            epochs: Number of epochs
            validation_split: Validation split ratio
            model_type: Type of model ('lstm', 'rnn', or 'bidirectional_lstm')
        """
        self.data_path = data_path
        self.model_dir = model_dir
        self.vocab_size = vocab_size
        self.max_sequence_length = max_sequence_length
        self.embedding_dim = embedding_dim
        self.batch_size = batch_size
        self.epochs = epochs
        self.validation_split = validation_split
        self.model_type = model_type
        self.num_emotions = 6
        
        # Create model directory if it doesn't exist
        Path(self.model_dir).mkdir(parents=True, exist_ok=True)
        
        # Initialize components
        self.preprocessor = EmotionDataPreprocessor(
            max_vocab_size=vocab_size,
            max_sequence_length=max_sequence_length
        )
        self.model_builder = EmotionDetectionModels(
            vocab_size=vocab_size,
            embedding_dim=embedding_dim,
            max_sequence_length=max_sequence_length,
            num_emotions=self.num_emotions
        )
        
        self.model = None
        self.history = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.test_texts = None
        
    def load_and_preprocess_data(self):
        """
        Load and preprocess the data
        """
        print("\n" + "="*60)
        print("📊 LOADING AND PREPROCESSING DATA")
        print("="*60)
        
        # Load data
        print(f"\n🔄 Loading data from {self.data_path}...")
        df = self.preprocessor.load_data(self.data_path)
        
        if df is None:
            print("❌ Failed to load data!")
            return False
        
        # Check columns
        if 'Review' not in df.columns or 'Emotion' not in df.columns:
            print("❌ Data must have 'Review' and 'Emotion' columns")
            return False
        
        print(f"✓ Loaded {len(df)} samples")
        print(f"✓ Emotion distribution:\n{df['Emotion'].value_counts()}")
        
        # Clean texts
        print("\n🔄 Cleaning texts...")
        texts = [self.preprocessor.clean_text(text) for text in tqdm(df['Review'], desc='Cleaning')]
        
        # Encode emotions
        print("🔄 Encoding emotions...")
        emotions = [self.preprocessor.emotion_map.get(emotion, 2) for emotion in df['Emotion']]
        
        # Tokenize and pad sequences
        print("🔄 Tokenizing and padding sequences...")
        self.preprocessor.tokenizer = tf.keras.preprocessing.text.Tokenizer(
            num_words=self.vocab_size,
            oov_token="<OOV>"
        )
        self.preprocessor.tokenizer.fit_on_texts(texts)
        
        sequences = self.preprocessor.tokenizer.texts_to_sequences(texts)
        padded_sequences = tf.keras.preprocessing.sequence.pad_sequences(
            sequences,
            maxlen=self.max_sequence_length,
            padding='post',
            truncating='post'
        )
        
        # Convert to numpy arrays
        X = np.array(padded_sequences)
        y = np.array(emotions)
        
        # Split data
        print("🔄 Splitting data (80/20)...")
        self.X_train, self.X_test, self.y_train, self.y_test, self.test_texts = train_test_split(
            X, y, texts,
            test_size=0.2,
            random_state=42,
            stratify=y
        )
        
        print(f"\n✓ Training set: {self.X_train.shape[0]} samples")
        print(f"✓ Testing set: {self.X_test.shape[0]} samples")
        
        # Save tokenizer
        tokenizer_path = os.path.join(self.model_dir, 'tokenizer.pkl')
        with open(tokenizer_path, 'wb') as f:
            pickle.dump(self.preprocessor.tokenizer, f)
        print(f"✓ Tokenizer saved to {tokenizer_path}")
        
        return True
    
    def build_model(self):
        """
        Build the LSTM model
        """
        print("\n" + "="*60)
        print("🏗️  BUILDING MODEL")
        print("="*60)
        
        print(f"\n🔄 Building {self.model_type.upper()} model...")
        
        if self.model_type == 'lstm':
            self.model = self.model_builder.build_lstm_model()
        elif self.model_type == 'rnn':
            self.model = self.model_builder.build_simple_rnn_model()
        elif self.model_type == 'bidirectional_lstm':
            self.model = self.model_builder.build_bidirectional_lstm_model()
        else:
            print(f"❌ Unknown model type: {self.model_type}")
            return False
        
        # Print model summary
        print("\n✓ Model Architecture:")
        self.model.summary()
        
        return True
    
    def train_model(self):
        """
        Train the LSTM model
        """
        print("\n" + "="*60)
        print("🎯 TRAINING MODEL")
        print("="*60)
        
        # Define callbacks
        callbacks = [
            EarlyStopping(
                monitor='val_loss',
                patience=3,
                restore_best_weights=True,
                verbose=1
            ),
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=2,
                min_lr=1e-6,
                verbose=1
            ),
            ModelCheckpoint(
                os.path.join(self.model_dir, f'{self.model_type}_best_model.h5'),
                monitor='val_accuracy',
                save_best_only=True,
                verbose=0
            )
        ]
        
        print(f"\n🔄 Training for {self.epochs} epochs with batch size {self.batch_size}...")
        print(f"📈 Training set: {len(self.X_train)} samples")
        print(f"📉 Validation set: {int(len(self.X_train) * self.validation_split)} samples\n")
        
        self.history = self.model.fit(
            self.X_train, self.y_train,
            batch_size=self.batch_size,
            epochs=self.epochs,
            validation_split=self.validation_split,
            callbacks=callbacks,
            verbose=1
        )
        
        print("\n✓ Training complete!")
        
    def evaluate_model(self):
        """
        Evaluate the model on test set
        """
        print("\n" + "="*60)
        print("📊 EVALUATING MODEL")
        print("="*60)
        
        # Predictions
        print("\n🔄 Making predictions on test set...")
        y_pred_probs = self.model.predict(self.X_test)
        y_pred = np.argmax(y_pred_probs, axis=1)
        
        # Accuracy
        accuracy = accuracy_score(self.y_test, y_pred)
        print(f"\n✓ Test Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
        
        # Classification Report
        emotion_labels = list(self.preprocessor.inverse_emotion_map.values())
        print("\n✓ Classification Report:")
        print(classification_report(self.y_test, y_pred, target_names=emotion_labels))
        
        # Confusion Matrix
        cm = confusion_matrix(self.y_test, y_pred)
        
        # Plot confusion matrix
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=emotion_labels, 
                    yticklabels=emotion_labels,
                    cbar_kws={'label': 'Count'})
        plt.title(f'{self.model_type.upper()} Model - Confusion Matrix')
        plt.xlabel('Predicted Emotion')
        plt.ylabel('True Emotion')
        
        cm_path = os.path.join(self.model_dir, f'{self.model_type}_confusion_matrix.png')
        plt.savefig(cm_path, dpi=150, bbox_inches='tight')
        print(f"✓ Confusion matrix saved to {cm_path}")
        plt.close()
        
        return accuracy, y_pred
    
    def plot_training_history(self):
        """
        Plot training and validation metrics
        """
        print("\n🔄 Plotting training history...")
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Accuracy
        axes[0].plot(self.history.history['accuracy'], label='Training Accuracy', linewidth=2)
        axes[0].plot(self.history.history['val_accuracy'], label='Validation Accuracy', linewidth=2)
        axes[0].set_title(f'{self.model_type.upper()} - Accuracy', fontsize=12, fontweight='bold')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Accuracy')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # Loss
        axes[1].plot(self.history.history['loss'], label='Training Loss', linewidth=2)
        axes[1].plot(self.history.history['val_loss'], label='Validation Loss', linewidth=2)
        axes[1].set_title(f'{self.model_type.upper()} - Loss', fontsize=12, fontweight='bold')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Loss')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        history_path = os.path.join(self.model_dir, f'{self.model_type}_training_history.png')
        plt.savefig(history_path, dpi=150, bbox_inches='tight')
        print(f"✓ Training history saved to {history_path}")
        plt.close()
    
    def save_model(self):
        """
        Save the trained model
        """
        print("\n" + "="*60)
        print("💾 SAVING MODEL")
        print("="*60)
        
        model_path = os.path.join(self.model_dir, f'{self.model_type}_model.h5')
        self.model.save(model_path)
        print(f"✓ Model saved to {model_path}")
        
        # Save model info
        model_info = {
            'model_type': self.model_type,
            'vocab_size': self.vocab_size,
            'max_sequence_length': self.max_sequence_length,
            'embedding_dim': self.embedding_dim,
            'num_emotions': self.num_emotions,
            'training_date': datetime.now().isoformat(),
            'epochs_trained': len(self.history.history['loss'])
        }
        
        info_path = os.path.join(self.model_dir, f'{self.model_type}_info.json')
        with open(info_path, 'w') as f:
            json.dump(model_info, f, indent=4)
        print(f"✓ Model info saved to {info_path}")
    
    def test_with_samples(self):
        """
        Test the model with sample texts
        """
        print("\n" + "="*60)
        print("🧪 TESTING WITH SAMPLE TEXTS")
        print("="*60)
        
        # Get some test samples
        sample_indices = np.random.choice(len(self.X_test), size=5, replace=False)
        
        for idx in sample_indices:
            text = self.test_texts[idx]
            true_emotion = self.preprocessor.inverse_emotion_map[self.y_test[idx]]
            
            # Predict
            sequence = self.X_test[idx:idx+1]
            prediction = self.model.predict(sequence, verbose=0)
            predicted_emotion_idx = np.argmax(prediction)
            predicted_emotion = self.preprocessor.inverse_emotion_map[predicted_emotion_idx]
            confidence = prediction[0][predicted_emotion_idx] * 100
            
            print(f"\n📝 Text: {text[:70]}...")
            print(f"   True Emotion: {true_emotion}")
            print(f"   Predicted Emotion: {predicted_emotion} ({confidence:.2f}%)")
    
    def run(self):
        """
        Run the complete training pipeline
        """
        print("\n" + "█"*60)
        print("🚀 LSTM EMOTION DETECTION MODEL TRAINING")
        print("█"*60)
        
        # Load and preprocess data
        if not self.load_and_preprocess_data():
            return False
        
        # Build model
        if not self.build_model():
            return False
        
        # Train model
        self.train_model()
        
        # Evaluate model
        accuracy, y_pred = self.evaluate_model()
        
        # Plot training history
        self.plot_training_history()
        
        # Save model
        self.save_model()
        
        # Test with samples
        self.test_with_samples()
        
        print("\n" + "█"*60)
        print(f"✓ TRAINING COMPLETE! Test Accuracy: {accuracy*100:.2f}%")
        print("█"*60 + "\n")
        
        return True


if __name__ == "__main__":
    # Configuration
    VOCAB_SIZE = 5000
    MAX_SEQUENCE_LENGTH = 100
    EMBEDDING_DIM = 128
    BATCH_SIZE = 32
    EPOCHS = 20
    MODEL_TYPE = 'lstm'  # Options: 'lstm', 'rnn', 'bidirectional_lstm'
    
    # Create trainer and run
    trainer = LSTMTrainer(
        data_path='data/Reviews.csv',
        model_dir='models',
        vocab_size=VOCAB_SIZE,
        max_sequence_length=MAX_SEQUENCE_LENGTH,
        embedding_dim=EMBEDDING_DIM,
        batch_size=BATCH_SIZE,
        epochs=EPOCHS,
        model_type=MODEL_TYPE
    )
    
    trainer.run()
