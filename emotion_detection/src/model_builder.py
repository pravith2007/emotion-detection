"""
Model Builder Module for Emotion Detection
Implements RNN and LSTM models
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models, regularizers
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import numpy as np
from typing import Tuple


class EmotionDetectionModels:
    """
    Build and manage RNN and LSTM models for emotion detection
    """
    
    def __init__(
        self,
        vocab_size: int = 5000,
        embedding_dim: int = 128,
        max_sequence_length: int = 100,
        num_emotions: int = 6
    ):
        """
        Initialize model builder
        
        Args:
            vocab_size: Size of vocabulary
            embedding_dim: Dimension of embedding layer
            max_sequence_length: Maximum sequence length
            num_emotions: Number of emotion classes
        """
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.max_sequence_length = max_sequence_length
        self.num_emotions = num_emotions
        
    def build_simple_rnn_model(self) -> models.Model:
        """
        Build Simple RNN model for emotion detection
        
        Returns:
            Compiled RNN model
        """
        model = models.Sequential([
            # Embedding Layer
            layers.Embedding(
                input_dim=self.vocab_size,
                output_dim=self.embedding_dim,
                input_length=self.max_sequence_length,
                name='embedding'
            ),
            
            # Dropout for regularization
            layers.Dropout(0.3, name='dropout_1'),
            
            # Simple RNN Layer
            layers.SimpleRNN(
                units=64,
                return_sequences=True,
                activation='relu',
                kernel_regularizer=regularizers.l2(0.001),
                name='rnn_1'
            ),
            
            # Dropout
            layers.Dropout(0.3, name='dropout_2'),
            
            # Second RNN Layer
            layers.SimpleRNN(
                units=32,
                activation='relu',
                kernel_regularizer=regularizers.l2(0.001),
                name='rnn_2'
            ),
            
            # Dropout
            layers.Dropout(0.2, name='dropout_3'),
            
            # Dense Hidden Layer
            layers.Dense(64, activation='relu', name='dense_1'),
            
            # Dropout
            layers.Dropout(0.2, name='dropout_4'),
            
            # Output Layer
            layers.Dense(self.num_emotions, activation='softmax', name='output')
        ])
        
        # Compile model
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        return model
    
    def build_lstm_model(self) -> models.Model:
        """
        Build LSTM model for emotion detection
        
        Returns:
            Compiled LSTM model
        """
        model = models.Sequential([
            # Embedding Layer
            layers.Embedding(
                input_dim=self.vocab_size,
                output_dim=self.embedding_dim,
                input_length=self.max_sequence_length,
                name='embedding'
            ),
            
            # Dropout for regularization
            layers.Dropout(0.3, name='dropout_1'),
            
            # First LSTM Layer
            layers.LSTM(
                units=128,
                return_sequences=True,
                activation='relu',
                kernel_regularizer=regularizers.l2(0.001),
                recurrent_regularizer=regularizers.l2(0.001),
                name='lstm_1'
            ),
            
            # Dropout
            layers.Dropout(0.3, name='dropout_2'),
            
            # Second LSTM Layer
            layers.LSTM(
                units=64,
                return_sequences=True,
                activation='relu',
                kernel_regularizer=regularizers.l2(0.001),
                recurrent_regularizer=regularizers.l2(0.001),
                name='lstm_2'
            ),
            
            # Dropout
            layers.Dropout(0.3, name='dropout_3'),
            
            # Third LSTM Layer
            layers.LSTM(
                units=32,
                activation='relu',
                kernel_regularizer=regularizers.l2(0.001),
                recurrent_regularizer=regularizers.l2(0.001),
                name='lstm_3'
            ),
            
            # Dropout
            layers.Dropout(0.2, name='dropout_4'),
            
            # Dense Hidden Layer
            layers.Dense(64, activation='relu', name='dense_1'),
            
            # Dropout
            layers.Dropout(0.2, name='dropout_5'),
            
            # Another Dense Layer
            layers.Dense(32, activation='relu', name='dense_2'),
            
            # Dropout
            layers.Dropout(0.1, name='dropout_6'),
            
            # Output Layer
            layers.Dense(self.num_emotions, activation='softmax', name='output')
        ])
        
        # Compile model
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        return model
    
    def build_bidirectional_lstm_model(self) -> models.Model:
        """
        Build Bidirectional LSTM model for better context understanding
        
        Returns:
            Compiled Bidirectional LSTM model
        """
        model = models.Sequential([
            # Embedding Layer
            layers.Embedding(
                input_dim=self.vocab_size,
                output_dim=self.embedding_dim,
                input_length=self.max_sequence_length,
                name='embedding'
            ),
            
            # Dropout for regularization
            layers.Dropout(0.3, name='dropout_1'),
            
            # Bidirectional LSTM Layer
            layers.Bidirectional(
                layers.LSTM(
                    units=64,
                    return_sequences=True,
                    activation='relu',
                    kernel_regularizer=regularizers.l2(0.001),
                    recurrent_regularizer=regularizers.l2(0.001)
                ),
                name='bilstm_1'
            ),
            
            # Dropout
            layers.Dropout(0.3, name='dropout_2'),
            
            # Bidirectional LSTM Layer
            layers.Bidirectional(
                layers.LSTM(
                    units=32,
                    activation='relu',
                    kernel_regularizer=regularizers.l2(0.001),
                    recurrent_regularizer=regularizers.l2(0.001)
                ),
                name='bilstm_2'
            ),
            
            # Dropout
            layers.Dropout(0.2, name='dropout_3'),
            
            # Dense Hidden Layer
            layers.Dense(64, activation='relu', name='dense_1'),
            
            # Dropout
            layers.Dropout(0.2, name='dropout_4'),
            
            # Output Layer
            layers.Dense(self.num_emotions, activation='softmax', name='output')
        ])
        
        # Compile model
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        return model
    
    def get_callbacks(self, model_name: str = 'model') -> list:
        """
        Get training callbacks
        
        Args:
            model_name: Name of the model for checkpoint naming
            
        Returns:
            List of callbacks
        """
        callbacks = [
            EarlyStopping(
                monitor='val_loss',
                patience=5,
                restore_best_weights=True,
                verbose=1
            ),
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=3,
                min_lr=1e-7,
                verbose=1
            ),
            keras.callbacks.ModelCheckpoint(
                filepath=f'models/{model_name}_best.h5',
                monitor='val_accuracy',
                save_best_only=True,
                verbose=1
            )
        ]
        
        return callbacks
    
    def train_model(
        self,
        model: models.Model,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        epochs: int = 50,
        batch_size: int = 32,
        model_name: str = 'emotion_model'
    ) -> Tuple[models.Model, dict]:
        """
        Train the model
        
        Args:
            model: Model to train
            X_train: Training features
            y_train: Training labels
            X_val: Validation features
            y_val: Validation labels
            epochs: Number of epochs
            batch_size: Batch size
            model_name: Name of model for checkpoints
            
        Returns:
            Tuple of (trained model, history)
        """
        callbacks = self.get_callbacks(model_name)
        
        history = model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1
        )
        
        return model, history.history
    
    def print_model_summary(self, model: models.Model):
        """
        Print detailed model summary
        
        Args:
            model: Model to summarize
        """
        model.summary()
        
        print("\n" + "="*60)
        print("MODEL ARCHITECTURE DETAILS")
        print("="*60)
        
        total_params = model.count_params()
        print(f"\nTotal Parameters: {total_params:,}")
        
        # Calculate trainable params
        trainable_params = sum([tf.keras.backend.count_params(w) for w in model.trainable_weights])
        non_trainable_params = total_params - trainable_params
        
        print(f"Trainable Parameters: {trainable_params:,}")
        print(f"Non-trainable Parameters: {non_trainable_params:,}")
        
        print("\nLayer Configuration:")
        for i, layer in enumerate(model.layers):
            print(f"  {i+1}. {layer.name}: {layer.__class__.__name__}")
