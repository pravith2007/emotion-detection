"""
Data Preprocessing Module for Emotion Detection
Handles loading, cleaning, and preparing data for model training
"""

import pandas as pd
import numpy as np
import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
import pickle
import os
from typing import Tuple, List, Dict

# Download required NLTK data
nltk.download('stopwords', quiet=True)
nltk.download('punkt', quiet=True)


class EmotionDataPreprocessor:
    """
    Handles all data preprocessing tasks for emotion detection
    """
    
    def __init__(self, max_vocab_size: int = 5000, max_sequence_length: int = 100):
        """
        Initialize the preprocessor
        
        Args:
            max_vocab_size: Maximum vocabulary size for tokenizer
            max_sequence_length: Maximum length of padded sequences
        """
        self.max_vocab_size = max_vocab_size
        self.max_sequence_length = max_sequence_length
        self.tokenizer = None
        self.stop_words = set(stopwords.words('english'))
        self.emotion_map = {
            'joy': 0,
            'Satisfied': 1,
            'Neutral': 2,
            'Frustrated': 3,
            'Anger': 4,
            'sad': 5
        }
        self.inverse_emotion_map = {v: k for k, v in self.emotion_map.items()}
        
    def load_data(self, filepath: str) -> pd.DataFrame:
        """
        Load data from CSV file
        
        Args:
            filepath: Path to the CSV file
            
        Returns:
            DataFrame containing the data
        """
        try:
            df = pd.read_csv(filepath)
            print(f"Data loaded successfully. Shape: {df.shape}")
            print(f"Columns: {df.columns.tolist()}")
            return df
        except Exception as e:
            print(f"Error loading data: {e}")
            return None
    
    def clean_text(self, text: str) -> str:
        """
        Clean and normalize text
        
        Args:
            text: Raw text to clean
            
        Returns:
            Cleaned text
        """
        # Convert to lowercase
        text = text.lower()
        
        # Remove URLs
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        
        # Remove email addresses
        text = re.sub(r'\S+@\S+', '', text)
        
        # Remove special characters and digits (keep only letters and spaces)
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text
    
    def remove_stopwords(self, text: str) -> str:
        """
        Remove stopwords from text
        
        Args:
            text: Text to process
            
        Returns:
            Text with stopwords removed
        """
        words = text.split()
        filtered_words = [word for word in words if word not in self.stop_words]
        return ' '.join(filtered_words)
    
    def preprocess_texts(self, texts: List[str]) -> List[str]:
        """
        Apply all preprocessing steps to texts
        
        Args:
            texts: List of text samples
            
        Returns:
            List of preprocessed texts
        """
        processed_texts = []
        for text in texts:
            # Clean text
            cleaned = self.clean_text(text)
            
            # Remove stopwords
            cleaned = self.remove_stopwords(cleaned)
            
            processed_texts.append(cleaned)
        
        return processed_texts
    
    def create_tokenizer(self, texts: List[str]) -> Tokenizer:
        """
        Create and fit tokenizer on texts
        
        Args:
            texts: List of texts to fit tokenizer on
            
        Returns:
            Fitted Tokenizer object
        """
        self.tokenizer = Tokenizer(
            num_words=self.max_vocab_size,
            oov_token="<OOV>"
        )
        self.tokenizer.fit_on_texts(texts)
        print(f"Tokenizer created with vocabulary size: {len(self.tokenizer.word_index)}")
        return self.tokenizer
    
    def tokenize_and_pad(self, texts: List[str]) -> np.ndarray:
        """
        Convert texts to sequences and pad them
        
        Args:
            texts: List of texts to tokenize and pad
            
        Returns:
            Padded sequences as numpy array
        """
        sequences = self.tokenizer.texts_to_sequences(texts)
        padded_sequences = pad_sequences(
            sequences,
            maxlen=self.max_sequence_length,
            padding='post',
            truncating='post'
        )
        return padded_sequences
    
    def encode_labels(self, labels: List[str]) -> np.ndarray:
        """
        Encode emotion labels to numerical values
        
        Args:
            labels: List of emotion labels
            
        Returns:
            Encoded labels as numpy array
        """
        encoded = np.array([self.emotion_map.get(label.strip(), 2) for label in labels])
        return encoded
    
    def prepare_data(
        self, 
        filepath: str, 
        text_column: str = 'feedback',
        label_column: str = 'emotion',
        test_size: float = 0.2,
        random_state: int = 42
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Complete pipeline to prepare data for training
        
        Args:
            filepath: Path to CSV file
            text_column: Name of text column
            label_column: Name of label column
            test_size: Fraction of data to use for testing
            random_state: Random seed for reproducibility
            
        Returns:
            Tuple of (X_train, X_test, y_train, y_test)
        """
        # Load data
        df = self.load_data(filepath)
        if df is None:
            return None
        
        # Check if columns exist
        if text_column not in df.columns or label_column not in df.columns:
            print(f"Error: Columns '{text_column}' or '{label_column}' not found")
            return None
        
        # Remove missing values
        df = df.dropna(subset=[text_column, label_column])
        print(f"Data shape after removing NaN: {df.shape}")
        
        # Preprocess texts
        print("Preprocessing texts...")
        processed_texts = self.preprocess_texts(df[text_column].astype(str).tolist())
        df[text_column] = processed_texts
        
        # Create tokenizer and tokenize
        print("Creating tokenizer and tokenizing texts...")
        self.create_tokenizer(processed_texts)
        X = self.tokenize_and_pad(processed_texts)
        
        # Encode labels
        print("Encoding labels...")
        y = self.encode_labels(df[label_column].tolist())
        
        # Train-test split
        print(f"Splitting data with test_size={test_size}...")
        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=test_size,
            random_state=random_state,
            stratify=y
        )
        
        print(f"Training set size: {X_train.shape}")
        print(f"Test set size: {X_test.shape}")
        
        # Print class distribution
        unique, counts = np.unique(y, return_counts=True)
        print("\nEmotion distribution in original data:")
        for emotion_id, count in zip(unique, counts):
            emotion_name = self.inverse_emotion_map[emotion_id]
            print(f"  {emotion_name}: {count} ({count/len(y)*100:.1f}%)")
        
        return X_train, X_test, y_train, y_test
    
    def save_tokenizer(self, filepath: str):
        """
        Save tokenizer to file
        
        Args:
            filepath: Path to save tokenizer
        """
        with open(filepath, 'wb') as f:
            pickle.dump(self.tokenizer, f)
        print(f"Tokenizer saved to {filepath}")
    
    def load_tokenizer(self, filepath: str):
        """
        Load tokenizer from file
        
        Args:
            filepath: Path to tokenizer file
        """
        with open(filepath, 'rb') as f:
            self.tokenizer = pickle.load(f)
        print(f"Tokenizer loaded from {filepath}")
    
    def preprocess_single_text(self, text: str) -> np.ndarray:
        """
        Preprocess a single text for prediction
        
        Args:
            text: Single text to preprocess
            
        Returns:
            Padded sequence as numpy array
        """
        # Clean text
        cleaned = self.clean_text(text)
        
        # Remove stopwords
        cleaned = self.remove_stopwords(cleaned)
        
        # Tokenize and pad
        sequence = self.tokenizer.texts_to_sequences([cleaned])
        padded = pad_sequences(
            sequence,
            maxlen=self.max_sequence_length,
            padding='post',
            truncating='post'
        )
        
        return padded
