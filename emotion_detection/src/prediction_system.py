"""
Prediction System Module for Emotion Detection
Handles real-time prediction on new customer feedback
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from typing import Tuple, Dict
import pickle
import os


class EmotionPredictor:
    """
    Make predictions on new customer feedback
    """
    
    def __init__(self, model_path: str = None, tokenizer_path: str = None):
        """
        Initialize predictor
        
        Args:
            model_path: Path to saved model
            tokenizer_path: Path to saved tokenizer
        """
        self.model = None
        self.tokenizer = None
        self.max_sequence_length = 100
        
        self.emotion_labels = {
            0: 'joy',
            1: 'Satisfied',
            2: 'Neutral',
            3: 'Frustrated',
            4: 'Anger',
            5: 'sad'
        }
        
        self.emotion_descriptions = {
            'joy': 'Customer is very satisfied and delighted',
            'Satisfied': 'Customer is satisfied with the service',
            'Neutral': 'Customer feedback is neutral',
            'Frustrated': 'Customer is frustrated with the service',
            'Anger': 'Customer is very Anger and dissatisfied',
            'sad': 'Customer is sad with the service'
        }
        
        self.emotion_actions = {
            'joy': ['Send thank you message', 'Ask for referral', 'Offer loyalty rewards'],
            'Satisfied': ['Send appreciation message', 'Suggest upsell products'],
            'Neutral': ['Follow up with service quality feedback', 'Understand pain points'],
            'Frustrated': ['Offer immediate assistance', 'Provide escalation support'],
            'Anger': ['Prioritize complaint resolution', 'Offer compensation if needed'],
            'sad': ['Personal follow-up call', 'Detailed explanation and resolution']
        }
        
        if model_path and tokenizer_path:
            self.load_model(model_path)
            self.load_tokenizer(tokenizer_path)
    
    def load_model(self, model_path: str):
        """
        Load trained model
        
        Args:
            model_path: Path to model file
        """
        try:
            self.model = keras.models.load_model(model_path)
            print(f"Model loaded from {model_path}")
        except Exception as e:
            print(f"Error loading model: {e}")
    
    def load_tokenizer(self, tokenizer_path: str):
        """
        Load tokenizer
        
        Args:
            tokenizer_path: Path to tokenizer file
        """
        try:
            with open(tokenizer_path, 'rb') as f:
                self.tokenizer = pickle.load(f)
            print(f"Tokenizer loaded from {tokenizer_path}")
        except Exception as e:
            print(f"Error loading tokenizer: {e}")
    
    def set_max_sequence_length(self, length: int):
        """
        Set maximum sequence length
        
        Args:
            length: Maximum sequence length
        """
        self.max_sequence_length = length
    
    def preprocess_text(self, text: str) -> np.ndarray:
        """
        Preprocess single text for prediction
        
        Args:
            text: Input text
            
        Returns:
            Preprocessed and padded sequence
        """
        import re
        from nltk.corpus import stopwords
        
        # Convert to lowercase
        text = text.lower()
        
        # Remove URLs
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        
        # Remove email
        text = re.sub(r'\S+@\S+', '', text)
        
        # Remove special characters
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        # Remove stopwords
        stop_words = set(stopwords.words('english'))
        words = text.split()
        filtered_words = [w for w in words if w not in stop_words]
        text = ' '.join(filtered_words)
        
        return text
    
    def predict(self, text: str) -> Tuple[str, float, Dict]:
        """
        Predict emotion from text
        
        Args:
            text: Customer feedback text
            
        Returns:
            Tuple of (emotion_label, confidence_score, detailed_results)
        """
        if self.model is None or self.tokenizer is None:
            return None, None, {'error': 'Model or tokenizer not loaded'}
        
        # Preprocess text
        processed_text = self.preprocess_text(text)
        
        # Tokenize
        sequence = self.tokenizer.texts_to_sequences([processed_text])
        
        # Pad
        from tensorflow.keras.preprocessing.sequence import pad_sequences
        padded = pad_sequences(
            sequence,
            maxlen=self.max_sequence_length,
            padding='post',
            truncating='post'
        )
        
        # Predict
        predictions = self.model.predict(padded, verbose=0)
        confidence_scores = predictions[0]
        
        # Get predicted emotion
        predicted_class = np.argmax(confidence_scores)
        predicted_emotion = self.emotion_labels[predicted_class]
        confidence = float(confidence_scores[predicted_class])
        
        # Prepare detailed results
        results = {
            'predicted_emotion': predicted_emotion,
            'confidence': confidence,
            'processed_text': processed_text,
            'all_predictions': {
                self.emotion_labels[i]: float(confidence_scores[i])
                for i in range(len(self.emotion_labels))
            },
            'description': self.emotion_descriptions[predicted_emotion],
            'recommended_actions': self.emotion_actions[predicted_emotion]
        }
        
        return predicted_emotion, confidence, results
    
    def predict_batch(self, texts: list) -> list:
        """
        Predict emotions for multiple texts
        
        Args:
            texts: List of text samples
            
        Returns:
            List of prediction results
        """
        results = []
        for text in texts:
            emotion, confidence, details = self.predict(text)
            results.append({
                'text': text,
                'emotion': emotion,
                'confidence': confidence,
                'details': details
            })
        
        return results
    
    def print_prediction_report(self, results: Dict):
        """
        Print detailed prediction report
        
        Args:
            results: Prediction results dictionary
        """
        print("\n" + "="*60)
        print("EMOTION DETECTION REPORT")
        print("="*60)
        
        print(f"\nOriginal Text: {results.get('original_text', 'N/A')[:100]}...")
        print(f"Processed Text: {results['processed_text']}")
        
        print(f"\nPredicted Emotion: {results['predicted_emotion']}")
        print(f"Confidence Score: {results['confidence']:.4f} ({results['confidence']*100:.2f}%)")
        
        print(f"\nEmotion Description:")
        print(f"  {results['description']}")
        
        print("\nAll Emotion Probabilities:")
        for emotion, score in results['all_predictions'].items():
            bar_length = int(score * 30)
            bar = '█' * bar_length + '░' * (30 - bar_length)
            print(f"  {emotion:15} {bar} {score:.4f}")
        
        print("\nRecommended Actions:")
        for i, action in enumerate(results['recommended_actions'], 1):
            print(f"  {i}. {action}")
        
        print("\n" + "="*60 + "\n")
    
    def get_sentiment_summary(self, texts: list) -> Dict:
        """
        Get sentiment summary for multiple texts
        
        Args:
            texts: List of customer feedback texts
            
        Returns:
            Summary statistics
        """
        predictions = self.predict_batch(texts)
        
        emotions_count = {emotion: 0 for emotion in self.emotion_labels.values()}
        confidence_scores = []
        
        for pred in predictions:
            emotions_count[pred['emotion']] += 1
            confidence_scores.append(pred['confidence'])
        
        summary = {
            'total_samples': len(texts),
            'emotion_distribution': emotions_count,
            'average_confidence': np.mean(confidence_scores),
            'min_confidence': np.min(confidence_scores),
            'max_confidence': np.max(confidence_scores),
            'std_confidence': np.std(confidence_scores),
            'high_confidence_threshold': 0.8,
            'high_confidence_count': sum(1 for c in confidence_scores if c >= 0.8)
        }
        
        return summary
    
    def print_summary_report(self, summary: Dict):
        """
        Print summary report
        
        Args:
            summary: Summary statistics
        """
        print("\n" + "="*60)
        print("SENTIMENT ANALYSIS SUMMARY")
        print("="*60)
        
        print(f"\nTotal Samples Analyzed: {summary['total_samples']}")
        
        print("\nEmotion Distribution:")
        for emotion, count in summary['emotion_distribution'].items():
            percentage = (count / summary['total_samples']) * 100
            print(f"  {emotion:15}: {count:3} ({percentage:5.1f}%)")
        
        print("\nConfidence Statistics:")
        print(f"  Average Confidence: {summary['average_confidence']:.4f}")
        print(f"  Min Confidence: {summary['min_confidence']:.4f}")
        print(f"  Max Confidence: {summary['max_confidence']:.4f}")
        print(f"  Std Deviation: {summary['std_confidence']:.4f}")
        
        print(f"\nHigh Confidence Predictions (>= {summary['high_confidence_threshold']}):")
        print(f"  Count: {summary['high_confidence_count']} ({summary['high_confidence_count']/summary['total_samples']*100:.1f}%)")
        
        print("\n" + "="*60 + "\n")
