"""
Emotion Detection Web Application - Flask Server
Serves a front-end interface for emotion detection from customer feedback
"""

from flask import Flask, render_template, request, jsonify
import numpy as np
import pandas as pd
import os
from pathlib import Path
import json
from datetime import datetime

# Import emotion detection components
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
import re

# Initialize Flask app
app = Flask(__name__)
app.config['JSON_SORT_KEYS'] = False

# Emotion mapping and colors
EMOTION_MAP = {
    0: 'joy',
    1: 'Satisfied',
    2: 'Neutral',
    3: 'Frustrated',
    4: 'Anger',
    5: 'sad'
}

EMOTION_COLORS = {
    'joy': '#4CAF50',
    'Satisfied': '#2196F3',
    'Neutral': '#9E9E9E',
    'Frustrated': '#FF9800',
    'Anger': '#F44336',
    'sad': '#9C27B0'
}

EMOTION_DESCRIPTIONS = {
    'joy': 'Positive and delighted with the experience',
    'Satisfied': 'Content and pleased with the product/service',
    'Neutral': 'Neither positive nor negative, indifferent',
    'Frustrated': 'Annoyed and dissatisfied with the experience',
    'Anger': 'Very upset and hostile about the situation',
    'sad': 'Let down and unsatisfied with expectations'
}

# Global model and vectorizer
MODEL = None
VECTORIZER = None
TRAINING_DATA = None

def clean_text(text):
    """Clean and normalize text"""
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def remove_stopwords(text):
    """Remove common stopwords"""
    stop_words = {
        'a', 'an', 'and', 'are', 'as', 'at', 'be', 'by', 'for', 'from',
        'has', 'he', 'in', 'is', 'it', 'its', 'of', 'on', 'or', 'that',
        'the', 'to', 'was', 'will', 'with', 'this', 'but', 'they', 'have',
        'had', 'what', 'when', 'where', 'who', 'which', 'why', 'how'
    }
    words = text.split()
    filtered_words = [w for w in words if w not in stop_words]
    return ' '.join(filtered_words)

def train_model():
    """Train the emotion detection model"""
    global MODEL, VECTORIZER
    
    # Create training data
    sample_data = {
        'feedback': [
            # joy (8)
            'I absolutely love this product! Excellent quality!',
            'This is amazing, best purchase ever!',
            'Very joy with my order, highly recommend!',
            'Great service and fast delivery, loving it!',
            'Best product I have ever purchased!',
            'Fantastic experience, will buy again!',
            'Wonderful quality, very impressed!',
            'Outstanding product, extremely satisfied!',
            # Satisfied (8)
            'I am very satisfied with this purchase',
            'Good product, satisfied with quality',
            'Decent quality, fairly joy with it',
            'Acceptable product, good value for money',
            'Product is fine, meets expectations',
            'Pretty good, would recommend to others',
            'Quality is as expected, nice job',
            'Satisfied overall, good experience',
            # Neutral (6)
            'Service was okay, nothing special',
            'Average quality, as expected',
            'It is fine, neutral about it',
            'Product works, nothing impressive',
            'Ordinary service, standard quality',
            'Average experience, neither good nor bad',
            # Frustrated (8)
            'Not very satisfied, disappointing',
            'Frustrated with the poor quality',
            'Very frustrated with customer service',
            'Quality is not as described, frustrated',
            'Poor experience, quite frustrated',
            'This is frustrating, not what I wanted',
            'Frustrated with the slow delivery',
            'Really frustrated with this product',
            # Anger (8)
            'Absolutely terrible experience!',
            'I am very Anger about this product',
            'Worst purchase ever, extremely Anger!',
            'This is unacceptable, I am furious!',
            'Anger and sad, waste of money!',
            'This makes me so Anger!',
            'Terrible quality, I am enraged!',
            'Absolutely furious with this service!',
            # sad (8)
            'Very sad with quality',
            'Expected much better, sad',
            'Let down by this product, sad',
            'Really sad with the results',
            'So sad, not worth the price',
            'Very let down, quite sad',
            'sad with the poor service',
            'Expected better, feeling sad'
        ],
        'emotion': [
            # joy (8)
            'joy', 'joy', 'joy', 'joy', 'joy', 'joy', 'joy', 'joy',
            # Satisfied (8)
            'Satisfied', 'Satisfied', 'Satisfied', 'Satisfied', 'Satisfied', 'Satisfied', 'Satisfied', 'Satisfied',
            # Neutral (6)
            'Neutral', 'Neutral', 'Neutral', 'Neutral', 'Neutral', 'Neutral',
            # Frustrated (8)
            'Frustrated', 'Frustrated', 'Frustrated', 'Frustrated', 'Frustrated', 'Frustrated', 'Frustrated', 'Frustrated',
            # Anger (8)
            'Anger', 'Anger', 'Anger', 'Anger', 'Anger', 'Anger', 'Anger', 'Anger',
            # sad (8)
            'sad', 'sad', 'sad', 'sad', 'sad', 'sad', 'sad', 'sad'
        ]
    }
    
    df = pd.DataFrame(sample_data)
    
    # Preprocess
    df['processed'] = df['feedback'].apply(clean_text)
    df['processed'] = df['processed'].apply(remove_stopwords)
    
    # Create emotion encoding
    emotion_map_encode = {
        'joy': 0, 'Satisfied': 1, 'Neutral': 2,
        'Frustrated': 3, 'Anger': 4, 'sad': 5
    }
    
    # Vectorize
    VECTORIZER = TfidfVectorizer(max_features=100, max_df=0.95, min_df=1)
    X = VECTORIZER.fit_transform(df['processed']).toarray()
    y = df['emotion'].map(emotion_map_encode).values
    
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Train SVM (best performer)
    MODEL = SVC(kernel='rbf', random_state=42, probability=True)
    MODEL.fit(X_train, y_train)
    
    print("✓ Model trained successfully")

def predict_emotion(feedback):
    """Predict emotion from feedback"""
    global MODEL, VECTORIZER
    
    if MODEL is None or VECTORIZER is None:
        return None
    
    # Preprocess
    processed = clean_text(feedback)
    processed = remove_stopwords(processed)
    
    # Vectorize
    features = VECTORIZER.transform([processed]).toarray()
    
    # Predict
    emotion_id = MODEL.predict(features)[0]
    emotion_name = EMOTION_MAP[emotion_id]
    
    # Get confidence
    try:
        probabilities = MODEL.decision_function(features)[0]
        confidence = float(np.max(np.abs(probabilities)))
    except:
        confidence = 0.5
    
    return {
        'emotion': emotion_name,
        'confidence': min(confidence, 1.0),
        'color': EMOTION_COLORS[emotion_name],
        'description': EMOTION_DESCRIPTIONS[emotion_name]
    }

# Routes
@app.route('/')
def index():
    """Serve the main page"""
    return render_template('index.html')

@app.route('/api/predict', methods=['POST'])
def api_predict():
    """API endpoint for emotion prediction"""
    try:
        data = request.json
        feedback = data.get('feedback', '').strip()
        
        if not feedback:
            return jsonify({'error': 'Feedback text is required'}), 400
        
        if len(feedback) < 3:
            return jsonify({'error': 'Feedback must be at least 3 characters'}), 400
        
        result = predict_emotion(feedback)
        
        return jsonify({
            'success': True,
            'feedback': feedback,
            'prediction': result,
            'timestamp': datetime.now().isoformat()
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/emotions', methods=['GET'])
def api_emotions():
    """Get emotion reference data"""
    emotions = []
    for emotion_id, emotion_name in EMOTION_MAP.items():
        emotions.append({
            'id': emotion_id,
            'name': emotion_name,
            'color': EMOTION_COLORS[emotion_name],
            'description': EMOTION_DESCRIPTIONS[emotion_name]
        })
    return jsonify({'emotions': emotions})

@app.route('/api/status', methods=['GET'])
def api_status():
    """Get system status"""
    return jsonify({
        'status': 'running',
        'model': 'SVM (Support Vector Machine)',
        'emotions': list(EMOTION_MAP.values()),
        'timestamp': datetime.now().isoformat()
    })

if __name__ == '__main__':
    print("=" * 80)
    print("EMOTION DETECTION WEB APPLICATION")
    print("=" * 80)
    print("\n📚 Training model...")
    train_model()
    
    print("\n🚀 Starting Flask server...")
    print("\n📍 Access the application at: http://localhost:5000")
    print("   or: http://127.0.0.1:5000\n")
    print("Press Ctrl+C to stop the server\n")
    
    app.run(debug=True, host='127.0.0.1', port=5000)
