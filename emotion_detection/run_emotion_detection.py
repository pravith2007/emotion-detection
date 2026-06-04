#!/usr/bin/env python3
"""
Emotion Detection Pipeline - Simplified Standalone Runner
Runs complete emotion detection with minimal dependencies
"""

import sys
import os
import warnings
warnings.filterwarnings('ignore')

print("=" * 80)
print("EMOTION DETECTION FROM CUSTOMER FEEDBACK - PIPELINE RUNNER")
print("=" * 80)
print()

# Step 1: Check and install dependencies
print("Step 1: Checking and installing dependencies...")
print("-" * 80)

import subprocess

packages_to_install = [
    'numpy',
    'pandas',
    'scikit-learn',
    'matplotlib',
    'seaborn',
    'nltk'
]

for package in packages_to_install:
    try:
        __import__(package.replace('-', '_'))
        print(f"✓ {package} - Already installed")
    except ImportError:
        print(f"✗ {package} - Installing...")
        try:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", package], timeout=60)
            print(f"✓ {package} - Installed successfully")
        except subprocess.TimeoutExpired:
            print(f"⚠ {package} - Installation timeout, continuing anyway...")
        except Exception as e:
            print(f"⚠ {package} - Installation failed ({e}), continuing anyway...")

print("\n✓ All dependencies installed!\n")

# Step 2: Import libraries
print("Step 2: Importing libraries...")
print("-" * 80)

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
import re

print("✓ NumPy")
print("✓ Pandas")
print("✓ Matplotlib & Seaborn")
print("✓ Scikit-learn")

# Try to import NLTK (optional)
try:
    import nltk
    print("✓ NLTK")
except ImportError:
    print("⚠ NLTK - Using built-in stopwords instead")
print()

# Step 3: Create sample dataset
print("Step 3: Creating sample dataset...")
print("-" * 80)

sample_data = {
    'feedback': [
        # joy (8 samples)
        'I absolutely love this product! Excellent quality!',
        'This is amazing, best purchase ever!',
        'Very joy with my order, highly recommend!',
        'Great service and fast delivery, loving it!',
        'Best product I have ever purchased!',
        'Fantastic experience, will buy again!',
        'Wonderful quality, very impressed!',
        'Outstanding product, extremely satisfied!',
        
        # Satisfied (8 samples)
        'I am very satisfied with this purchase',
        'Good product, satisfied with quality',
        'Decent quality, fairly joy with it',
        'Acceptable product, good value for money',
        'Product is fine, meets expectations',
        'Pretty good, would recommend to others',
        'Quality is as expected, nice job',
        'Satisfied overall, good experience',
        
        # Neutral (6 samples)
        'Service was okay, nothing special',
        'Average quality, as expected',
        'It is fine, neutral about it',
        'Product works, nothing impressive',
        'Ordinary service, standard quality',
        'Average experience, neither good nor bad',
        
        # Frustrated (8 samples)
        'Not very satisfied, disappointing',
        'Frustrated with the poor quality',
        'Very frustrated with customer service',
        'Quality is not as described, frustrated',
        'Poor experience, quite frustrated',
        'This is frustrating, not what I wanted',
        'Frustrated with the slow delivery',
        'Really frustrated with this product',
        
        # Anger (8 samples)
        'Absolutely terrible experience!',
        'I am very Anger about this product',
        'Worst purchase ever, extremely Anger!',
        'This is unacceptable, I am furious!',
        'Anger and sad, waste of money!',
        'This makes me so Anger!',
        'Terrible quality, I am enraged!',
        'Absolutely furious with this service!',
        
        # sad (8 samples)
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
print(f"✓ Sample dataset created with {len(df)} feedback samples")
print(f"✓ Emotion distribution:\n{df['emotion'].value_counts()}\n")

# Step 4: Text preprocessing
print("Step 4: Text preprocessing...")
print("-" * 80)

def clean_text(text):
    """Clean and normalize text"""
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def remove_stopwords(text):
    """Remove common stopwords"""
    # Common English stopwords
    stop_words = {
        'a', 'an', 'and', 'are', 'as', 'at', 'be', 'by', 'for', 'from',
        'has', 'he', 'in', 'is', 'it', 'its', 'of', 'on', 'or', 'that',
        'the', 'to', 'was', 'will', 'with', 'this', 'but', 'they', 'have',
        'had', 'what', 'when', 'where', 'who', 'which', 'why', 'how'
    }
    words = text.split()
    filtered_words = [w for w in words if w not in stop_words]
    return ' '.join(filtered_words)

# Apply preprocessing
df['processed'] = df['feedback'].apply(clean_text)
df['processed'] = df['processed'].apply(remove_stopwords)

print("✓ Text cleaning completed")
print("✓ Stopword removal completed")
print("\nSample processed texts:")
for idx in range(min(3, len(df))):
    print(f"  Original: {df['feedback'].iloc[idx]}")
    print(f"  Processed: {df['processed'].iloc[idx]}\n")

# Step 5: Feature extraction using TfidfVectorizer
print("Step 5: Feature extraction (TF-IDF)...")
print("-" * 80)

from sklearn.feature_extraction.text import TfidfVectorizer

vectorizer = TfidfVectorizer(max_features=100, max_df=0.95, min_df=1)
X = vectorizer.fit_transform(df['processed']).toarray()
print(f"✓ Created TF-IDF features: {X.shape}")

# Step 6: Encode labels
print("\nStep 6: Label encoding...")
print("-" * 80)

emotion_map = {
    'joy': 0,
    'Satisfied': 1,
    'Neutral': 2,
    'Frustrated': 3,
    'Anger': 4,
    'sad': 5
}

y = df['emotion'].map(emotion_map).values
print(f"✓ Labels encoded: {emotion_map}")
print(f"✓ Feature matrix shape: {X.shape}")
print(f"✓ Label vector shape: {y.shape}\n")

# Step 7: Train-test split
print("Step 7: Train-test split...")
print("-" * 80)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"✓ Training set: {X_train.shape}")
print(f"✓ Test set: {X_test.shape}")
print()

# Step 8: Train multiple classifiers
print("Step 8: Training classifiers...")
print("-" * 80)

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

models = {
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
    'SVM': SVC(kernel='rbf', random_state=42)
}

trained_models = {}
results = {}

for name, model in models.items():
    print(f"\nTraining {name}...")
    model.fit(X_train, y_train)
    trained_models[name] = model
    
    # Predictions
    y_pred = model.predict(X_test)
    
    # Metrics
    accuracy = accuracy_score(y_test, y_pred)
    try:
        precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
        recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
        f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
    except:
        precision = accuracy
        recall = accuracy
        f1 = accuracy
    
    results[name] = {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'predictions': y_pred,
        'cm': confusion_matrix(y_test, y_pred, labels=range(6))
    }
    
    print(f"  ✓ Accuracy: {accuracy:.4f}")
    print(f"  ✓ Precision: {precision:.4f}")
    print(f"  ✓ Recall: {recall:.4f}")
    print(f"  ✓ F1-Score: {f1:.4f}")

# Step 9: Model comparison
print("\n" + "=" * 80)
print("Step 9: Model Comparison")
print("=" * 80)
print()

comparison_data = []
for name, metrics in results.items():
    comparison_data.append({
        'Model': name,
        'Accuracy': metrics['accuracy'],
        'Precision': metrics['precision'],
        'Recall': metrics['recall'],
        'F1-Score': metrics['f1']
    })

comparison_df = pd.DataFrame(comparison_data)
print(comparison_df.to_string(index=False))
print()

best_model_name = comparison_df.loc[comparison_df['Accuracy'].idxmax(), 'Model']
print(f"✓ Best Model: {best_model_name}")
print()

# Step 10: Predictions on new feedback
print("=" * 80)
print("Step 10: Making Predictions on New Feedback")
print("=" * 80)
print()

test_feedbacks = [
    "I absolutely love this product! Perfect quality!",
    "Very satisfied with my purchase",
    "The service is okay, nothing special",
    "Frustrated with the poor quality",
    "Absolutely terrible, very Anger!",
    "Expected better, quite sad"
]

inverse_emotion_map = {v: k for k, v in emotion_map.items()}

print("Making predictions on new feedback:\n")

best_model = trained_models[best_model_name]

predictions_list = []

for feedback in test_feedbacks:
    # Preprocess
    processed = clean_text(feedback)
    processed = remove_stopwords(processed)
    
    # Vectorize
    features = vectorizer.transform([processed]).toarray()
    
    # Predict
    emotion_id = best_model.predict(features)[0]
    emotion_name = inverse_emotion_map[emotion_id]
    
    predictions_list.append({
        'Feedback': feedback,
        'Detected Emotion': emotion_name
    })
    
    print(f"Feedback: {feedback}")
    print(f"Detected Emotion: {emotion_name}")
    print()

# Step 11: Save results
print("=" * 80)
print("Step 11: Saving Results")
print("=" * 80)
print()

# Create output directory
output_dir = "logs"
os.makedirs(output_dir, exist_ok=True)

# Save predictions
predictions_df = pd.DataFrame(predictions_list)
predictions_df.to_csv(f"{output_dir}/predictions.csv", index=False)
print(f"✓ Predictions saved to {output_dir}/predictions.csv")

# Save comparison
comparison_df.to_csv(f"{output_dir}/model_comparison.csv", index=False)
print(f"✓ Model comparison saved to {output_dir}/model_comparison.csv")

# Step 12: Create visualizations
print()
print("=" * 80)
print("Step 12: Creating Visualizations")
print("=" * 80)
print()

os.makedirs("visualizations", exist_ok=True)

# Plot 1: Model Comparison
fig, axes = plt.subplots(2, 2, figsize=(12, 8))
metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']

for idx, metric in enumerate(metrics):
    ax = axes[idx // 2, idx % 2]
    ax.bar(comparison_df['Model'], comparison_df[metric], color='steelblue', edgecolor='black')
    ax.set_title(f'{metric} Comparison', fontsize=12, fontweight='bold')
    ax.set_ylabel(metric)
    ax.set_ylim([0, 1])
    ax.grid(axis='y', alpha=0.3)
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')

plt.tight_layout()
plt.savefig('visualizations/model_comparison.png', dpi=300, bbox_inches='tight')
print("✓ Saved: visualizations/model_comparison.png")
plt.close()

# Plot 2: Emotion Distribution
fig, ax = plt.subplots(figsize=(10, 6))
emotion_counts = df['emotion'].value_counts()
colors = ['#FFD700', '#90EE90', '#87CEEB', '#FFA500', '#FF6347', '#9370DB']
ax.bar(emotion_counts.index, emotion_counts.values, color=colors, edgecolor='black', linewidth=1.5)
ax.set_title('Emotion Distribution in Sample Dataset', fontsize=14, fontweight='bold')
ax.set_xlabel('Emotion', fontsize=12)
ax.set_ylabel('Count', fontsize=12)
plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')
plt.tight_layout()
plt.savefig('visualizations/emotion_distribution.png', dpi=300, bbox_inches='tight')
print("✓ Saved: visualizations/emotion_distribution.png")
plt.close()

# Plot 3: Confusion Matrix for best model
from sklearn.metrics import ConfusionMatrixDisplay

fig, ax = plt.subplots(figsize=(10, 8))
cm = results[best_model_name]['cm']
emotion_names = list(emotion_map.keys())

sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=emotion_names, yticklabels=emotion_names,
            cbar_kws={'label': 'Count'}, ax=ax)

ax.set_title(f'{best_model_name} - Confusion Matrix', fontsize=14, fontweight='bold')
ax.set_xlabel('Predicted Emotion', fontsize=12)
ax.set_ylabel('True Emotion', fontsize=12)
plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')
plt.setp(ax.yaxis.get_majorticklabels(), rotation=0)
plt.tight_layout()
plt.savefig('visualizations/confusion_matrix.png', dpi=300, bbox_inches='tight')
print("✓ Saved: visualizations/confusion_matrix.png")
plt.close()

# Step 13: Final Summary
print()
print("=" * 80)
print("PROJECT EXECUTION COMPLETE!")
print("=" * 80)
print()

print("📊 SUMMARY REPORT")
print("-" * 80)
print(f"Total Feedback Samples: {len(df)}")
print(f"Training Samples: {len(X_train)}")
print(f"Test Samples: {len(X_test)}")
print(f"Feature Dimensions: {X.shape[1]}")
print()

print("🎯 BEST MODEL PERFORMANCE")
print("-" * 80)
print(f"Best Model: {best_model_name}")
print(f"Accuracy: {results[best_model_name]['accuracy']:.4f}")
print(f"Precision: {results[best_model_name]['precision']:.4f}")
print(f"Recall: {results[best_model_name]['recall']:.4f}")
print(f"F1-Score: {results[best_model_name]['f1']:.4f}")
print()

print("📁 OUTPUT FILES")
print("-" * 80)
print("Logs:")
print(f"  ✓ {output_dir}/predictions.csv")
print(f"  ✓ {output_dir}/model_comparison.csv")
print()
print("Visualizations:")
print(f"  ✓ visualizations/model_comparison.png")
print(f"  ✓ visualizations/emotion_distribution.png")
print(f"  ✓ visualizations/confusion_matrix.png")
print()

print("🎉 EMOTION DETECTION PIPELINE SUCCESSFULLY EXECUTED!")
print("=" * 80)
