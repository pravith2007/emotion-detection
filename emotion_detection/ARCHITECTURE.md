# Emotion Detection System - Architecture & Flowchart

## System Architecture

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                      EMOTION DETECTION SYSTEM                                │
└─────────────────────────────────────────────────────────────────────────────┘

┌──────────────────────┐
│   INPUT LAYER        │
│                      │
│  Customer Feedback   │
│       (Text)         │
└──────────┬───────────┘
           │
           ▼
┌──────────────────────────────────────────────────────┐
│        DATA PREPROCESSING MODULE                     │
│                                                      │
│  ├─ Text Cleaning (lowercase, remove special chars) │
│  ├─ Stopword Removal                               │
│  ├─ Tokenization (convert to sequences)            │
│  └─ Padding (uniform sequence length)              │
└──────────┬───────────────────────────────────────────┘
           │
           ▼
┌──────────────────────────────────────────────────────┐
│         NEURAL NETWORK LAYER                         │
│                                                      │
│  ┌─────────────────────────────────────────────┐   │
│  │  Embedding Layer                           │   │
│  │  (Convert tokens to dense vectors)         │   │
│  └────────────────┬────────────────────────────┘   │
│                   │                                 │
│       ┌───────────┴───────────┐                     │
│       │                       │                     │
│  ┌────▼──────────┐   ┌─────────▼──────┐            │
│  │  RNN Model    │   │  LSTM Model    │            │
│  │               │   │                │            │
│  │ ┌──────────┐  │   │ ┌────────────┐ │            │
│  │ │ SimpleRNN│  │   │ │  LSTM Cell │ │            │
│  │ │    ×2    │  │   │ │    ×3      │ │            │
│  │ └────┬─────┘  │   │ └─────┬──────┘ │            │
│  │      │        │   │       │        │            │
│  │ ┌────▼─────┐  │   │ ┌─────▼──────┐ │            │
│  │ │ Dropout  │  │   │ │  Dropout   │ │            │
│  │ └────┬─────┘  │   │ └─────┬──────┘ │            │
│  │      │        │   │       │        │            │
│  │ ┌────▼──────────────────┐ │        │            │
│  │ │   Dense Layers        │ │        │            │
│  │ └────┬──────────────────┘ │        │            │
│  └──────┼─────────────────────┘        │            │
│         │                              │            │
│         └──────────────┬────────────────┘            │
│                        │                            │
└────────────────────────┼────────────────────────────┘
                         │
                         ▼
┌──────────────────────────────────────────────────────┐
│         OUTPUT LAYER                                 │
│                                                      │
│  ┌───────────────────────────────────────────────┐  │
│  │  Softmax Layer (6 emotion classes)           │  │
│  │                                               │  │
│  │  [joy, Satisfied, Neutral,                 │  │
│  │   Frustrated, Anger, sad]           │  │
│  └───────────────────────────────────────────────┘  │
│                                                      │
└──────────┬───────────────────────────────────────────┘
           │
           ▼
┌──────────────────────────────────────────────────────┐
│     PREDICTION & CONFIDENCE SCORING                  │
│                                                      │
│  ├─ Emotion Classification                          │
│  ├─ Confidence Score (0-1)                          │
│  └─ Top-N Predictions                              │
└──────────┬───────────────────────────────────────────┘
           │
           ▼
┌──────────────────────────────────────────────────────┐
│      OUTPUT & ACTIONABLE INSIGHTS                    │
│                                                      │
│  ├─ Predicted Emotion Category                      │
│  ├─ Confidence Level                                │
│  ├─ Emotion Description                             │
│  └─ Recommended Actions (CRM Integration)           │
│                                                      │
└──────────────────────────────────────────────────────┘
```

## Data Flow Diagram

```
Customer Feedback
      │
      ▼
┌─────────────────┐
│  Load Dataset   │  (CSV from Kaggle)
└────────┬────────┘
         │
         ▼
┌─────────────────────────────┐
│  Data Exploration           │
│  - Shape, Statistics        │
│  - Missing Values Check     │
│  - Emotion Distribution     │
└────────┬────────────────────┘
         │
         ▼
┌─────────────────────────────┐
│  Text Preprocessing         │
│  - Lowercase                │
│  - Remove Special Chars     │
│  - Remove Stopwords         │
│  - Tokenization             │
│  - Padding                  │
└────────┬────────────────────┘
         │
         ▼
┌─────────────────────────────┐
│  Train-Test Split           │
│  (80% train, 20% test)      │
└────────┬────────────────────┘
         │
         ├─────────────┬─────────────┐
         │             │             │
         ▼             ▼             ▼
    ┌────────┐   ┌─────────┐   ┌──────────┐
    │ RNN    │   │ LSTM    │   │ BiLSTM   │
    │ Model  │   │ Model   │   │ Model    │
    └────┬───┘   └────┬────┘   └────┬─────┘
         │            │             │
         └────────────┼─────────────┘
                      │
                      ▼
         ┌───────────────────────────┐
         │  Train Models             │
         │  (50 epochs)              │
         │  Early Stopping           │
         │  Learning Rate Reduction  │
         └────────┬──────────────────┘
                  │
                  ▼
         ┌───────────────────────────┐
         │  Model Evaluation         │
         │  - Accuracy               │
         │  - Precision/Recall/F1    │
         │  - Confusion Matrix       │
         │  - ROC Curves             │
         └────────┬──────────────────┘
                  │
                  ▼
         ┌───────────────────────────┐
         │  Model Comparison         │
         │  - Select Best Model      │
         │  - Performance Analysis   │
         │  - Visualization          │
         └────────┬──────────────────┘
                  │
                  ▼
         ┌───────────────────────────┐
         │  Save Best Model          │
         │  - Model Weights          │
         │  - Tokenizer              │
         │  - Configuration          │
         └────────┬──────────────────┘
                  │
                  ▼
         ┌───────────────────────────┐
         │  Prediction System        │
         │  - Load Model & Tokenizer │
         │  - Preprocess Input       │
         │  - Generate Predictions   │
         │  - Get Confidence Scores  │
         └───────────────────────────┘
```

## Model Architecture Details

### RNN Model Structure
```
Input → Embedding (128) → Dropout (0.3)
  → SimpleRNN (64, return_seq=True) → Dropout (0.3)
  → SimpleRNN (32) → Dropout (0.2)
  → Dense (64, relu) → Dropout (0.2)
  → Output (6, softmax)
```

### LSTM Model Structure
```
Input → Embedding (128) → Dropout (0.3)
  → LSTM (128, return_seq=True) → Dropout (0.3)
  → LSTM (64, return_seq=True) → Dropout (0.3)
  → LSTM (32) → Dropout (0.2)
  → Dense (64, relu) → Dropout (0.2)
  → Dense (32, relu) → Dropout (0.1)
  → Output (6, softmax)
```

### Bidirectional LSTM Model Structure
```
Input → Embedding (128) → Dropout (0.3)
  → BiLSTM (64, return_seq=True) → Dropout (0.3)
  → BiLSTM (32) → Dropout (0.2)
  → Dense (64, relu) → Dropout (0.2)
  → Output (6, softmax)
```

## Training Pipeline

```
Data Preparation
      │
      ├─→ Create Tokenizer
      │       │
      │       └─→ Vocab Size: 5000
      │           Max Sequence: 100
      │
      ▼
Model Compilation
      │
      ├─→ Optimizer: Adam (lr=0.001)
      ├─→ Loss: Sparse Categorical Crossentropy
      └─→ Metrics: Accuracy
      
      ▼
Training Loop
      │
      ├─→ Batch Size: 32
      ├─→ Epochs: 50
      ├─→ Validation Split: 20%
      │
      └─→ Callbacks:
          ├─ Early Stopping (patience=5)
          ├─ Reduce LR on Plateau (factor=0.5)
          └─ Model Checkpoint (save best)
      
      ▼
Evaluation
      │
      ├─→ Test Set Evaluation
      ├─→ Metrics Calculation
      ├─→ Visualization
      └─→ Model Comparison
```

## Emotion Classification Logic

```
┌──────────────────────────────────┐
│   Confidence Score (Softmax)     │
│                                  │
│  Score > 0.8 → HIGH CONFIDENCE  │
│  Score 0.6-0.8 → MEDIUM         │
│  Score < 0.6 → LOW CONFIDENCE   │
│                                  │
│  Prediction = argmax(scores)     │
└──────────────────────────────────┘

Emotion Labels:
  0 → joy (Positive)
  1 → Satisfied (Positive)
  2 → Neutral (Neutral)
  3 → Frustrated (Negative)
  4 → Anger (Negative)
  5 → sad (Negative)
```

## System Components

### 1. Data Preprocessing Module
- Handles data loading from Kaggle
- Text cleaning and normalization
- Tokenization and padding
- Train-test split with stratification

### 2. Model Builder Module
- Simple RNN implementation
- LSTM implementation
- Bidirectional LSTM implementation
- Model compilation and callbacks

### 3. Evaluation Module
- Comprehensive metrics calculation
- Confusion matrix generation
- Per-class performance analysis
- Model comparison utilities

### 4. Visualization Module
- Training history plots
- Confusion matrix heatmaps
- Emotion distribution charts
- Model comparison visualizations
- ROC curves for multiclass
- Confidence distribution plots

### 5. Prediction System
- Real-time emotion detection
- Batch prediction processing
- Confidence score generation
- Actionable insights generation
- Summary statistics

### 6. Main Orchestrator (Jupyter Notebook)
- Integrates all components
- Demonstrates complete pipeline
- Generates reports and visualizations
- Provides interactive prediction interface

## File Structure

```
emotion_detection/
├── data/
│   └── [Kaggle dataset CSV files]
├── notebooks/
│   └── Emotion_Detection_Complete_Pipeline.ipynb
├── models/
│   ├── rnn_best.h5
│   ├── lstm_best.h5
│   └── tokenizer.pkl
├── src/
│   ├── __init__.py
│   ├── data_preprocessing.py
│   ├── model_builder.py
│   ├── evaluation.py
│   ├── visualization.py
│   └── prediction_system.py
├── visualizations/
│   └── [Generated plots and charts]
├── logs/
│   └── [Training logs and results]
└── README.md
```

## Key Features

1. **Multi-Model Comparison**: Train RNN, LSTM, and Bidirectional LSTM
2. **Comprehensive Evaluation**: Multiple metrics for thorough analysis
3. **Rich Visualizations**: Charts for understanding model performance
4. **Real-time Predictions**: Classify emotions from new feedback
5. **Actionable Insights**: Generate recommendations based on emotions
6. **Modular Design**: Reusable components for extensibility
7. **Production Ready**: Model persistence and loading capabilities
