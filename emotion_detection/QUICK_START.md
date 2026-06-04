# Quick Start Guide - Emotion Detection Project

## 🚀 Get Started in 5 Minutes

### Prerequisites
- Python 3.7+
- pip package manager
- 4GB RAM minimum
- GPU recommended (optional)

---

## Step 1: Setup Environment

```bash
# Navigate to project directory
cd emotion_detection

# Create virtual environment
python -m venv venv

# Activate virtual environment
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

---

## Step 2: Prepare Dataset

### Option A: Use Your Own Dataset (Recommended)
1. Download dataset from [Kaggle](https://www.kaggle.com)
2. Look for sentiment/emotion datasets
3. Save as CSV in `data/` folder
4. Ensure it has 'text' and 'emotion' columns

### Option B: Use Sample Dataset
The notebook will create a sample dataset automatically if no CSV is found.

---

## Step 3: Launch Jupyter Notebook

```bash
jupyter notebook notebooks/Emotion_Detection_Complete_Pipeline.ipynb
```

---

## Step 4: Run Notebook Cells

Execute cells in order:

1. **Installation** - Install packages
2. **Import Libraries** - Load dependencies
3. **Load Dataset** - Read your CSV
4. **Preprocess** - Clean text data
5. **Build Models** - Create 3 models
6. **Train Models** - Train on your data
7. **Evaluate** - Check performance
8. **Predict** - Test on new feedback

---

## Step 5: Make Predictions

```python
# Load predictor
from prediction_system import EmotionPredictor

predictor = EmotionPredictor(
    model_path='models/lstm_best.h5',
    tokenizer_path='models/tokenizer.pkl'
)

# Predict emotion
text = "I love this product! Great quality!"
emotion, confidence, results = predictor.predict(text)

print(f"Emotion: {emotion}")
print(f"Confidence: {confidence:.2%}")
```

---

## 📊 Expected Output

```
Training Results:
- RNN Model:    Accuracy: 0.82, F1: 0.80
- LSTM Model:   Accuracy: 0.86, F1: 0.84
- BiLSTM Model: Accuracy: 0.88, F1: 0.86

✓ Best Model: BiLSTM Model
✓ Visualizations saved to visualizations/
✓ Models saved to models/
```

---

## 🔧 Common Commands

### Train Models
```python
# Already in notebook, just run cells
```

### Make Single Prediction
```python
emotion, confidence, _ = predictor.predict("Your feedback here")
```

### Batch Predictions
```python
feedbacks = ["Feedback 1", "Feedback 2", "Feedback 3"]
results = predictor.predict_batch(feedbacks)
```

### Get Summary
```python
summary = predictor.get_sentiment_summary(feedbacks)
predictor.print_summary_report(summary)
```

---

## 📁 File Organization

After running:
```
emotion_detection/
├── data/
│   └── [your_dataset].csv          ← Place dataset here
├── models/
│   ├── tokenizer.pkl               ← Auto-saved
│   ├── rnn_best.h5                 ← Auto-saved
│   ├── lstm_best.h5                ← Auto-saved
│   └── bilstm_best.h5              ← Auto-saved
├── visualizations/
│   └── [plots].png                 ← Auto-saved
└── logs/
    └── evaluation_results.json     ← Auto-saved
```

---

## 🎯 Emotions to Classify

| ID | Emotion | Typical Words |
|----|---------|---------------|
| 0 | joy | love, amazing, excellent, great |
| 1 | Satisfied | good, pleased, joy, satisfied |
| 2 | Neutral | okay, fine, average, normal |
| 3 | Frustrated | sad, annoyed, frustrated |
| 4 | Anger | terrible, hate, awful, disgusted |
| 5 | sad | sad, letdown, expected better |

---

## ⚠️ Troubleshooting

### Issue: "Module not found"
```bash
# Solution:
pip install -r requirements.txt
```

### Issue: "Out of Memory"
- Reduce `batch_size` from 32 to 16
- Reduce `max_sequence_length` from 100 to 50

### Issue: No CSV file found
- Sample data will be created automatically
- Or place your CSV in `data/` folder

### Issue: Model training too slow
- Use GPU: Install TensorFlow with CUDA support
- Reduce epochs from 50 to 30
- Reduce vocabulary size

---

## 📈 Performance Tips

1. **Better accuracy**: Use larger dataset (5000+ samples)
2. **Faster training**: Use GPU acceleration
3. **Better results**: Balance emotion classes in dataset
4. **Lower latency**: Deploy to production with TensorFlow Serving

---

## 🚀 Next Steps

After quick start:
1. Read full README.md for advanced usage
2. Check ARCHITECTURE.md for system design
3. Explore visualizations in `visualizations/` folder
4. Customize model parameters in notebook
5. Deploy to production if needed

---

## 📚 Resources

- [TensorFlow Documentation](https://www.tensorflow.org/)
- [Keras Guide](https://keras.io/)
- [NLTK Documentation](https://www.nltk.org/)
- [Scikit-learn Guide](https://scikit-learn.org/)

---

## ✅ Checklist

- [ ] Environment setup complete
- [ ] Dataset placed in `data/` folder
- [ ] Dependencies installed
- [ ] Jupyter notebook launched
- [ ] First model trained
- [ ] Predictions working
- [ ] Visualizations saved

---

**That's it! Your emotion detection system is ready to use!** 🎉

For detailed information, see **README.md** and **ARCHITECTURE.md**
