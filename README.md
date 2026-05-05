# Production NLP Classification Pipeline

Multi-class text classification pipeline benchmarking 3 model variants on IMDb sentiment analysis.

## Tech Stack
Python · scikit-learn · NLTK · pandas · matplotlib · seaborn

## Results

### Model Comparison
![F1 Comparison](results/f1_comparison.png)

### Confusion Matrices
![Confusion Matrices](results/confusion_matrices.png)

## Model Benchmarks
| Model | F1 Score | Accuracy |
|---|---|---|
| Logistic Regression | 0.8274 | 82.75% |
| Naive Bayes | 0.8124 | 81.25% |
| **SVM** | **0.8574** | **85.75%** |

SVM outperforms Naive Bayes baseline by 4.5 percentage points.

## Project Structurenlp-classification/
├── src/
│   ├── data_loader.py      # loads IMDb via NLTK
│   ├── preprocessor.py     # cleaning, tokenisation, TF-IDF
│   ├── models.py           # trains LR, NB, SVM — saves metrics
│   └── visualise.py        # confusion matrices, F1 chart
├── results/                # auto-generated metrics + plots
├── main.py                 # master pipeline script
├── requirements.txt
└── README.md## How to Run
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python main.py
```

## Output
- `results/metrics.json` — F1, accuracy, classification report per model
- `results/confusion_matrices.png` — side by side confusion matrices
- `results/f1_comparison.png` — bar chart comparing all 3 models
