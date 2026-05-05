"""
Production NLP Classification Pipeline
=======================================
Runs the full pipeline:
1. Load IMDb movie reviews dataset
2. Clean and tokenise text
3. Vectorise with TF-IDF
4. Train 3 models (Logistic Regression, Naive Bayes, SVM)
5. Evaluate and compare F1 scores
6. Save results and plots
"""

from src.data_loader import load_imdb
from src.preprocessor import preprocess
from src.models import train_and_evaluate
from src.visualise import generate_all

def main():
    print("=" * 60)
    print("  NLP Classification Pipeline — IMDb Sentiment Analysis")
    print("=" * 60)

    # Step 1: Load data
    df = load_imdb()

    # Step 2: Preprocess and vectorise
    X_train, X_test, y_train, y_test, vectorizer = preprocess(df)

    # Step 3: Train and evaluate all 3 models
    results = train_and_evaluate(X_train, X_test, y_train, y_test)

    # Step 4: Generate plots
    generate_all(results)

    # Step 5: Print final summary
    print("\n" + "=" * 60)
    print("  FINAL RESULTS SUMMARY")
    print("=" * 60)
    for name, data in results.items():
        print(f"  {name:<25} F1: {data['f1_weighted']}  Accuracy: {data['accuracy']}")
    print("=" * 60)
    print("\nDone! Check results/ folder for metrics.json and plots.")

if __name__ == "__main__":
    main()
