import os
from typing import List, Tuple
import argparse

from text_data import load_data


def build_dataset() -> Tuple[List[str], List[str]]:
    category_lines, all_categories = load_data()
    # Expect categories like ['Fake', 'Real'] (order may vary)
    X: List[str] = []
    y: List[str] = []
    for category in all_categories:
        lines = category_lines[category]
        X.extend(lines)
        y.extend([category] * len(lines))
    return X, y


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--interactive", action="store_true", help="Enter REPL after training")
    args = parser.parse_args()

    X, y = build_dataset()

    # Lazy import to keep this file importable without sklearn installed
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score, classification_report

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    clf = Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    analyzer="word",
                    ngram_range=(1, 2),
                    min_df=1,
                    max_df=0.95,
                ),
            ),
            ("logreg", LogisticRegression(max_iter=2000, n_jobs=None)),
        ]
    )

    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"Validation accuracy: {acc:.3f}")
    print(classification_report(y_test, y_pred))

    if not args.interactive:
        return

    # Interactive prediction
    print("Type text to classify as Real/Fake (or 'quit'):")
    while True:
        try:
            text = input("> ")
        except EOFError:
            break
        if text.strip().lower() == "quit":
            break
        label = clf.predict([text])[0]
        proba = max(clf.predict_proba([text])[0]) if hasattr(clf, "predict_proba") else None
        if proba is None:
            print(f"Prediction: {label}")
        else:
            print(f"Prediction: {label} (confidence {proba:.2f})")


if __name__ == "__main__":
    main()