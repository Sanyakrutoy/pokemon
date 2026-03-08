# Pokemon Legendary Classifier

A binary classification task to identify "Legendary" status based on a Pokemon's base combat statistics.

### Technical Stack:
* **Library**: Scikit-learn (**RandomForestClassifier**).
* **Feature Engineering**: Engineered an aggregate `Total` feature (sum of all stats), which significantly boosted model performance.

### Metrics & Evaluation:
* **Accuracy**: 0.96.
* **Recall**: 0.50 (targeting the rare Legendary class).
* **Project Insight**: Despite high overall accuracy, the model highlighted the challenges of imbalanced datasets, providing a great case study for Precision-Recall trade-offs.
