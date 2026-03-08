"""
Pokemon Legendary Classification
Model: RandomForestClassifier
Features: HP, Attack, Defense, Sp. Atk, Sp. Def, Speed
Feature Engineering: Added 'Total' (sum of all stats) to improve accuracy
Metric: Classification Report (Precision/Recall/F1-score)
"""


import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report

df = pd.read_csv('pokemon_data.csv')

df['Total'] = df['HP'] + df['Attack'] + df['Defense'] + df['Sp. Atk'] + df['Sp. Def'] + df['Speed']
features = ['HP', 'Attack', 'Defense', 'Sp. Atk', 'Sp. Def', 'Speed', 'Total']
X = df[features]
y = df['Legendary']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestClassifier()

model.fit(X_train, y_train)
pred = model.predict(X_test)
print(classification_report(y_test, pred))


importances = model.feature_importances_
for f, imp in zip(features, importances):
    print(f, imp)


