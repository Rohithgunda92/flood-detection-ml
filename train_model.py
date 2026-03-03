import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import joblib

np.random.seed(42)

# Simulated realistic dataset
distance = np.random.uniform(1, 300, 1000)
rainfall = np.random.uniform(0, 200, 1000)
elevation = np.random.uniform(1, 500, 1000)

# Flood logic (realistic rule simulation)
flood = (
    (distance < 50) &
    (rainfall > 50) &
    (elevation < 100)
).astype(int)

data = pd.DataFrame({
    "distance": distance,
    "rainfall": rainfall,
    "elevation": elevation,
    "flood": flood
})

X = data[["distance", "rainfall", "elevation"]]
y = data["flood"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LogisticRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("Classification Report:\n", classification_report(y_test, y_pred))

joblib.dump(model, "flood_model.pkl")
print("Model saved successfully!")