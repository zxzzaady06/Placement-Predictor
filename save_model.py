import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
import joblib

# Manually create dataset
data = pd.DataFrame({
    "cgpa": [8.5, 7.2, 9.0, 6.5, 7.64],
    "skill_count": [5, 3, 6, 2, 5],
    "internships": [2, 1, 3, 0, 4],
    "projects": [3, 2, 4, 1, 5],
    "certifications": [2, 1, 3, 0, 1],
    "placed": [1, 0, 1, 0, 1]
})

X = data.drop("placed", axis=1)
y = data["placed"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LogisticRegression()
model.fit(X_train, y_train)

joblib.dump(model, "placement_model.pkl")

print("Model saved successfully!")