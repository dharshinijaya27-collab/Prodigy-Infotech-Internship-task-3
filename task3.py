import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

# Load dataset
data = pd.read_csv("C:/Users/acer/OneDrive/Desktop/Task 3/bank.csv", sep=';')

# Convert all categorical columns properly
data = pd.get_dummies(data, drop_first=True)

# Split input & output
X = data.drop('y_yes', axis=1)   # target becomes y_yes after encoding
y = data['y_yes']

# Train test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Model
model = DecisionTreeClassifier()
model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# Accuracy
print("Accuracy:", accuracy_score(y_test, y_pred))