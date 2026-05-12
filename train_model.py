import pandas as pd
from sklearn.linear_model import LinearRegression
import pickle

# Simple dataset
data = {
    "tenure": [1, 2, 3, 4, 5],
    "churn": [0, 0, 0, 1, 1]
}

df = pd.DataFrame(data)

# Features and target
X = df[["tenure"]]
y = df["churn"]

# Train model
model = LinearRegression()
model.fit(X, y)

# Save model
pickle.dump(model, open("model.pkl", "wb"))

print("✅ model.pkl file created successfully!")