# train_model.py
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
import joblib

# Create a simple synthetic dataset
np.random.seed(42)
data = {
    "month": np.random.randint(1, 13, 200),
    "day_of_week": np.random.randint(0, 7, 200),
    "year": np.random.choice([2020, 2021, 2022, 2023], 200),
    "sales": np.random.randint(100, 1000, 200)
}
df = pd.DataFrame(data)

# Train
X = df[["month", "day_of_week", "year"]]
y = df["sales"]
model = LinearRegression()
model.fit(X, y)

# Save model
joblib.dump(model, "sales_forecast_lr.pkl")
print("✅ Model trained and saved as sales_forecast_lr.pkl")