# -*- coding: utf-8 -*-
"""
Created on Sun Aug 31 21:54:30 2025

@author: dell
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt

# 1. Load the CSV
df = pd.read_csv("beirut_hospital_30days_30min.csv", parse_dates=["timestamp"])

# 2. Convert Hospital and Department to categorical numeric codes
df["hospital_id"] = df["hospital_id"].astype("category").cat.codes
df["department"] = df["department"].astype("category").cat.codes

# 3. Extract Hour and DayOfWeek from Timestamp
df["Hour"] = df["timestamp"].dt.hour
df["DayOfWeek"] = df["timestamp"].dt.dayofweek

# 4. Define features and target
features = [
    "hospital_id", "department", "total_beds", "occupied_beds",
    "available_beds", "occupancy_rate", "Hour", "DayOfWeek"
]
X = df[features]
y = df["estimated_waitime"]

# 6. Split data into train and test sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 5. Train RandomForestRegressor with specified hyperparameters
model = RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42)
model.fit(X_train, y_train)

# 7. Evaluate the model
y_pred = model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
print("Mean Squared Error:", mse)
print("R^2 Score:", r2)

# 8. Output predictions for the test set
output = X_test.copy()
output["Actual_WaitTime"] = y_test.values
output["Predicted_WaitTime"] = y_pred
print(output.head())

# 9. Scatter plot of actual vs predicted wait times
plt.figure(figsize=(8, 6))
plt.scatter(y_test, y_pred, alpha=0.6, edgecolor='k')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
plt.xlabel("Actual Wait Time")
plt.ylabel("Predicted Wait Time")
plt.title("Actual vs Predicted Wait Times")
plt.show()

# 10. Save predictions to a CSV file (optional)
output.to_csv("predicted_wait_times.csv", index=False)