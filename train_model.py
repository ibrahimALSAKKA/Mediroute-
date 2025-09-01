import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
import joblib
import numpy as np

# Load your CSV
df = pd.read_csv("beirut_hospital_30days_30min.csv")

# Extract hour and day from timestamp
df['hour'] = pd.to_datetime(df['timestamp']).dt.hour
df['day_of_week'] = pd.to_datetime(df['timestamp']).dt.dayofweek

# Encode categorical data
df['hospital_id'] = df['hospital_id'].astype('category').cat.codes
df['department'] = df['department'].astype('category').cat.codes

# Simulate ETA for now (later we’ll get real ETAs)
np.random.seed(42)
df['ETA'] = np.random.randint(5, 30, size=len(df))  # minutes

# Target = ETA + estimated wait time
df['total_time'] = df['ETA'] + df['estimated_waitime']

# Features & target
features = ['ETA','hospital_id','department','occupancy_rate','available_beds','hour','day_of_week']
X = df[features]
y = df['total_time']

# Split train/test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42)
model.fit(X_train, y_train)

# Save model
joblib.dump(model, "total_time_model.pkl")
print("Model trained!")
