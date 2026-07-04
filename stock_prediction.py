import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

# -----------------------------
# Download Stock Data
# -----------------------------
ticker = "AAPL"

df = yf.download(
    ticker,
    start="2018-01-01",
    end="2024-12-31"
)

print(df.head())

# -----------------------------
# Feature Engineering
# -----------------------------
df["MA5"] = df["Close"].rolling(5).mean()
df["MA10"] = df["Close"].rolling(10).mean()
df["MA20"] = df["Close"].rolling(20).mean()

df["Return"] = df["Close"].pct_change()

df["Volatility"] = df["Return"].rolling(10).std()

# Target = Tomorrow's Closing Price
df["Target"] = df["Close"].shift(-1)

df.dropna(inplace=True)

# -----------------------------
# Features
# -----------------------------
features = [
    "Open",
    "High",
    "Low",
    "Close",
    "Volume",
    "MA5",
    "MA10",
    "MA20",
    "Return",
    "Volatility"
]

X = df[features]
y = df["Target"]

# -----------------------------
# Train-Test Split
# -----------------------------
split = int(len(df) * 0.8)

X_train = X[:split]
X_test = X[split:]

y_train = y[:split]
y_test = y[split:]

# -----------------------------
# Train Model
# -----------------------------
model = RandomForestRegressor(
    n_estimators=200,
    random_state=42
)

model.fit(X_train, y_train)

# -----------------------------
# Predictions
# -----------------------------
predictions = model.predict(X_test)

# -----------------------------
# Evaluation
# -----------------------------
mae = mean_absolute_error(y_test, predictions)

rmse = np.sqrt(mean_squared_error(y_test, predictions))

print("\nModel Performance")
print("--------------------")
print("MAE :", round(mae, 2))
print("RMSE:", round(rmse, 2))

# -----------------------------
# Predict Tomorrow's Price
# -----------------------------
latest_features = X.iloc[-1].values.reshape(1, -1)

tomorrow_prediction = model.predict(latest_features)

print("\nPredicted Next Closing Price:", round(float(tomorrow_prediction[0]), 2))

# -----------------------------
# Plot Results
# -----------------------------
plt.figure(figsize=(12,6))

plt.plot(y_test.values, label="Actual Price")
plt.plot(predictions, label="Predicted Price")

plt.title(f"{ticker} Stock Price Prediction")
plt.xlabel("Days")
plt.ylabel("Closing Price")

plt.legend()

plt.show()