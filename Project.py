import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
import numpy as np

# Import Data:
df = pd.read_csv('Education Indicators 2014.csv')
print("First few rows:")
print(df.head(5))

# Handle missing values (drop rows with NaN in GDP or TDP)
df = df.dropna(subset=['GDP', 'TDP'])

# Data Preprocessing:
X = df[['GDP']]
y = df['TDP']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

# Simple Linear Regression using sklearn:
model = LinearRegression()
model.fit(X_train, y_train)
y_pred_sklearn = model.predict(X_test)
mse_sklearn = mean_squared_error(y_test, y_pred_sklearn)
print(f"\nMSE (sklearn): {mse_sklearn:.2f}")

# Manual Implementation:
x = df['GDP'].values
y = df['TDP'].values
n = len(x)
sum_x = np.sum(x)
sum_y = np.sum(y)
sum_xy = np.sum(x * y)
sum_xx = np.sum(x ** 2)

# Correct formula for slope (m) and intercept (c)
m = (n * sum_xy - sum_x * sum_y) / (n * sum_xx - (sum_x) ** 2)
c = (sum_y - m * sum_x) / n
print(f"Equation: TDP = {m:.2f} * GDP + {c:.2f}")

# Predictions using manual formula
y_pred = m * x + c
mse = np.mean((y - y_pred) ** 2)
print(f"Mean Squared Error (manual): {mse:.2f}")

# Prediction for new GDP value
x_new = float(input("Enter GDP value: "))
y_new = m * x_new + c
print(f"Predicted TDP: {y_new:.2f}")

# Compare Results:
print(f"\nMSE comparison - sklearn: {mse_sklearn:.2f}, manual: {mse:.2f}")