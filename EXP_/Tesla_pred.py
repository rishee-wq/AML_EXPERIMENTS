import pandas as pd 
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import matplotlib.pyplot as plt


# Load the dataset
df = pd.read_csv('TESLA.csv')
df.head()

# data preprocessing
df['Date'] = pd.to_datetime(df['Date'])
df.sort_values('Date', inplace=True)
df = df[['Date', 'Close']]

# feature engineering
df['Days'] = (df['Date'] - df['Date'].min()).dt.days

# train test split
X = df['Days'].values.reshape(-1, 1)
Y = df['Close'].values

X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=42, shuffle = False)

#Apply Linear Regression
model = LinearRegression()
model.fit(X_train, Y_train)

Y_pred = model.predict(X_test)

# model evaluation
mse = mean_squared_error(Y_test, Y_pred)
mae = mean_absolute_error(Y_test, Y_pred)
r2 = r2_score(Y_test, Y_pred)

print("Mean Squared Error:", mse)
print("Mean Absolute Error:", mae)
print("R^2 Score:", r2)

# visualization
plt.figure(figsize=(10,6))
plt.plot(Y_test, label='Actual', color='blue')
plt.plot(Y_pred, label='Predicted', color='red')
plt.xlabel('Time')
plt.ylabel('Close Price')
plt.legend()
plt.title('Actual vs Predicted Close Prices')
plt.show()