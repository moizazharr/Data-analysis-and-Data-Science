

import os
from google.colab import files
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import train_test_split


dataset_name = '4) house Prediction Data Set.csv'
if not os.path.exists(dataset_name):
  uploaded = files.upload()
  if dataset_name not in uploaded and uploaded:
    dataset_name = next(iter(uploaded))


col_names = [
    'CRIM',
    'ZN',
    'INDUS',
    'CHAS',
    'NOX',
    'RM',
    'AGE',
    'DIS',
    'RAD',
    'TAX',
    'PTRATIO',
    'B',
    'LSTAT',
    'MEDV',
]
df = pd.read_csv(dataset_name, sep=r'\s+', header=None, names=col_names)


X = df[['RM']]
y = df['MEDV']
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

r2 = r2_score(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
mae = mean_absolute_error(y_test, y_pred)

print(f'Intercept: {model.intercept_:.4f} | Slope (RM): {model.coef_[0]:.4f}')
print(
    f'R2: {r2:.4f} | MSE: {mse:.4f} | RMSE: {rmse:.4f} | MAE: {mae:.4f}'
)

fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
axes[0].scatter(X_test, y_test, alpha=0.65, label='Actual MEDV')
x_line = pd.DataFrame(
    {'RM': np.linspace(X['RM'].min(), X['RM'].max(), 100)}
)
axes[0].plot(
    x_line['RM'],
    model.predict(x_line),
    color='#e74c3c',
    linewidth=2.2,
    label='Linear Fit',
)
axes[0].set_title('Simple Linear Regression: RM vs. MEDV')
axes[0].set_xlabel('RM')
axes[0].set_ylabel('MEDV')
axes[0].legend()

residuals = y_test - y_pred
axes[1].scatter(y_pred, residuals, alpha=0.65)
axes[1].axhline(0, color='#e74c3c', linestyle='--')
axes[1].set_title('Residuals vs. Predicted MEDV')
axes[1].set_xlabel('Predicted MEDV')
axes[1].set_ylabel('Residual')

plt.tight_layout()
plt.savefig('level2_task1_regression.png', dpi=300)
plt.show()
