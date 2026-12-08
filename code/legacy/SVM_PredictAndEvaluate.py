import pandas as pd
from sklearn import svm
from sklearn.metrics import mean_squared_error, r2_score, explained_variance_score, mean_absolute_error
from sklearn.preprocessing import MinMaxScaler
import pickle
import numpy as np

# Load Data
df = pd.read_csv('data/processed/M2.csv')
X_test = []
y_ans = []

Scaler = MinMaxScaler()
df[['MSt3', 'Close Price', 'Change Percent']] = Scaler.fit_transform(df[['MSt3', 'Close Price', 'Change Percent']])

for i in range(len(df) - 3):
    X_test.append(df[['MSt3', 'Change Percent', 'Close Price']].iloc[i:i + 3].values)
    y_ans.append(df['Close Price'].iloc[i + 3])

# Load SVM model
model_path = 'data/models/svm_model.pkl'
with open(model_path, 'rb') as f:
    model = pickle.load(f)

# Make predictions
X_test = np.array(X_test).reshape(-1, 9)
y_pred = model.predict(X_test)

# Calculate evaluation metrics
mse = mean_squared_error(y_ans, y_pred)
r2 = r2_score(y_ans, y_pred)
evs = explained_variance_score(y_ans, y_pred)
mae = mean_absolute_error(y_ans, y_pred)

print(f'Mean Squared Error (MSE): {mse}')
print(f'R-squared (R2): {r2}')
print(f'Explained Variance Score (EVS): {evs}')
print(f'Mean Absolute Error (MAE): {mae}')
