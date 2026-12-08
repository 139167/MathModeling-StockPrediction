import torch
from sklearn.metrics import mean_squared_error, r2_score, explained_variance_score, mean_absolute_error
import pandas as pd
import torch.nn as nn
from sklearn.preprocessing import MinMaxScaler

import warnings
warnings.filterwarnings("ignore")

T = 2
variables = 3

# Define the model architecture
class ResNetModel(nn.Module):
    def __init__(self):
        super(ResNetModel, self).__init__()
        self.fc1 = nn.Linear(T * variables, 64)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(64, 64)  # hidden layer (64) -> hidden layer (64)
        self.fc3 = nn.Linear(64, 1)  # hidden layer (64) -> output layer (1)

    def forward(self, x):
        x = x.view(-1, T * variables)
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        x = self.relu(x)
        x = self.fc3(x)
        return x

# Load the model
model_path = 'data/models/resnet_model.pth'
model = ResNetModel()
model.load_state_dict(torch.load(model_path))
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model.to(device)  # Move the model to the GPU if available
model.eval()  # Set the model to evaluation mode

# Load Data
df = pd.read_csv('data/processed/M2.csv')
X_test = []
y_ans = []

Scaler = MinMaxScaler()
df[['MSt2', 'Close Price', 'Change Percent']] = Scaler.fit_transform(df[['MSt2', 'Close Price', 'Change Percent']])
# df[['Close Price', 'Change Percent']] = Scaler.fit_transform(df[['Close Price', 'Change Percent']])

for i in range(len(df) - T):
    X_test.append(df[['MSt2', 'Change Percent', 'Close Price']].iloc[i:i + T].values)
    # X_test.append(df[['Change Percent', 'Close Price']].iloc[i:i + T].values)
    y_ans.append(df['Close Price'].iloc[i + T])

print(X_test[0])
print(y_ans[0])

# Convert data to PyTorch tensors
X_test_tensor = torch.tensor(X_test, dtype=torch.float32)
y_test_tensor = torch.tensor(y_ans, dtype=torch.float32)
X_test_tensor = X_test_tensor.to(device)  # Move the input data to the GPU if available
y_test_tensor = y_test_tensor.to(device)  # Move the target data to the GPU if available

# Make predictions
with torch.no_grad():
    y_pred_tensor = model(X_test_tensor)
    y_pred = y_pred_tensor.cpu().numpy()  # Move the predictions back to the CPU

# Calculate evaluation metrics
mse = mean_squared_error(y_ans, y_pred)
r2 = r2_score(y_ans, y_pred)
evs = explained_variance_score(y_ans, y_pred)
mae = mean_absolute_error(y_ans, y_pred)

# print(y_test)
# print(y_pred)

print(f'Mean Squared Error (MSE): {mse}')
print(f'R-squared (R2): {r2}')
print(f'Explained Variance Score (EVS): {evs}')
print(f'Mean Absolute Error (MAE): {mae}')
