import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, r2_score

epoches = 150
T = 2
variables = 3

# 读取数据集
# df = pd.read_csv('./M2.csv')

# 读取数据集
data1 = pd.read_csv('data/processed/sentiment_daily_index.csv')
data2 = pd.read_csv('data/processed/000016-Out.csv')

MSt = data1['idx']
idxrdet = data2['IdxDRet']
cpct = data2['Change Percent']
cp = data2['Close Price']

df = pd.DataFrame({'MSt2': MSt, 'IdxDRet': idxrdet, 'Change Percent': cpct, 'Close Price': cp})

# 处理数据
scaler = MinMaxScaler()
df[['MSt2', 'Close Price', 'Change Percent']] = scaler.fit_transform(df[['MSt2', 'Close Price', 'Change Percent']])

# 创建输入和输出数据
X = []
y = []
for i in range(len(df) - T):
    X.append(df[['MSt2', 'Close Price', 'Change Percent']].iloc[i:i + T].values)
    y.append(df['Close Price'].iloc[i + T])
print(X[0])
print(y[0])

# 转换数据为numpy数组
X = np.array(X)
y = np.array(y)

# 转换数据为PyTorch张量
X = torch.from_numpy(X).float()
y = torch.from_numpy(y).float()

# 移动数据到GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
X = X.to(device)
y = y.to(device)

# 创建LSTM模型
class LSTMModel(nn.Module):
    def __init__(self, dropout=0.2):
        super(LSTMModel, self).__init__()
        self.lstm = nn.LSTM(input_size = variables, hidden_size=50, num_layers=1, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(50, 1)

    def forward(self, x):
        h0 = torch.zeros(1, x.size(0), 50).to(x.device)
        c0 = torch.zeros(1, x.size(0), 50).to(x.device)
        out, _ = self.lstm(x, (h0, c0))
        out = self.fc(out[:, -1, :])
        return out

model = LSTMModel()
model.to(device)  # 移动模型到GPU

# 定义损失函数和优化器
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# 训练模型
train_loss = []
eval_loss = []
for epoch in range(epoches):
    # 训练
    model.train()
    optimizer.zero_grad()
    outputs = model(X)
    loss = criterion(outputs, y)
    loss.backward()
    optimizer.step()
    train_loss.append(loss.item())

    # 评估
    model.eval()
    with torch.no_grad():
        outputs = model(X)
        loss = criterion(outputs, y)
        eval_loss.append(loss.item())

    print(f'Epoch {epoch+1}, Train Loss: {train_loss[-1]}, Eval Loss: {eval_loss[-1]}')

# 计算R方
y_pred = model(X).detach().cpu().numpy()
y_true = y.cpu().numpy()
r2 = r2_score(y_true, y_pred)
print(f'R2: {r2}')

# 保存模型
torch.save(model.state_dict(), 'data/models/lstm_legacy.pth')

# 画图
plt.figure(figsize=(10, 6))
plt.plot(train_loss, label='Train Loss', marker='o')
plt.plot(eval_loss, label='Eval Loss', marker='x')
plt.legend()
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Loss Curve')
plt.show()

# 画图：预测值与真实值
plt.figure(figsize=(10, 6))
plt.plot(y_true, label='True Value')
plt.plot(y_pred, label='Predicted Value')
plt.legend()
plt.xlabel('Index')
plt.ylabel('Value')
plt.title('Predicted vs True Value')
plt.show()
