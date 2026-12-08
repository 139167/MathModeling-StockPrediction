import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import r2_score
from torchviz import make_dot

# Constants
epoches = 150
T = 2
variables = 4
ratio = 0.8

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
df[['MSt2', 'Close Price', 'Change Percent', 'IdxDRet']] = scaler.fit_transform(df[['MSt2', 'Close Price', 'Change Percent', 'IdxDRet']])

# 创建输入和输出数据
X = []
y = []
for i in range(len(df) - T):
    X.append(df[['MSt2', 'Change Percent', 'Close Price', 'IdxDRet']].iloc[i:i + T].values)
    y.append(df['Close Price'].iloc[i + T])

# 转换数据为numpy数组
X = np.array(X)
y = np.array(y)

# 划分数据集为训练集和测试集
train_size = int(len(X) * ratio)
X_train, X_test = X[:train_size], X[train_size:]
y_train, y_test = y[:train_size], y[train_size:]

# 转换数据为PyTorch张量
X_train = torch.from_numpy(X_train).float()
X_test = torch.from_numpy(X_test).float()
y_train = torch.from_numpy(y_train).float()
y_test = torch.from_numpy(y_test).float()

# 移动数据到GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
X_train = X_train.to(device)
X_test = X_test.to(device)
y_train = y_train.to(device)
y_test = y_test.to(device)

# 创建ResNet模型
class ResNetModel(nn.Module):
    def __init__(self):
        super(ResNetModel, self).__init__()
        self.fc1 = nn.Linear(variables * T, 64)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(64, 64)  # hidden layer (64) -> hidden layer (64)
        self.fc3 = nn.Linear(64, 1)  # hidden layer (64) -> output layer (1)

    def forward(self, x):
        x = x.view(-1, variables * T)
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        x = self.relu(x)
        x = self.fc3(x)
        return x

model = ResNetModel()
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
    outputs = model(X_train)
    loss = criterion(outputs, y_train.view(-1, 1))
    loss.backward()
    optimizer.step()
    train_loss.append(loss.item())

    # 评估
    model.eval()
    with torch.no_grad():
        outputs = model(X_test)
        loss = criterion(outputs, y_test.view(-1, 1))
        eval_loss.append(loss.item())

    print(f'Epoch {epoch+1}, Train Loss: {train_loss[-1]}, Eval Loss: {eval_loss[-1]}')

# 计算R方
X_tensor = torch.from_numpy(X).float().to(device)
y_pred = model(X_tensor).detach().cpu().numpy()
y_true = y
r2 = r2_score(y_true, y_pred)
print(f'R2: {r2}')

# 保存模型
torch.save(model.state_dict(), 'data/models/resnet_legacy.pth')

# 画图：训练和验证损失曲线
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

# 画出模型结构
dummy_input = torch.randn(1, T * variables).to(device)
model_structure = make_dot(model(dummy_input), params=dict(model.named_parameters()))
model_structure.render("resnet_model_structure", format="png")