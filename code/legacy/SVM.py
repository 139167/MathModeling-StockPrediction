import pandas as pd
import numpy as np
from sklearn import svm
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt
import pickle

# 读取数据集
df = pd.read_csv('data/processed/M2.csv')

# 处理数据
from sklearn.preprocessing import MinMaxScaler
scaler = MinMaxScaler()
df[['MSt3', 'Close Price', 'Change Percent']] = scaler.fit_transform(df[['MSt3', 'Close Price', 'Change Percent']])

# 创建输入和输出数据
X = []
y = []
T = 3
for i in range(len(df) - T):
    X.append(df[['MSt3', 'Close Price', 'Change Percent']].iloc[i:i + T].values.flatten())
    y.append(df['Close Price'].iloc[i + T])

# 转换数据为numpy数组
X = np.array(X)
y = np.array(y)

# 划分训练集和测试集
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 创建SVM模型
model = svm.SVR(kernel='rbf', C=1e3, gamma=0.1)

# 训练模型
model.fit(X_train, y_train)

# 预测
y_pred = model.predict(X_test)

# 计算R方
r2 = r2_score(y_test, y_pred)
print(f'R2: {r2}')

# 画图：预测值与真实值
plt.figure(figsize=(10, 6))
plt.plot(y_test, label='True Value')
plt.plot(y_pred, label='Predicted Value')
plt.legend()
plt.xlabel('Index')
plt.ylabel('Value')
plt.title('Predicted vs True Value')
plt.show()

# 保存模型
with open('data/models/svm_model_legacy.pkl', 'wb') as f:
    pickle.dump(model, f)

# 保存缩放器
with open('data/models/scaler_legacy.pkl', 'wb') as f:
    pickle.dump(scaler, f)
