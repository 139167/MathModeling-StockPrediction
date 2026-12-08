# -*- coding: utf-8 -*-
"""
基于PyTorch的LSTM股票价格预测模型（无情绪因子版）
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import os
from tqdm import tqdm
import warnings

# 设置中文显示
plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号

# 配置参数
CONFIG = {
    'LOOK_BACK': 60,          # 使用过去60天的数据预测
    'TEST_SIZE': 0.2,         # 20%.数据作为测试集
    'EPOCHS': 100,            # 训练轮数
    'BATCH_SIZE': 32,         # 批大小
    'LEARNING_RATE': 0.01,   # 学习率
    'MODEL_PATH': './data/models/lstm_no_param.pth',  # 模型保存路径
    'HIDDEN_SIZE': 64,        # LSTM隐藏层大小
    'NUM_LAYERS': 2,          # LSTM层数
    'DROPOUT': 0.2            # Dropout比例
}

# 忽略警告
warnings.filterwarnings('ignore')

class StockDataset(Dataset):
    """自定义股票数据集类"""
    def __init__(self, X, y):
        self.X = torch.tensor(np.nan_to_num(X), dtype=torch.float32)
        self.y = torch.tensor(np.nan_to_num(y), dtype=torch.float32)
    
    def __len__(self):
        return len(self.X)
    
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

class LSTMModel(nn.Module):
    """LSTM预测模型"""
    def __init__(self, input_size, hidden_size, num_layers, output_size, dropout):
        super(LSTMModel, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, hidden_size//2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size//2, output_size)
        )
    
    def forward(self, x):
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        
        out, _ = self.lstm(x, (h0, c0))
        out = out[:, -1, :]
        out = self.fc(out)
        return out

class StockPredictor:
    """股票预测器"""
    def __init__(self, config):
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.scaler = MinMaxScaler(feature_range=(0, 1))
        self.model = None
    
    def load_data(self, data_path):
        """加载和预处理数据"""
        try:
            df = pd.read_csv(data_path)
            df['Date'] = pd.to_datetime(df['Date'])
            df.set_index('Date', inplace=True)
            
            # 只使用收盘价和涨跌幅
            df['Close Price'] = df['Close Price'].fillna(method='ffill').fillna(0) # type: ignore
            df['Change Percent'] = df['Change Percent'].fillna(0)
            
            data = df[['Close Price', 'Change Percent']].values
            scaled_data = self.scaler.fit_transform(data)
            
            if np.isnan(scaled_data).any():
                print("警告: 数据包含NaN，已替换为0")
                scaled_data = np.nan_to_num(scaled_data)
            
            return scaled_data, df
        
        except Exception as e:
            print(f"加载数据失败: {str(e)}")
            return None, None
    
    def create_dataset(self, data, look_back):
        """创建时间序列数据集"""
        X, y = [], []
        for i in range(len(data)-look_back-1):
            X.append(data[i:(i+look_back), :])
            y.append(data[i + look_back, 0])  # 预测Close Price
        return np.array(X), np.array(y)
    
    def prepare_dataloaders(self, X, y, test_size=0.2):
        """准备数据加载器"""
        train_size = int(len(X) * (1 - test_size))
        X_train, X_test = X[:train_size], X[train_size:]
        y_train, y_test = y[:train_size], y[train_size:]
        
        train_dataset = StockDataset(X_train, y_train)
        test_dataset = StockDataset(X_test, y_test)
        
        train_loader = DataLoader(train_dataset, batch_size=self.config['BATCH_SIZE'], shuffle=True)
        test_loader = DataLoader(test_dataset, batch_size=self.config['BATCH_SIZE'], shuffle=False)
        
        return train_loader, test_loader
    
    def train(self, train_loader, test_loader):
        """训练模型"""
        self.model = LSTMModel(
            input_size=train_loader.dataset.X.shape[2],
            hidden_size=self.config['HIDDEN_SIZE'],
            num_layers=self.config['NUM_LAYERS'],
            output_size=1,
            dropout=self.config['DROPOUT']
        ).to(self.device)
        
        criterion = nn.MSELoss()
        optimizer = optim.Adam(self.model.parameters(), lr=self.config['LEARNING_RATE'])
        
        best_loss = float('inf')
        train_losses, val_losses = [], []
        
        for epoch in tqdm(range(self.config['EPOCHS']), desc="训练进度"):
            self.model.train()
            train_loss = 0
            for inputs, targets in train_loader:
                inputs, targets = inputs.to(self.device), targets.to(self.device)
                
                optimizer.zero_grad()
                outputs = self.model(inputs)
                loss = criterion(outputs.squeeze(), targets)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                optimizer.step()
                
                train_loss += loss.item()
            
            val_loss = self.evaluate(test_loader, criterion)
            
            train_losses.append(train_loss/len(train_loader))
            val_losses.append(val_loss)
            
            if val_loss < best_loss:
                best_loss = val_loss
                torch.save({
                    'model_state_dict': self.model.state_dict(),
                    'scaler': self.scaler,
                    'train_losses': train_losses,
                    'val_losses': val_losses
                }, self.config['MODEL_PATH'])
        
        return train_losses, val_losses
    
    def evaluate(self, data_loader, criterion=None):
        """评估模型"""
        if criterion is None:
            criterion = nn.MSELoss()
        
        self.model.eval() # type: ignore
        total_loss = 0
        
        with torch.no_grad():
            for inputs, targets in data_loader:
                inputs, targets = inputs.to(self.device), targets.to(self.device)
                outputs = self.model(inputs) # type: ignore
                loss = criterion(outputs.squeeze(), targets)
                total_loss += loss.item()
        
        return total_loss / len(data_loader)
    
    def predict(self, data_loader):
        """进行预测"""
        self.model.eval() # type: ignore
        predictions, actuals = [], []
        
        with torch.no_grad():
            for inputs, targets in data_loader:
                inputs = inputs.to(self.device)
                outputs = self.model(inputs) # type: ignore
                predictions.extend(outputs.cpu().numpy().squeeze())
                actuals.extend(targets.cpu().numpy().squeeze())
        
        return np.array(predictions), np.array(actuals)
    
    def inverse_transform(self, data, feature_index=0):
        """反标准化数据"""
        dummy = np.zeros((len(data), self.scaler.n_features_in_))
        dummy[:, feature_index] = data
        return self.scaler.inverse_transform(dummy)[:, feature_index]
    
    def calculate_metrics(self, y_true, y_pred):
        """计算评估指标"""
        y_true = np.nan_to_num(y_true)
        y_pred = np.nan_to_num(y_pred)
        
        mape_mask = (y_true != 0)
        mape = np.mean(np.abs((y_true[mape_mask] - y_pred[mape_mask]) / y_true[mape_mask])) * 100 if np.any(mape_mask) else 0
        
        return {
            'MAE': mean_absolute_error(y_true, y_pred),
            'MSE': mean_squared_error(y_true, y_pred),
            'RMSE': np.sqrt(mean_squared_error(y_true, y_pred)),
            'R2': r2_score(y_true, y_pred),
            'MAPE': mape
        }
    
    def plot_results(self, y_train_true, y_train_pred, y_test_true, y_test_pred, dates):
        """绘制结果图表"""
        plt.figure(figsize=(15, 10))
        
        # 预测结果图
        plt.subplot(2, 1, 1)
        plt.plot(dates[:len(y_train_true)], y_train_true, label='实际值 (训练集)', color='blue', alpha=0.7)
        plt.plot(dates[:len(y_train_pred)], y_train_pred, '--', label='预测值 (训练集)', color='red', alpha=0.7)
        plt.plot(dates[len(y_train_true):], y_test_true, label='实际值 (测试集)', color='green')
        plt.plot(dates[len(y_train_pred):], y_test_pred, '--', label='预测值 (测试集)', color='orange')
        plt.title('股票价格预测结果')
        plt.xlabel('日期')
        plt.ylabel('收盘价')
        plt.legend()
        plt.grid(True)
        
        # 损失曲线图
        if os.path.exists(self.config['MODEL_PATH']):
            checkpoint = torch.load(self.config['MODEL_PATH'], map_location=self.device)
            train_losses = checkpoint.get('train_losses', [])
            val_losses = checkpoint.get('val_losses', [])
            
            plt.subplot(2, 1, 2)
            plt.plot(train_losses, label='训练损失')
            plt.plot(val_losses, label='验证损失')
            plt.title('训练历史')
            plt.xlabel('训练轮数')
            plt.ylabel('MSE损失')
            plt.legend()
            plt.grid(True)
        
        plt.tight_layout()
        plt.show()
    
    def save_metrics(self, metrics, filepath='metrics.csv'):
        """保存评估指标"""
        pd.DataFrame(metrics).to_csv(filepath, index=False)

def main():
    print("股票价格预测系统启动...")
    predictor = StockPredictor(CONFIG)
    
    # 1. 加载数据
    data_path = './data/processed/000016-Out.csv'
    scaled_data, original_df = predictor.load_data(data_path)
    
    if scaled_data is None:
        return
    
    # 2. 创建数据集
    X, y = predictor.create_dataset(scaled_data, CONFIG['LOOK_BACK'])
    train_loader, test_loader = predictor.prepare_dataloaders(X, y, CONFIG['TEST_SIZE'])
    
    # 3. 训练或加载模型
    if not os.path.exists(CONFIG['MODEL_PATH']):
        print("开始训练新模型...")
        predictor.train(train_loader, test_loader)
    else:
        print("加载已训练模型...")
        checkpoint = torch.load(CONFIG['MODEL_PATH'], map_location=predictor.device)
        predictor.model = LSTMModel(
            input_size=2,  # Close Price和Change Percent
            hidden_size=CONFIG['HIDDEN_SIZE'],
            num_layers=CONFIG['NUM_LAYERS'],
            output_size=1,
            dropout=CONFIG['DROPOUT']
        ).to(predictor.device)
        predictor.model.load_state_dict(checkpoint['model_state_dict'])
        predictor.scaler = checkpoint['scaler']
    
    # 4. 进行预测
    train_preds, train_actuals = predictor.predict(train_loader)
    test_preds, test_actuals = predictor.predict(test_loader)
    
    # 5. 反标准化
    train_preds = predictor.inverse_transform(train_preds)
    train_actuals = predictor.inverse_transform(train_actuals)
    test_preds = predictor.inverse_transform(test_preds)
    test_actuals = predictor.inverse_transform(test_actuals)
    
    # 6. 计算评估指标
    train_metrics = predictor.calculate_metrics(train_actuals, train_preds)
    test_metrics = predictor.calculate_metrics(test_actuals, test_preds)
    
    print("\n训练集评估:")
    for k, v in train_metrics.items():
        print(f"{k}: {v:.4f}")
    
    print("\n测试集评估:")
    for k, v in test_metrics.items():
        print(f"{k}: {v:.4f}")
    
    # 7. 可视化结果
    dates = original_df.index[CONFIG['LOOK_BACK']+1:CONFIG['LOOK_BACK']+1+len(train_actuals)+len(test_actuals)] # type: ignore
    predictor.plot_results(train_actuals, train_preds, test_actuals, test_preds, dates)
    
    # 8. 保存评估结果
    predictor.save_metrics({
        '训练集': train_metrics,
        '测试集': test_metrics
    }, 'results/tables/lstm_no_param_metrics.csv')
    print("\n预测完成!")

if __name__ == '__main__':
    main()

# 1000
# 训练集评估:
# MAE: 30.9157
# MSE: 1581.4484
# RMSE: 39.7674
# R2: 0.9880
# MAPE: 1.0658

# 测试集评估:
# MAE: 34.7516
# MSE: 2067.0505
# RMSE: 45.4648
# R2: 0.8936
# MAPE: 1.4351

# 100
# 训练集评估:
# MAE: 30.9353
# MSE: 1657.9362
# RMSE: 40.7178
# R2: 0.9874
# MAPE: 1.0735

# 测试集评估:
# MAE: 31.9374
# MSE: 1551.5369
# RMSE: 39.3896
# R2: 0.9201
# MAPE: 1.3241

# 50
# 训练集评估:
# MAE: 34.8147
# MSE: 2141.7265
# RMSE: 46.2788
# R2: 0.9837
# MAPE: 1.1901

# 测试集评估:
# MAE: 48.4738
# MSE: 3928.6404
# RMSE: 62.6789
# R2: 0.7977
# MAPE: 2.0459