# -*- coding: utf-8 -*-
"""
基于PyTorch的LSTM股票价格预测模型（多epoch训练比较+模型保存版）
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
    'TEST_SIZE': 0.3,         # 30%数据作为测试集
    'BATCH_SIZE': 32,         # 批大小
    'LEARNING_RATE': 0.01,    # 学习率
    'MODEL_PATH_PREFIX': './data/models/checkpoints/stock_model_epochs_',  # 模型保存路径前缀
    'RESULTS_DIR': './results/figures/',  # 结果目录
    'HIDDEN_SIZE': 50,        # LSTM隐藏层大小
    'NUM_LAYERS': 2,          # LSTM层数
    'DROPOUT': 0.2,           # Dropout比例
    'EPOCH_MULTIPLIERS': [1, 2, 4, 6]  # 训练50, 100, 200, 300个epoch
}

# 忽略警告
warnings.filterwarnings('ignore')

# 确保目录存在
os.makedirs(CONFIG['RESULTS_DIR'], exist_ok=True)
os.makedirs('./data/models/checkpoints', exist_ok=True)

class StockDataset(Dataset):
    """自定义股票数据集类"""
    def __init__(self, X, y):
        # 将NaN替换为0并转换为tensor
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
        
        # LSTM层
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        # 全连接层
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, hidden_size//2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size//2, output_size)
        )
    
    def forward(self, x):
        # 初始化隐藏状态
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        
        # LSTM前向传播
        out, _ = self.lstm(x, (h0, c0))
        
        # 只取最后一个时间步的输出
        out = out[:, -1, :]
        
        # 全连接层
        out = self.fc(out)
        return out

class StockPredictor:
    """股票预测器"""
    def __init__(self, config):
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.scaler = MinMaxScaler(feature_range=(0, 1))
        self.model = None
    
    def load_data(self, price_path, sentiment_path):
        """加载和预处理数据，处理NaN值"""
        try:
            # 加载价格数据
            price_df = pd.read_csv(price_path)
            price_df['Date'] = pd.to_datetime(price_df['Date'])
            price_df.set_index('Date', inplace=True)
            
            # 加载情感数据
            sentiment_df = pd.read_csv(sentiment_path)
            sentiment_df['Date'] = pd.to_datetime(sentiment_df['Date'])
            sentiment_df = sentiment_df.groupby('Date')['idx'].mean().reset_index()
            sentiment_df.set_index('Date', inplace=True)
            
            # 合并数据并填充NaN
            merged_df = price_df.join(sentiment_df, how='left')
            merged_df['sentiment_idx'] = merged_df['idx'].fillna(0)
            
            # 填充其他NaN值
            merged_df['Close Price'] = merged_df['Close Price'].fillna(method='ffill').fillna(0) # type: ignore
            merged_df['Change Percent'] = merged_df['Change Percent'].fillna(0)
            
            # 选择特征并标准化
            features = merged_df[['Close Price', 'Change Percent', 'sentiment_idx']]
            scaled_data = self.scaler.fit_transform(features)
            
            # 检查标准化后的数据
            if np.isnan(scaled_data).any():
                print("警告: 标准化数据包含NaN，已替换为0")
                scaled_data = np.nan_to_num(scaled_data)
            
            return scaled_data, merged_df
        
        except Exception as e:
            print(f"加载数据失败: {str(e)}")
            return None, None
    
    def create_dataset(self, data, look_back):
        """创建时间序列数据集，处理NaN值"""
        X, y = [], []
        for i in range(len(data)-look_back-1):
            x_window = data[i:(i+look_back), :]
            y_value = data[i + look_back, 0]  # 预测Close Price
            
            # 替换NaN为0
            x_window = np.nan_to_num(x_window)
            y_value = 0 if np.isnan(y_value) else y_value
            
            X.append(x_window)
            y.append(y_value)
        return np.array(X), np.array(y)
    
    def prepare_dataloaders(self, X, y, test_size=0.2):
        """准备训练和测试数据加载器"""
        # 划分训练集和测试集
        train_size = int(len(X) * (1 - test_size))
        X_train, X_test = X[:train_size], X[train_size:]
        y_train, y_test = y[:train_size], y[train_size:]
        
        # 创建数据集
        train_dataset = StockDataset(X_train, y_train)
        test_dataset = StockDataset(X_test, y_test)
        
        # 创建数据加载器
        train_loader = DataLoader(
            train_dataset, 
            batch_size=self.config['BATCH_SIZE'], 
            shuffle=True
        )
        test_loader = DataLoader(
            test_dataset, 
            batch_size=self.config['BATCH_SIZE'], 
            shuffle=False
        )
        
        return train_loader, test_loader
    
    def train(self, train_loader, test_loader, epochs):
        """训练模型"""
        # 初始化模型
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
        
        # 训练循环
        for epoch in tqdm(range(epochs), desc=f"训练进度 (EPOCHS={epochs})"):
            # 训练阶段
            self.model.train()
            train_loss = 0
            for inputs, targets in train_loader:
                inputs, targets = inputs.to(self.device), targets.to(self.device)
                
                # 检查输入数据
                if torch.isnan(inputs).any() or torch.isnan(targets).any():
                    print("警告: 训练数据包含NaN，已跳过该批次")
                    continue
                
                optimizer.zero_grad()
                outputs = self.model(inputs)
                loss = criterion(outputs.squeeze(), targets)
                loss.backward()
                
                # 梯度裁剪防止NaN
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                
                optimizer.step()
                
                train_loss += loss.item()
            
            # 验证阶段
            val_loss = self.evaluate(test_loader, criterion)
            
            # 记录损失
            train_losses.append(train_loss/len(train_loader))
            val_losses.append(val_loss)
        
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
                
                # 检查输入数据
                if torch.isnan(inputs).any() or torch.isnan(targets).any():
                    print("警告: 评估数据包含NaN，已跳过该批次")
                    continue
                
                outputs = self.model(inputs) # type: ignore
                loss = criterion(outputs.squeeze(), targets)
                total_loss += loss.item()
        
        return total_loss / len(data_loader)
    
    def save_model(self, epochs, train_losses, val_losses):
        """保存模型"""
        model_path = f"{self.config['MODEL_PATH_PREFIX']}{epochs}.pth"
        torch.save({
            'model_state_dict': self.model.state_dict(), # type: ignore
            'scaler': self.scaler,
            'train_losses': train_losses,
            'val_losses': val_losses,
            'epochs': epochs
        }, model_path)
        print(f"模型已保存到: {model_path}")
        return model_path
    
    def load_model(self, model_path):
        """加载模型"""
        checkpoint = torch.load(model_path, map_location=self.device)
        self.model = LSTMModel(
            input_size=3,  # Close Price, Change Percent, sentiment_idx
            hidden_size=self.config['HIDDEN_SIZE'],
            num_layers=self.config['NUM_LAYERS'],
            output_size=1,
            dropout=self.config['DROPOUT']
        ).to(self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.scaler = checkpoint['scaler']
        print(f"已加载模型: Epochs={checkpoint['epochs']}, Val Loss={checkpoint['val_losses'][-1]:.4f}")
        return checkpoint.get('train_losses', []), checkpoint.get('val_losses', [])
    
    def predict(self, data_loader):
        """进行预测，处理NaN值"""
        self.model.eval() # type: ignore
        predictions = []
        actuals = []
        
        with torch.no_grad():
            for inputs, targets in data_loader:
                inputs = inputs.to(self.device)
                outputs = self.model(inputs) # type: ignore
                
                # 转换为numpy并替换NaN
                preds = np.nan_to_num(outputs.cpu().numpy().squeeze())
                targs = np.nan_to_num(targets.cpu().numpy().squeeze())
                
                predictions.extend(preds)
                actuals.extend(targs)
        
        return np.array(predictions), np.array(actuals)
    
    def inverse_transform(self, data, feature_index=0):
        """反标准化数据，处理NaN值"""
        if len(data) == 0:
            return np.array([])
        
        # 替换NaN为0
        data = np.nan_to_num(data)
        
        dummy = np.zeros((len(data), self.scaler.n_features_in_))
        dummy[:, feature_index] = data
        
        try:
            result = self.scaler.inverse_transform(dummy)[:, feature_index]
            return np.nan_to_num(result)  # 确保最终结果没有NaN
        except Exception as e:
            print(f"反标准化失败: {str(e)}，返回0数组")
            return np.zeros(len(data))
    
    def calculate_metrics(self, y_true, y_pred):
        """计算评估指标，处理NaN值"""
        # 确保没有NaN
        y_true = np.nan_to_num(y_true)
        y_pred = np.nan_to_num(y_pred)
        
        # 计算MAPE时需要确保没有零值
        mape_mask = (y_true != 0)
        if np.any(mape_mask):
            mape = np.mean(np.abs((y_true[mape_mask] - y_pred[mape_mask]) / y_true[mape_mask])) * 100
        else:
            mape = 0.0
        
        metrics = {
            'MAE': mean_absolute_error(y_true, y_pred),
            'MSE': mean_squared_error(y_true, y_pred),
            'RMSE': np.sqrt(mean_squared_error(y_true, y_pred)),
            'R2': r2_score(y_true, y_pred),
            'MAPE': mape
        }
        return metrics
    
    def plot_metrics_comparison(self, all_metrics):
        """绘制评估指标比较图"""
        epochs_list = [m['epochs'] for m in all_metrics]
        metrics_list = ['MAE', 'MSE', 'MAPE', 'R2']
        
        plt.figure(figsize=(15, 10))
        
        for i, metric in enumerate(metrics_list):
            plt.subplot(2, 2, i+1)
            train_values = [m['train_metrics'][metric] for m in all_metrics]
            test_values = [m['test_metrics'][metric] for m in all_metrics]
            
            plt.plot(epochs_list, train_values, 'o-', label='训练集')
            plt.plot(epochs_list, test_values, 'o-', label='测试集')
            
            plt.title(f'{metric}随训练次数变化')
            plt.xlabel('训练次数')
            plt.ylabel(metric)
            plt.grid(True)
            plt.legend()
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.config['RESULTS_DIR'], 'metrics_comparison.png'))
        plt.show()
    
    def plot_loss_curves(self, all_metrics):
        """绘制损失曲线比较图"""
        plt.figure(figsize=(15, 5))
        for m in all_metrics:
            epochs = m['epochs']
            plt.plot(m['train_losses'], '--', label=f'Train Loss ({epochs} epochs)')
            plt.plot(m['val_losses'], '-', label=f'Val Loss ({epochs} epochs)')
        
        plt.title('不同训练次数下的损失曲线')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(os.path.join(self.config['RESULTS_DIR'], 'loss_curves_comparison.png'))
        plt.show()

def main():
    print("股票价格预测系统启动...")
    
    # 初始化预测器
    predictor = StockPredictor(CONFIG)
    
    # 1. 加载数据
    price_path = './data/processed/000016-Out.csv'
    sentiment_path = './data/processed/sentiment_scores.csv'
    scaled_data, original_df = predictor.load_data(price_path, sentiment_path)
    
    if scaled_data is None:
        print("数据加载失败，程序退出")
        return
    
    # 2. 创建数据集
    X, y = predictor.create_dataset(scaled_data, CONFIG['LOOK_BACK'])
    train_loader, test_loader = predictor.prepare_dataloaders(X, y, CONFIG['TEST_SIZE'])
    
    # 3. 不同epoch次数的训练循环
    all_metrics = []
    
    for n in CONFIG['EPOCH_MULTIPLIERS']:
        epochs = 50 * n
        model_path = f"{CONFIG['MODEL_PATH_PREFIX']}{epochs}.pth"
        
        if os.path.exists(model_path):
            print(f"\n加载已训练模型 (EPOCHS={epochs})...")
            train_losses, val_losses = predictor.load_model(model_path)
        else:
            print(f"\n开始训练新模型 (EPOCHS={epochs})...")
            train_losses, val_losses = predictor.train(train_loader, test_loader, epochs)
            predictor.save_model(epochs, train_losses, val_losses)
        
        # 进行预测
        train_preds, train_actuals = predictor.predict(train_loader)
        test_preds, test_actuals = predictor.predict(test_loader)
        
        # 反标准化
        train_preds = predictor.inverse_transform(train_preds)
        train_actuals = predictor.inverse_transform(train_actuals)
        test_preds = predictor.inverse_transform(test_preds)
        test_actuals = predictor.inverse_transform(test_actuals)
        
        # 计算评估指标
        train_metrics = predictor.calculate_metrics(train_actuals, train_preds)
        test_metrics = predictor.calculate_metrics(test_actuals, test_preds)
        
        # 保存结果
        all_metrics.append({
            'epochs': epochs,
            'train_metrics': train_metrics,
            'test_metrics': test_metrics,
            'train_losses': train_losses,
            'val_losses': val_losses
        })
        
        print(f"\n训练完成 (EPOCHS={epochs})")
        print("测试集评估:")
        for k, v in test_metrics.items():
            print(f"{k}: {v:.4f}")
    
    # 4. 可视化结果
    predictor.plot_metrics_comparison(all_metrics)
    predictor.plot_loss_curves(all_metrics)
    
    # 5. 保存所有评估结果
    results_df = pd.DataFrame({
        'Epochs': [m['epochs'] for m in all_metrics],
        'Train_MAE': [m['train_metrics']['MAE'] for m in all_metrics],
        'Test_MAE': [m['test_metrics']['MAE'] for m in all_metrics],
        'Train_MSE': [m['train_metrics']['MSE'] for m in all_metrics],
        'Test_MSE': [m['test_metrics']['MSE'] for m in all_metrics],
        'Train_MAPE': [m['train_metrics']['MAPE'] for m in all_metrics],
        'Test_MAPE': [m['test_metrics']['MAPE'] for m in all_metrics],
        'Train_R2': [m['train_metrics']['R2'] for m in all_metrics],
        'Test_R2': [m['test_metrics']['R2'] for m in all_metrics]
    })
    results_df.to_csv('results/tables/all_metrics_comparison.csv', index=False)
    
    print("\n所有训练完成，结果已保存!")

if __name__ == '__main__':
    main()