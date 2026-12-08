import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter # type: ignore
from torch.utils.data import DataLoader, TensorDataset
import numpy as np

# 1. 数据准备（示例数据）
def generate_synthetic_data(num_samples=1000, seq_len=60, feature_dim=3):
    """生成正弦波模拟股价数据"""
    time = np.linspace(0, 10*np.pi, num_samples*seq_len)
    close_price = np.sin(time).reshape(num_samples, seq_len, 1)
    change_percent = np.diff(close_price, axis=1).reshape(num_samples, seq_len-1, 1)
    sentiment = np.random.normal(0, 0.1, (num_samples, seq_len, 1))
    # 拼接特征并填充
    X = np.concatenate([close_price[:,:-1], change_percent, sentiment[:,:-1]], axis=-1)
    y = close_price[:,-1]  # 预测最后一个时间步
    return torch.FloatTensor(X), torch.FloatTensor(y)

X, y = generate_synthetic_data()
train_loader = DataLoader(TensorDataset(X[:800], y[:800]), batch_size=32, shuffle=True)
val_loader = DataLoader(TensorDataset(X[800:], y[800:]), batch_size=32)

# 2. 模型定义（带权重跟踪）
class TrackedLSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(3, 50, 2, batch_first=True)
        self.fc = nn.Sequential(
            nn.Linear(50, 25),
            nn.ReLU(),
            nn.Linear(25, 1))
        
        # 为权重命名以便可视化
        for name, param in self.named_parameters():
            param._name = name  # type: ignore

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])

# 3. 训练监控类
class TrainingMonitor:
    def __init__(self, log_dir='./runs/lstm_tracking'):
        self.writer = SummaryWriter(log_dir)
        
    def log_metrics(self, tag, value, step):
        """记录标量指标"""
        self.writer.add_scalar(tag, value, step)
    
    def log_weights(self, model, epoch):
        """记录权重分布"""
        for name, param in model.named_parameters():
            self.writer.add_histogram(f'weights/{name}', param, epoch)
            if param.grad is not None:
                self.writer.add_histogram(f'grads/{name}', param.grad, epoch)
    
    def log_model_graph(self, model, input_tensor):
        """记录计算图"""
        self.writer.add_graph(model, input_tensor)
    
    def close(self):
        self.writer.close()

# 4. 训练流程
def train_model():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = TrackedLSTM().to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    
    monitor = TrainingMonitor()
    
    # 初始记录模型结构
    sample_x, _ = next(iter(train_loader))
    monitor.log_model_graph(model, sample_x.to(device))
    
    for epoch in range(100):
        model.train()
        train_loss = 0
        for batch_x, batch_y in train_loader:
            optimizer.zero_grad()
            outputs = model(batch_x.to(device))
            loss = criterion(outputs, batch_y.to(device))
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        
        # 验证阶段
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                outputs = model(batch_x.to(device))
                val_loss += criterion(outputs, batch_y.to(device)).item()
        
        # 记录指标
        avg_train_loss = train_loss / len(train_loader)
        avg_val_loss = val_loss / len(val_loader)
        monitor.log_metrics('Loss/Train', avg_train_loss, epoch)
        monitor.log_metrics('Loss/Validation', avg_val_loss, epoch)
        monitor.log_weights(model, epoch)
        
        print(f'Epoch {epoch}: Train Loss={avg_train_loss:.4f}, Val Loss={avg_val_loss:.4f}')
    
    monitor.close()
    return model

# 启动训练
trained_model = train_model()