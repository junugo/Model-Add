print("正在导入库……")
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import matplotlib.pyplot as plt
import os
import time

print("正在初始化模型……")

# 自定义数据集
class AdditionDataset(Dataset):
    def __init__(self, num_samples=10000, seed=None):
        # 如果seed不为None，则设置随机种子
        if seed is not None:
            np.random.seed(seed)

        self.data = []
        for _ in range(num_samples):
            a = np.random.randint(0, 500)
            b = np.random.randint(0, 500)
            c = a + b
            self.data.append(([a, b], c))

    def __len__(self):
        return len(self.data)  # 返回self.data的长度

    # 定义getitem方法，用于获取指定索引的数据
    def __getitem__(self, idx):
        inputs, target = self.data[idx]  # 获取指定索引的数据
        # 将数据转换为torch.tensor类型，并指定数据类型为float32
        return torch.tensor(inputs, dtype=torch.float32), torch.tensor(target, dtype=torch.float32)


# 神经网络模型
class AdditionModel(nn.Module):  # 定义一个加法模型类，继承自nn.Module
    def __init__(self):
        super(AdditionModel, self).__init__()  # 调用父类的初始化函数
        self.fc = nn.Sequential(
            nn.Linear(2, 64),  # 定义一个全连接层，输入维度为2，输出维度为64
            nn.ReLU(),  # 定义一个ReLU激活函数
            nn.Linear(64, 32),  # 定义一个全连接层，输入维度为64，输出维度为32
            nn.ReLU(),  # 定义一个ReLU激活函数
            nn.Linear(32, 1)  # 定义一个全连接层，输入维度为32，输出维度为1
        )

    def forward(self, x):  # 定义前向传播函数
        return self.fc(x)  # 返回经过全连接层fc后的结果


print("模型初始化完成！")

# 初始化matplotlib实时绘图
plt.ion()
fig, ax = plt.subplots(figsize=(10, 5))
ax.set_title('Training Loss Curve')
ax.set_xlabel('Epoch')
ax.set_ylabel('Loss')
ax.grid(True)
epoch_losses = []
line, = ax.plot([], [], 'b-', label='Epoch Loss')
ax.legend()


# 更新图表函数
def update_plot(epoch, loss):
    epoch_losses.append(loss)
    line.set_data(range(1, epoch + 2), epoch_losses)
    ax.relim()
    ax.autoscale_view()
    fig.canvas.draw()
    fig.canvas.flush_events()


# 训练参数
BATCH_SIZE = pow(2,13)#64  # 批处理大小(数值越大训练越快，占用性能越多，若电脑带不动，可适当减小此值)
EPOCHS = 50  # 训练周期数
LR = 0.002  # 学习率
TRAIN_SAMPLES = 200000  # 训练样本数量
VAL_SAMPLES = 5000  # 验证样本数量
SAVE_PATH = 'model.pth'  # 模型保存路径

# 准备数据
print(f"生成数据集: {TRAIN_SAMPLES}个训练样本, {VAL_SAMPLES}个验证样本")
train_dataset = AdditionDataset(TRAIN_SAMPLES, seed=321)
val_dataset = AdditionDataset(VAL_SAMPLES, seed=123)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, pin_memory=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, pin_memory=True)

# 初始化模型
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # 检查是否有可用的GPU
print(f"使用设备: {device}")
if device.type == 'cuda':
    torch.backends.cudnn.benchmark = True # 启用cuDNN加速，对显卡设备单独优化
model = AdditionModel().to(device) # 将模型移动到指定设备上
criterion = nn.MSELoss()  # 定义损失函数
optimizer = optim.Adam(model.parameters(), lr=LR)  # 定义优化器

# 打印模型摘要
print("\n模型架构:")
print(model)
total_params = sum(p.numel() for p in model.parameters())
print(f"总参数数量: {total_params}")

# 训练循环
print(f"\n开始训练: {EPOCHS}个epoch, 批次大小: {BATCH_SIZE}, 学习率: {LR}")
start_time = time.time()
best_val_loss = float('inf')

for epoch in range(EPOCHS):
    epoch_start = time.time()
    model.train()
    train_loss = 0.0

    # 使用tqdm创建进度条
    train_bar = tqdm(train_loader, desc=f'Epoch {epoch + 1}/{EPOCHS}', unit='batch')

    # 遍历训练集
    for inputs, targets in train_bar:
        inputs, targets = inputs.to(device), targets.view(-1, 1).to(device)  # 将输入数据和目标数据移动到指定设备上

        optimizer.zero_grad()  # 将优化器的梯度置零
        outputs = model(inputs)  # 使用模型对输入数据进行预测
        loss = criterion(outputs, targets)  # 计算损失
        loss.backward()  # 反向传播
        optimizer.step()  # 更新模型参数

        train_loss += loss.item()  # 累加损失
        train_bar.set_postfix({'batch_loss': f"{loss.item():.4f}"})  # 更新进度条

    # 计算平均训练损失
    avg_train_loss = train_loss / len(train_loader)

    # 验证阶段
    model.eval()
    val_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for inputs, targets in val_loader:
            inputs, targets = inputs.to(device), targets.view(-1, 1).to(device)# 将输入数据和目标数据移动到指定设备上
            outputs = model(inputs)# 使用模型对输入数据进行预测
            loss = criterion(outputs, targets)# 计算损失
            val_loss += loss.item()# 累加验证损失
            correct = 0
            total = 0

            # 计算准确率（四舍五入后）
            predictions = outputs.round()

            correct += (predictions == targets).sum().item() # 统计预测正确的样本数
            total += targets.size(0) # 统计总样本数

    # 计算平均验证损失
    avg_val_loss = val_loss / len(val_loader)
    accuracy = 100 * correct / total

    # 更新实时图表
    update_plot(epoch, avg_val_loss)

    # 打印epoch摘要
    epoch_time = time.time() - epoch_start
    print(f"Epoch {epoch + 1}/{EPOCHS} | "
          f"训练损失: {avg_train_loss:.6f} | "
          f"验证损失: {avg_val_loss:.6f} | "
          f"准确率: {accuracy:.2f}% | "
          f"时间: {epoch_time:.2f}s")

    # 保存最佳模型
    if avg_val_loss < best_val_loss:
        best_val_loss = avg_val_loss
        torch.save(model.state_dict(), SAVE_PATH)
        print(f"✅ 保存最佳模型 (验证损失: {best_val_loss:.6f})")
    else:
        print("❌ 模型未更新")

# 训练总结
total_time = time.time() - start_time
print(f"\n训练完成! 总耗时: {total_time:.2f}秒")
print(f"最佳验证损失: {best_val_loss:.6f}")
print(f"模型已保存至: {SAVE_PATH}")

# 保存最终图表
plt.ioff()
plt.savefig('training_loss.png')
plt.pause(3)  # 显示图像3秒
plt.close()  # 自动关闭图像
