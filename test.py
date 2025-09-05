import torch
import torch.nn as nn
from tqdm import tqdm  # 导入tqdm库


# 定义相同的模型结构
class AdditionModel(nn.Module):
    def __init__(self):
        super(AdditionModel, self).__init__()
        self.fc = nn.Sequential(
            nn.Linear(2, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1))

    def forward(self, x):
        return self.fc(x)


# 加载模型
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = AdditionModel()
model.load_state_dict(torch.load('model.pth', map_location=device))
model.eval()


def predict(a, b):
    inputs = torch.tensor([a, b], dtype=torch.float32)
    with torch.no_grad():
        output = model(inputs)
    return output.item()


Correct = 0
Incorrect = 0
Bad = []
# 用户交互
if __name__ == '__main__':
    total_iterations = 500 * 500  # 总迭代次数
    progress_bar = tqdm(total=total_iterations, desc='Testing Progress')  # 创建进度条

    for a in range(0, 500):
        for b in range(0, 500):
            prediction = predict(a, b)
            actual = a + b
            if round(prediction) == actual:
                Correct += 1
            else:
                Incorrect += 1
                Bad.append(f"❌ {a} + {b} = {actual} (Predicted: {prediction})")
            progress_bar.update(1)  # 更新进度条

    progress_bar.close()  # 关闭进度条

    print("*" * 10 + 'Bad' + "*" * 10)
    for bad in Bad:
        print(bad)
    print("*" * 10 + 'Bad' + "*" * 10)

    print('Correct:', Correct)
    print('Incorrect:', Incorrect)
    print('Accuracy:', f'{Correct / (Correct + Incorrect) * 100:.2f}%')
