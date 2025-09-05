import torch
import torch.nn as nn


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

print("加载模型中……")
# 加载模型
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = AdditionModel()
model.load_state_dict(torch.load('model.pth', map_location=device))
model.eval()
print("模型加载完成！")


def predict(a, b):
    inputs = torch.tensor([a, b], dtype=torch.float32)
    with torch.no_grad():
        output = model(inputs)
    return output.item()


# 用户交互
if __name__ == "__main__":
    print("加法预测器")
    while True:
        try:
            a = int(input("输入第一个数字: "))
            b = int(input("输入第二个数字: "))

            prediction = predict(a, b)
            round_prediction = round(prediction)
            actual = a + b

            print(f"模型预测: {a} + {b} = {round_prediction}({prediction})")
            print(f"实际结果: {a} + {b} = {actual}")
            print(f"Result: {'✅ Correct!' if round_prediction == actual else '❌ Incorrect'}")
            print("-" * 30)

        except ValueError:
            print("无效输入，请重新输入整数！")
        except KeyboardInterrupt:
            print("\n程序已退出")
            break