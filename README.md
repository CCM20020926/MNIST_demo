# MNIST 手写数字识别实验

数据集链接： [https://www.kaggle.com/datasets/scolianni/mnistasjpg](https://www.kaggle.com/datasets/scolianni/mnistasjpg)

参考链接：[https://cloud.baidu.com/article/3670641](https://cloud.baidu.com/article/3670641)

关键步骤

## 一、导入相关库、配置基本参数
```python
from torchvision import transforms, datasets
from torch.utils.data.dataset import random_split
from torch.utils.data import DataLoader
from model import LeNet
import torch
from torch.nn import CrossEntropyLoss
from torch.optim import Adam
from tqdm import tqdm
import pandas as pd
import os

DATASET_ROOT = "/home/ccm/datasets/MNIST/trainingSet/trainingSet"  # 根据实际下载目录填写
TRAIN_RATIO = 0.8
BATCH_SIZE = 64
TRAIN_EPOCHS = 20
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CHECKPOINT_ROOT = "./checkpoints"
LOG_PATH = "./logs.csv"
SEED = 42

torch.manual_seed(SEED)

if not os.path.exists(CHECKPOINT_ROOT):
    os.makedirs(CHECKPOINT_ROOT)
```

## 二、数据加载、预处理与划分
```python
# （一） 定义预处理操作
transfrom = transforms.Compose([
   # transforms.Resize((28, 28)),  # 图像缩放操作。（MNIST 数据集图像尺寸均为 28*28，所以无需尺寸处理。但一般图像处理任务中需要考虑此步骤）
   # transforms.CenterCrop(28),   # 从中央裁剪出 28*28 的子图。（对于MNIST数据集无需考虑此环节，但一般图像处理任务中需要考虑）
    transforms.Grayscale(num_output_channels=1), # 转为灰度图像（只包含一个颜色通道） 
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))  # 正则化处理。 (0.1307, ) 是 MINST 像素均值， (0.3081, ) 是 MINST 像素标准差。 （因为MINST是灰度图像， 所以均值、标准差只包含一个元素）
    ])

# （二） 加载数据集
print("********** Preprocess **********")
dataset = datasets.ImageFolder(root=DATASET_ROOT, transform=transfrom)  # 数据集目录满足格式： <ROOT_DIR>/<label>/<data_file>

print("Length of dataset:", len(dataset))
print("Index of labels:", dataset.class_to_idx)
print("Shape:", dataset[0][0].shape)  # 形状格式： (N, H, W)  N - 颜色通道数 （对于 RGB 图像是3， 对于灰度图像是1）， H - 图像高度（像素行数） W - 图像宽度（像素列数） 

train_size = int(TRAIN_RATIO * len(dataset))
eval_size = len(dataset) - train_size

train_ds, eval_ds = random_split(dataset, lengths=[train_size, eval_size])

train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
eval_dl = DataLoader(eval_ds, batch_size=BATCH_SIZE, shuffle=False)

print("Train data batches num:", len(train_dl))
print("Eval data batches num:", len(eval_dl))
```

## 三、模型、损失函数定义
```python
import torch.nn as nn
import torch.nn.functional as F

# LeNet 变体 （参考 https://cloud.baidu.com/article/3670641）
class LeNet(nn.Module):
    def __init__(self):
        super().__init__()

        self.conv1 = nn.Conv2d(1, 6, 5)
        self.conv2 = nn.Conv2d(6, 16, 5)
        
        self.fc1 = nn.Linear(16*4*4, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, 10)
    
    def forward(self, x):
        x = F.max_pool2d(F.relu(self.conv1(x)), (2, 2))
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)
        
        x = x.view(-1, 16*4*4)
        
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        
        x = self.fc3(x)
        return x


le_net = LeNet()
loss_func = CrossEntropyLoss()
```

## 四、训练过程定义（包括优化器定义、模型调参过程设置、检查点与日志保存）
```python
def train(model: torch.nn.Module, resume_from_checkpoint_num: int=None):
    epochs = []
    train_loss_per_epoch = []
    eval_loss_per_epoch = []
    eval_acc_per_epoch = []
    
    start_epoch = 1


    if resume_from_checkpoint_num is not None:
        # 加载旧检查点参数
        state_dict = torch.load(f"{CHECKPOINT_ROOT}/checkpoint-{resume_from_checkpoint_num}")
        model.load_state_dict(state_dict)

        # 读取旧日志
        old_log = pd.read_csv(LOG_PATH)
        
        epochs = old_log["epochs"].to_list()
        train_loss_per_epoch = old_log["train_loss"].to_list()
        eval_loss_per_epoch = old_log["eval_loss"].to_list()
        eval_acc_per_epoch = old_log["eval_acc"].to_list()

        start_epoch = len(epochs) + 1


    model = model.to(DEVICE)
    optimizer = Adam(model.parameters(), lr=0.001)  # 默认学习率值：0.001 （注意此处必需放在model迁移到训练设备后!!）

    print("Start from Epoch", start_epoch)

    for epoch in range(start_epoch, TRAIN_EPOCHS + 1):
        print("Epoch", epoch)
        epochs.append(epoch)

        train_loss = 0
        eval_loss = 0
        eval_right_num = 0

        # 训练环节
        model.train()
        for data, label in tqdm(train_dl):
            data = data.to(DEVICE)
            label = label.to(DEVICE)
            pred = model(data)

            loss = loss_func(pred, label)
            train_loss += loss.cpu().item()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        train_loss = train_loss / len(train_dl)
        print("Average Train Loss:", train_loss)
        train_loss_per_epoch.append(train_loss)

        # 评估环节
        model.eval()
        print("Eval ...")
        for data, label in tqdm(eval_dl):
            data = data.to(DEVICE)
            label = label.to(DEVICE)
            with torch.no_grad():
                pred = model(data)
            
            loss = loss_func(pred, label)
            eval_loss += loss.cpu().item()

            pred_label = torch.argmax(pred, dim=-1)
            right_num = (pred_label == label).sum().cpu().item()
            eval_right_num += right_num

        eval_loss = eval_loss / len(eval_dl)
        eval_acc = eval_right_num / len(eval_ds)
        print("Average Eval Loss:", eval_loss)
        print("Eval Accuracy:", eval_acc)

        eval_loss_per_epoch.append(eval_loss)
        eval_acc_per_epoch.append(eval_acc)

        # 保存检查点
        save_path = f"{CHECKPOINT_ROOT}/checkpoint-{epoch}.pth"
        torch.save(model.state_dict(), save_path)

     # 保存训练和评估日志
    df = pd.DataFrame(
        {
            "epochs": epochs,
            "train_loss": train_loss_per_epoch,
            "eval_loss": eval_loss_per_epoch,
            "eval_acc": eval_acc_per_epoch
        }
    )

    df.to_csv(LOG_PATH, index=None) 
```

