
import torch  # 导入PyTorch库
import os  # 导入os库，用于文件和目录操作
import yaml  # 导入yaml库，用于读取配置文件
from datasets import ReflowDataset  # 导入ReflowDataset数据集
from torchvision.transforms import ToTensor, Compose, Normalize  # 导入图像变换相关方法
from torch.utils.data import DataLoader  # 导入DataLoader用于批量加载数据
from model import MiniUnet  # 导入自定义的MiniUnet模型
from torch.optim import Adam, AdamW  # 导入优化器
from torch.optim.lr_scheduler import StepLR  # 导入学习率调度器
from rectified_flow import RectifiedFlow  # 导入RectifiedFlow算法实现

# 1. reflow的训练要从上一个1-rectified flow(v1.1)模型的权重作为预训练权重
def train(config: str):  # 定义训练函数，参数为配置文件路径
    """训练reflow模型

    Args:
        config (str): yaml配置文件路径，包含以下参数：
            base_channels (int, optional): MiniUnet的基础通道数，默认值为16。
            epochs (int, optional): 训练轮数，默认值为10。
            batch_size (int, optional): 批大小，默认值为128。
            lr (float, optional): 学习率，默认值为1e-5。
            lr_adjust_epoch (int, optional): 学习率调整轮数，默认值为50。
            batch_print_interval (int, optional): batch打印信息间隔，默认值为100。
            checkpoint_save_interval (int, optional): checkpopint保存间隔(单位为epoch)，默认值为1。
            save_path (str, optional): 模型保存路径，默认值为'./checkpoints'。
            use_cfg (bool, optional): 是否使用Classifier-free Guidance训练条件生成模型，默认值为False。
            img_root_path (str, optional): reflow图像根路径，默认值为None。
            noise_root_path (str, optional): reflow噪声根路径，默认值为None。
            checkpoint_path (str, optional): 预训练模型路径，默认值为None。
            device (str, optional): 训练设备，默认值为'cuda'。

    """

    config = yaml.load(open(config, 'rb'), Loader=yaml.FullLoader)  # 读取yaml配置文件
    base_channels = config.get('base_channels', 16)  # 获取基础通道数
    epochs = config.get('epochs', 10)  # 获取训练轮数
    batch_size = config.get('batch_size', 128)  # 获取批大小
    lr_adjust_epoch = config.get('lr_adjust_epoch', 50)  # 获取学习率调整周期
    batch_print_interval = config.get('batch_print_interval', 100)  # 获取打印间隔
    checkpoint_save_interval = config.get('checkpoint_save_interval', 1)  # 获取模型保存间隔
    save_path = config.get('save_path', './checkpoints')  # 获取模型保存路径
    use_cfg = config.get('use_cfg', False)  # 是否使用CFG
    device = config.get('device', 'cuda')  # 获取设备

    lr = config.get('lr', 1e-5)  # 获取学习率
    img_root_path = config.get('img_root_path', None)  # 获取图片根路径
    noise_root_path = config.get('noise_root_path', None)  # 获取噪声根路径
    checkpoint_path = config.get('checkpoint_path', None)  # 获取预训练模型路径

    print('Training config:')  # 打印训练参数
    print(f'base_channels: {base_channels}')
    print(f'epochs: {epochs}')
    print(f'batch_size: {batch_size}')
    print(f'learning rate: {lr}')
    print(f'lr_adjust_epoch: {lr_adjust_epoch}')
    print(f'batch_print_interval: {batch_print_interval}')
    print(f'checkpoint_save_interval: {checkpoint_save_interval}')
    print(f'save_path: {save_path}')
    print(f'use_cfg: {use_cfg}')
    print(f'img_root_path: {img_root_path}')
    print(f'noise_root_path: {noise_root_path}')
    print(f'checkpoint_path: {checkpoint_path}')
    print(f'device: {device}')

    transform = Compose([ToTensor()])  # 定义数据预处理，将图片转为tensor
    print(f'Loading dataset from {img_root_path} and {noise_root_path}...')  # 打印数据集加载信息
    dataset = ReflowDataset(img_root_path=img_root_path,
                            noise_root_path=noise_root_path,
                            transform=transform)  # 构建Reflow数据集
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)  # 构建数据加载器
    print(f'Dataset Loaded: {len(dataset)} samples')  # 打印数据集大小

    model = MiniUnet(base_channels)  # 实例化MiniUnet模型
    model.to(device)  # 将模型转到指定设备
    print(f'Loading checkpoint from {checkpoint_path}...')  # 打印加载权重信息
    model.load_state_dict(torch.load(checkpoint_path)['model'])  # 加载预训练权重
    print('Checkpoint loaded.')  # 打印加载完成

    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=0.1)  # 定义优化器
    scheduler = StepLR(optimizer, step_size=lr_adjust_epoch, gamma=0.1)  # 定义学习率调度器
    rf = RectifiedFlow()  # 实例化RectifiedFlow算法
    loss_list = []  # 用于记录每步loss
    os.makedirs(save_path, exist_ok=True)  # 创建保存目录

    for epoch in range(epochs):  # 训练主循环
        for batch, data in enumerate(dataloader):  # 遍历每个batch
            x_1 = data['img']  # 获取原始图像
            x_0 = data['noise']  # 获取噪声图像
            y = data['label']  # 获取标签
            t = torch.rand(x_1.size(0))  # 随机采样t
            x_t, _ = rf.create_flow(x_1, t, x_0)  # 生成flow
            x_t = x_t.to(device)  # 数据转到设备
            x_0 = x_0.to(device)
            x_1 = x_1.to(device)
            t = t.to(device)
            optimizer.zero_grad()  # 梯度清零
            if use_cfg:  # 如果使用CFG
                x_t = torch.cat([x_t, x_t.clone()], dim=0)  # 拼接有条件和无条件数据
                t = torch.cat([t, t.clone()], dim=0)
                y = torch.cat([y, -torch.ones_like(y)], dim=0)
                x_1 = torch.cat([x_1, x_1.clone()], dim=0)
                x_0 = torch.cat([x_0, x_0.clone()], dim=0)
                y = y.to(device)
            else:
                y = None  # 不用条件
            v_pred = model(x=x_t, t=t, y=y)  # 前向推理
            loss = rf.mse_loss(v_pred, x_1, x_0)  # 计算loss
            loss.backward()  # 反向传播
            optimizer.step()  # 优化器更新
            if batch % batch_print_interval == 0:  # 按间隔打印loss
                print(f'[Epoch {epoch}] [batch {batch}] loss: {loss.item()}')
            loss_list.append(loss.item())  # 记录loss
        scheduler.step()  # 学习率调度
        if epoch % checkpoint_save_interval == 0 or epoch == epochs - 1 or epoch == 0:  # 按间隔保存模型
            print(f'Saving model {epoch} to {save_path}...')
            save_dict = dict(model=model.state_dict(),
                             optimizer=optimizer.state_dict(),
                             epoch=epoch,
                             loss_list=loss_list)
            torch.save(save_dict,
                       os.path.join(save_path, f'miniunet_{epoch}.pth'))  # 保存模型权重


if __name__ == '__main__':  # 主程序入口
    train(config='./config/train_reflow_config.yaml')  # 调用训练函数
