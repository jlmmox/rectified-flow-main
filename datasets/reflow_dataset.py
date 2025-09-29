
import torch  # 导入PyTorch库
import cv2  # 导入OpenCV用于读取图片
from torch.utils.data import Dataset  # 导入Dataset基类
from typing import List, Union, Tuple, Optional, Any  # 类型注解
from PIL import Image  # 导入PIL用于图片处理（本文件未用到）
import numpy as np  # 导入numpy用于处理npy文件
from torchvision.transforms import ToTensor  # 导入ToTensor用于图片转换
import os  # 导入os用于文件操作


class ReflowDataset(Dataset):  # 定义Reflow专用数据集
    """ReflowDataset
    用于训练Reflow模型的数据集
    
    Args:
        img_root_path (str): 图像的根路径
        noise_root_path (str): 噪声的根路径
        transform (optional): 图像transform. Defaults to None.
    """

    def __init__(self,
                 img_root_path: str,
                 noise_root_path: str,
                 transform: Optional[Any] = None):
        # 通过根路径获得所有图片的路径
        self.img_path = []  # 存储图片路径
        self.noise_path = []  # 存储噪声路径
        self.labels = []  # 存储标签
        for label in os.listdir(img_root_path):  # 遍历每个类别文件夹
            img_path = os.path.join(img_root_path, label)  # 当前类别图片文件夹
            noise_path = os.path.join(noise_root_path, label)  # 当前类别噪声文件夹
            for img_name in os.listdir(img_path):  # 遍历该类别下所有图片
                self.labels.append(int(label))  # 添加标签
                self.img_path.append(os.path.join(img_path, img_name))  # 添加图片路径
                self.noise_path.append(
                    os.path.join(noise_path, img_name.replace('.png', '.npy')))  # 添加噪声路径
        self.transform = transform  # 保存transform

    def __len__(self):  # 返回数据集大小
        return len(self.img_path)

    def __getitem__(self, idx):  # 获取单个样本
        img_path = self.img_path[idx]  # 获取图片路径
        noise_path = self.noise_path[idx]  # 获取噪声路径
        label = self.labels[idx]  # 获取标签
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)  # 读取灰度图片
        noise = np.load(noise_path)  # 读取npy噪声
        if self.transform:
            img = self.transform(img)  # 应用transform
        noise = torch.tensor(noise)  # 转为tensor
        noise = noise.squeeze(0)  # 删除一维
        return {'img': img, 'noise': noise, 'label': label}  # 返回样本



if __name__ == '__main__':  # 主程序入口
    transform = ToTensor()  # 定义transform
    dataset = ReflowDataset('./data/reflow_img', './data/reflow_noise',
                            transform)  # 实例化数据集
    sample = dataset[100]  # 获取第100个样本
    img, noise, label = sample['img'], sample['noise'], sample['label']  # 拆包
    print(len(dataset))  # 打印数据集大小
    print(img.shape, noise.shape, label)  # 打印样本形状和标签
    print(img.max(), img.min())  # 打印图片最大最小值
