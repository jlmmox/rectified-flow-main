
from infer import infer  # 导入推理函数
import torch  # 导入PyTorch库
import os  # 导入os库用于文件操作


if __name__ == '__main__':  # 主程序入口
    # 每个数字生成100000张图像
    # 为了做reflow，生成了10W*10=100W张图像
    # reflow可以让加噪过程的交点数目更少，采样速度更快，但会牺牲采样质量
    # 1-RF -> 2-RF
    for i in range(10):  # 遍历0-9数字
        save_path = f'./data/reflow_img/{i}'  # 设置图片保存路径
        save_noise_path = f'./data/reflow_noise/{i}'  # 设置噪声保存路径
        y = [i] * 100000  # 构造标签
        infer(checkpoint_path='./checkpoints/v1.1-cfg/miniunet_49.pth',  # 推理生成图片
              base_channels=64,
              step=20,
              num_imgs=100000,
              y=torch.tensor(y),
              cfg_scale=7.0,
              save_path=save_path,
              save_noise_path=save_noise_path,
              device='cuda')
