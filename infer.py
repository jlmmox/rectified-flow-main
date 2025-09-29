
import torch  # 导入PyTorch库
from model import MiniUnet  # 导入自定义MiniUnet模型
from rectified_flow import RectifiedFlow  # 导入RectifiedFlow算法实现
import cv2  # 导入OpenCV库用于图像保存
import os  # 导入os库用于文件操作
import numpy as np  # 导入numpy用于处理噪声数据


def infer(
        checkpoint_path,
        base_channels=16,
        step=50,  # 采样步数（Euler方法的迭代次数） 10步效果就很好 1步效果不好
        num_imgs=5,
        y=None,
        cfg_scale=7.0,
        save_path='./results',
        save_noise_path=None,
        device='cuda'):
    """flow matching模型推理

    Args:
        checkpoint_path (str): 模型路径
        base_channels (int, optional): MiniUnet的基础通道数，默认值为16。
        step (int, optional): 采样步数（Euler方法的迭代次数），默认值为50。
        num_imgs (int, optional): 推理一次生成图片数量，默认值为5。
        y (torch.Tensor, optional): 条件生成中的条件，可以为数据标签（每一个标签是一个类别int型）或text文本（下一版本支持）,维度为[B]或[B, L]，其中B要么与num_imgs相等，要么为1（所有图像依照同一个条件生成）。 
        cfg_scale (float, optional): Classifier-free Guidance的缩放因子，默认值为7.0，y如果是None，无论这个值是几都是无条件生成。这个值越大，多样性下降，但生成图像更符合条件要求。这个值越小，多样性增加，但生成图像可能不符合条件要求。
        save_path (str, optional): 保存路径，默认值为'./results'。
        save_noise_path (str, optional): 保存噪声路径，默认值为None。
        device (str, optional): 推理设备，默认值为'cuda'。
    """

    os.makedirs(save_path, exist_ok=True)  # 创建保存图片的目录
    if save_noise_path is not None:
        os.makedirs(save_noise_path, exist_ok=True)  # 创建保存噪声的目录（如需要）


    if y is not None:
        assert len(y.shape) == 1 or len(
            y.shape) == 2, 'y must be 1D or 2D tensor'  # 检查y维度
        assert y.shape[0] == num_imgs or y.shape[
            0] == 1, 'y.shape[0] must be equal to num_imgs or 1'  # 检查y数量
        if y.shape[0] == 1:
            y = y.repeat(num_imgs, 1).reshape(num_imgs)  # 单条件扩展为多图
        y = y.to(device)  # 条件转到设备

    model = MiniUnet(base_channels=base_channels)  # 实例化MiniUnet模型
    model.to(device)  # 模型转到设备
    model.eval()  # 设置为推理模式

    rf = RectifiedFlow()  # 实例化RectifiedFlow算法

    checkpoint = torch.load(checkpoint_path)  # 加载模型权重
    model.load_state_dict(checkpoint['model'])  # 加载权重到模型

    with torch.no_grad():  # 关闭梯度计算，加速推理
        for i in range(num_imgs):  # 生成num_imgs张图片
            print(f'Generating {i}th image...')  # 打印进度
            dt = 1.0 / step  # 计算Euler步长
            x_t = torch.randn(1, 1, 28, 28).to(device)  # 初始化噪声图像
            noise = x_t.detach().cpu().numpy()  # 保存初始噪声
            if y is not None:
                y_i = y[i].unsqueeze(0)  # 获取第i个条件
            for j in range(step):  # 采样步数循环
                if j % 10 == 0:
                    print(f'Generating {i}th image, step {j}...')  # 打印采样进度
                t = j * dt  # 当前时间步
                t = torch.tensor([t]).to(device)  # 转为tensor
                if y is not None:
                    v_pred_uncond = model(x=x_t, t=t)  # 无条件预测
                    v_pred_cond = model(x=x_t, t=t, y=y_i)  # 有条件预测
                    v_pred = v_pred_uncond + cfg_scale * (v_pred_cond - v_pred_uncond)  # CFG融合
                else:
                    v_pred = model(x=x_t, t=t)  # 无条件预测
                x_t = rf.euler(x_t, v_pred, dt)  # Euler法更新x_t
            x_t = x_t[0]  # 去掉batch维
            x_t = x_t.clamp(0, 1)  # 归一化到[0,1]
            img = x_t.detach().cpu().numpy()  # 转为numpy
            img = img[0] * 255  # 转为uint8像素
            img = img.astype('uint8')
            cv2.imwrite(os.path.join(save_path, f'{i}.png'), img)  # 保存图片
            if save_noise_path is not None:
                np.save(os.path.join(save_noise_path, f'{i}.npy'), noise)  # 保存噪声



if __name__ == '__main__':  # 主程序入口
    y = []  # 构造标签列表
    for i in range(10):
        y.extend([i] * 10)  # 每个数字出现10次
    # v1.1 1-RF推理
    infer(checkpoint_path='./checkpoints/v1.1-cfg/miniunet_49.pth',
          base_channels=64,
          step=2,
          num_imgs=100,
          y=torch.tensor(y),
          cfg_scale=5.0,
          save_path='./results/cfg',
          device='cuda')

    # v1.2 2-RF推理
    infer(checkpoint_path='./checkpoints/v1.2-reflow-cfg/miniunet_19.pth',
          base_channels=64,
          step=2,
          num_imgs=100,
          y=torch.tensor(y),
          cfg_scale=5.0,
          save_path='./results/reflow-cfg',
          device='cuda')
