
import torch  # 导入PyTorch库
import torch.nn.functional as F  # 导入PyTorch的函数式API

# 老司机开车理论->三要素：路线、车、司机


class RectifiedFlow:  # 定义RectifiedFlow算法主类
    # 车：图像生成一个迭代公式 ODE f(t+dt) = f(t) + dt*f'(t)
    def euler(self, x_t, v, dt):  # 欧拉方法推进一步
        """ 使用欧拉方法计算下一个时间步长的值
        Args:
            x_t: 当前的值，维度为 [B, C, H, W]
            v: 当前的速度，维度为 [B, C, H, W]
            dt: 时间步长
        """
        x_t = x_t + v * dt  # 欧拉公式更新x_t
        return x_t  # 返回更新后结果

    # 路线
    # v1.2: reflow增加x_0的输入
    def create_flow(self, x_1, t, x_0=None):  # 构建流函数
        """ 使用x_t = t * x_1 + (1 - t) * x_0公式构建x_0到x_1的流
        X_1是原始图像 X_0是噪声图像（服从标准高斯分布）
        Args:
            x_1: 原始图像，维度为 [B, C, H, W]
            t: 一个标量，表示时间，时间范围为 [0, 1]，维度为 [B]
            x_0: 噪声图像，维度为 [B, C, H, W]，默认值为None
        Returns:
            x_t: 在时间t的图像，维度为 [B, C, H, W]
            x_0: 噪声图像，维度为 [B, C, H, W]
        """
        if x_0 is None:
            x_0 = torch.randn_like(x_1)  # 默认生成高斯噪声
        t = t[:, None, None, None]  # 扩展t维度以便广播
        x_t = t * x_1 + (1 - t) * x_0  # 按公式生成流
        return x_t, x_0  # 返回流和噪声

    # 司机
    def mse_loss(self, v, x_1, x_0):  # 损失函数
        """ 计算RectifiedFlow的损失函数
        L = MSE(x_1 - x_0 - v(t))  匀速直线运动
        Args:
            v: 速度，维度为 [B, C, H, W]
            x_1: 原始图像，维度为 [B, C, H, W]
            x_0: 噪声图像，维度为 [B, C, H, W]
        """
        loss = F.mse_loss(x_1 - x_0, v)  # 计算MSE损失
        # loss = torch.mean((x_1 - x_0 - v)**2)  # 另一种写法
        return loss  # 返回损失


if __name__ == '__main__':  # 主程序入口
    # 时间越大，越是接近原始图像
    rf = RectifiedFlow()  # 实例化RectifiedFlow
    x_t = rf.create_flow(torch.ones(2, 3, 4, 4), 0.999)  # 测试create_flow
    print(x_t)  # 打印结果
