
import torch  # 导入PyTorch库
import torch.nn as nn  # 导入PyTorch的神经网络模块


# MiniUnet MNIST 28*28 4090 3G左右显存
class DownLayer(nn.Module):  # 定义下采样层，继承自nn.Module
    """MiniUnet的下采样层 Resnet
    """

    def __init__(self,
                 in_channels,
                 out_channels,
                 time_emb_dim=16,
                 downsample=False):
        super(DownLayer, self).__init__()  # 调用父类构造函数

        self.conv1 = nn.Conv2d(in_channels,
                               out_channels,
                               kernel_size=3,
                               padding=1)  # 第一个卷积层
        self.conv2 = nn.Conv2d(out_channels,
                               out_channels,
                               kernel_size=3,
                               padding=1)  # 第二个卷积层
        self.bn1 = nn.BatchNorm2d(out_channels)  # 第一个BN层
        self.bn2 = nn.BatchNorm2d(out_channels)  # 第二个BN层

        self.act = nn.ReLU()  # 激活函数

        self.fc = nn.Linear(time_emb_dim, in_channels)  # 时间编码线性层

        if in_channels != out_channels:
            self.shortcut = nn.Conv2d(in_channels, out_channels, kernel_size=1)  # 通道对齐的shortcut
        else:
            self.shortcut = None  # 不需要shortcut

        self.downsample = downsample  # 是否降采样
        if downsample:
            self.pool = nn.MaxPool2d(2)  # 最大池化降采样

        self.in_channels = in_channels  # 记录输入通道数

    def forward(self, x, temb):  # 前向传播
        # x: [B, C, H, W]
        res = x  # 残差分支
        x += self.fc(temb)[:, :, None, None]  # 加入时间编码
        x = self.conv1(x)  # 卷积1
        x = self.bn1(x)  # BN1
        x = self.act(x)  # 激活
        x = self.conv2(x)  # 卷积2
        x = self.bn2(x)  # BN2
        x = self.act(x)  # 激活

        if self.shortcut is not None:
            res = self.shortcut(res)  # shortcut通道对齐

        x = x + res  # 残差连接

        if self.downsample:
            x = self.pool(x)  # 池化降采样

        return x  # 返回输出


class UpLayer(nn.Module):  # 定义上采样层，继承自nn.Module
    """MiniUnet的上采样层
    """

    def __init__(self,
                 in_channels,
                 out_channels,
                 time_emb_dim=16,
                 upsample=False):
        super(UpLayer, self).__init__()  # 调用父类构造函数

        self.conv1 = nn.Conv2d(in_channels,
                               out_channels,
                               kernel_size=3,
                               padding=1)  # 第一个卷积层
        self.conv2 = nn.Conv2d(out_channels,
                               out_channels,
                               kernel_size=3,
                               padding=1)  # 第二个卷积层
        self.bn1 = nn.BatchNorm2d(out_channels)  # 第一个BN层
        self.bn2 = nn.BatchNorm2d(out_channels)  # 第二个BN层

        self.act = nn.ReLU()  # 激活函数

        self.fc = nn.Linear(time_emb_dim, in_channels)  # 时间编码线性层

        if in_channels != out_channels:
            self.shortcut = nn.Conv2d(in_channels, out_channels, kernel_size=1)  # 通道对齐的shortcut
        else:
            self.shortcut = None  # 不需要shortcut

        self.upsample = upsample  # 是否上采样
        if upsample:
            self.upsample = nn.Upsample(scale_factor=2)  # 上采样操作

    def forward(self, x, temb):  # 前向传播
        if self.upsample:
            x = self.upsample(x)  # 上采样操作
        res = x  # 残差分支

        x += self.fc(temb)[:, :, None, None]  # 加入时间编码
        x = self.conv1(x)  # 卷积1
        x = self.bn1(x)  # BN1
        x = self.act(x)  # 激活
        x = self.conv2(x)  # 卷积2
        x = self.bn2(x)  # BN2
        x = self.act(x)  # 激活

        if self.shortcut is not None:
            res = self.shortcut(res)  # shortcut通道对齐
        x = x + res  # 残差连接

        return x  # 返回输出


class MiddleLayer(nn.Module):  # 定义中间层，继承自nn.Module
    """MiniUnet的中间层
    """

    def __init__(self, in_channels, out_channels, time_emb_dim=16):
        super(MiddleLayer, self).__init__()  # 调用父类构造函数

        self.conv1 = nn.Conv2d(in_channels,
                               out_channels,
                               kernel_size=3,
                               padding=1)  # 第一个卷积层
        self.conv2 = nn.Conv2d(out_channels,
                               out_channels,
                               kernel_size=3,
                               padding=1)  # 第二个卷积层
        self.bn1 = nn.BatchNorm2d(out_channels)  # 第一个BN层
        self.bn2 = nn.BatchNorm2d(out_channels)  # 第二个BN层

        self.act = nn.ReLU()  # 激活函数

        self.fc = nn.Linear(time_emb_dim, in_channels)  # 时间编码线性层

        if in_channels != out_channels:
            self.shortcut = nn.Conv2d(in_channels, out_channels, kernel_size=1)  # 通道对齐的shortcut
        else:
            self.shortcut = None  # 不需要shortcut

    def forward(self, x, temb):  # 前向传播
        res = x  # 残差分支

        x += self.fc(temb)[:, :, None, None]  # 加入时间编码
        x = self.conv1(x)  # 卷积1
        x = self.bn1(x)  # BN1
        x = self.act(x)  # 激活
        x = self.conv2(x)  # 卷积2
        x = self.bn2(x)  # BN2
        x = self.act(x)  # 激活

        if self.shortcut is not None:
            x = self.shortcut(x)  # shortcut通道对齐
        x = x + res  # 残差连接

        return x  # 返回输出


class MiniUnet(nn.Module):  # 定义MiniUnet主结构，继承自nn.Module
    """采用MiniUnet，对MNIST数据做生成
        两个下采样block 一个中间block 两个上采样block
    """

    def __init__(self, base_channels=16, time_emb_dim=None):
        super(MiniUnet, self).__init__()  # 调用父类构造函数

        if time_emb_dim is None:
            self.time_emb_dim = base_channels  # 时间编码维度默认等于基础通道数
        else:
            self.time_emb_dim = time_emb_dim  # 否则用指定的

        self.base_channels = base_channels  # 记录基础通道数

        self.conv_in = nn.Conv2d(1, base_channels, kernel_size=3, padding=1)  # 输入卷积层

        self.down1 = nn.ModuleList([
            DownLayer(base_channels,
                      base_channels * 2,
                      time_emb_dim=self.time_emb_dim,
                      downsample=False),
            DownLayer(base_channels * 2,
                      base_channels * 2,
                      time_emb_dim=self.time_emb_dim)
        ])  # 第一组下采样block
        self.maxpool1 = nn.MaxPool2d(2)  # 第一次池化

        self.down2 = nn.ModuleList([
            DownLayer(base_channels * 2,
                      base_channels * 4,
                      time_emb_dim=self.time_emb_dim,
                      downsample=False),
            DownLayer(base_channels * 4,
                      base_channels * 4,
                      time_emb_dim=self.time_emb_dim)
        ])  # 第二组下采样block
        self.maxpool2 = nn.MaxPool2d(2)  # 第二次池化

        self.middle = MiddleLayer(base_channels * 4,
                                  base_channels * 4,
                                  time_emb_dim=self.time_emb_dim)  # 中间层

        self.upsample1 = nn.Upsample(scale_factor=2)  # 第一次上采样
        self.up1 = nn.ModuleList([
            UpLayer(
                base_channels * 8,  # concat后通道
                base_channels * 2,
                time_emb_dim=self.time_emb_dim,
                upsample=False),
            UpLayer(base_channels * 2,
                    base_channels * 2,
                    time_emb_dim=self.time_emb_dim)
        ])  # 第一组上采样block
        self.upsample2 = nn.Upsample(scale_factor=2)  # 第二次上采样
        self.up2 = nn.ModuleList([
            UpLayer(base_channels * 4,
                    base_channels,
                    time_emb_dim=self.time_emb_dim,
                    upsample=False),
            UpLayer(base_channels,
                    base_channels,
                    time_emb_dim=self.time_emb_dim)
        ])  # 第二组上采样block

        self.conv_out = nn.Conv2d(base_channels, 1, kernel_size=1, padding=0)  # 输出卷积层

    def time_emb(self, t, dim):  # 时间编码函数
        """对时间进行正弦函数的编码，单一维度
       目标：让模型感知到输入x_t的时刻t
       实现方式：多种多样
       输入x：[B, C, H, W] x += temb 与空间无关的，也即每个空间位置（H, W）,都需要加上一个相同的时间编码向量[B, C]
       假设B=1 t=0.1
       1. 简单粗暴法
       temb = [0.1] * C -> [0.1, 0.1, 0.1, ……]
       x += temb.reshape(1, C, 1, 1)
       2. 类似绝对位置编码方式
       本代码实现方式
       3. 通过学习的方式（保证T是离散的0， 1， 2， 3，……，T）
       temb_learn = nn.Parameter(T+1, dim)
       x += temb_learn[t, :].reshape(1, C, 1, 1)
       
        Args:
            t (float): 时间，维度为[B]
            dim (int): 编码的维度

        Returns:
            torch.Tensor: 编码后的时间，维度为[B, dim]  输入是[B, C, H, W]
        """
        # 生成正弦编码
        # 把t映射到[0, 1000]
        t = t * 1000  # 放大时间尺度
        freqs = torch.pow(10000, torch.linspace(0, 1, dim // 2)).to(t.device)  # 生成频率
        sin_emb = torch.sin(t[:, None] / freqs)  # 正弦编码
        cos_emb = torch.cos(t[:, None] / freqs)  # 余弦编码
        return torch.cat([sin_emb, cos_emb], dim=-1)  # 拼接为最终编码

    def label_emb(self, y, dim):  # 标签编码函数
        """对类别标签进行编码，同样采用正弦编码

        Args:
            y (torch.Tensor): 图像标签，维度为[B] label:0-9
            dim (int): 编码的维度

        Returns:
            torch.Tensor: 编码后的标签，维度为[B, dim]
        """
        y = y * 1000  # 放大标签尺度
        freqs = torch.pow(10000, torch.linspace(0, 1, dim // 2)).to(y.device)  # 生成频率
        sin_emb = torch.sin(y[:, None] / freqs)  # 正弦编码
        cos_emb = torch.cos(y[:, None] / freqs)  # 余弦编码
        return torch.cat([sin_emb, cos_emb], dim=-1)  # 拼接为最终编码

    def forward(self, x, t, y=None):  # 前向传播
        """前向传播函数

        Args:
            x (torch.Tensor): 输入数据，维度为[B, C, H, W]
            t (torch.Tensor): 时间，维度为[B]
            y (torch.Tensor, optional): 数据标签（每一个标签是一个类别int型）或text文本（下一版本支持）,维度为[B]或[B, L]。 Defaults to None.
        """
        # x:(B, C, H, W)
        # 时间编码加上
        x = self.conv_in(x)  # 输入卷积
        temb = self.time_emb(t, self.base_channels)  # 时间编码
        if y is not None:
            if len(y.shape) == 1:
                yemb = self.label_emb(y, self.base_channels)  # 标签编码
                yemb[y == -1] = 0.0  # -1为无条件，编码置零
                temb += yemb  # 条件信息融合
            else:
                pass  # 文本条件留空
        for layer in self.down1:
            x = layer(x, temb)  # 第一组下采样
        x1 = x  # 保存特征
        x = self.maxpool1(x)  # 池化
        for layer in self.down2:
            x = layer(x, temb)  # 第二组下采样
        x2 = x  # 保存特征
        x = self.maxpool2(x)  # 池化
        x = self.middle(x, temb)  # 中间层
        x = torch.cat([self.upsample1(x), x2], dim=1)  # 上采样+拼接
        for layer in self.up1:
            x = layer(x, temb)  # 第一组上采样
        x = torch.cat([self.upsample2(x), x1], dim=1)  # 上采样+拼接
        for layer in self.up2:
            x = layer(x, temb)  # 第二组上采样
        x = self.conv_out(x)  # 输出卷积
        return x  # 返回输出


if __name__ == '__main__':  # 主程序入口
    device = 'mps'  # 设备选择
    model = MiniUnet()  # 实例化模型
    model = model.to(device)  # 模型转到设备
    x = torch.randn(2, 1, 28, 28).to(device)  # 随机输入
    t = torch.randn(2).to(device)  # 随机时间
    y = torch.tensor([1, 2]).to(device)  # 随机标签

    out = model(x, t, y)  # 前向推理
    print(out.shape)  # 打印输出形状
    # torch.Size([2, 16, 28, 28])
