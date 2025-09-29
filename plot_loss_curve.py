
import matplotlib.pyplot as plt  # 导入matplotlib用于绘图
import torch  # 导入PyTorch用于加载模型权重


if __name__ == '__main__':  # 主程序入口
    # 画Loss曲线看收敛情况
    checkpoint = torch.load('./checkpoints/v1.2-reflow-cfg/miniunet_19.pth')  # 加载模型权重文件
    loss_list = checkpoint['loss_list']  # 获取loss曲线
    plt.plot(loss_list)  # 绘制loss曲线
    plt.xlabel('Iteration')  # 横坐标标签
    plt.ylabel('Loss')  # 纵坐标标签
    plt.title('Loss Curve')  # 图标题
    plt.tight_layout()  # 自动调整布局
    plt.show()  # 显示图像
