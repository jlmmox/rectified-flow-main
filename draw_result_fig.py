
import matplotlib.pyplot as plt  # 导入matplotlib用于绘图
import cv2  # 导入OpenCV用于读取和处理图片
import os  # 导入os用于文件操作


# 读取results文件夹的100张图片
# img_folder = './results/reflow-cfg'  # v1.2
img_folder = 'results/cfg'  # v1.1  # 设置图片文件夹路径
img_files = [
    os.path.join(img_folder, f) for f in os.listdir(img_folder)
    if f.endswith('.png')
][:100]  # 获取前100张png图片的完整路径
# 按照自然数顺序排列
img_files.sort(key=lambda x: int(os.path.basename(x).split('.')[0]))  # 按文件名数字排序

fig, axes = plt.subplots(nrows=10, ncols=10, figsize=(10, 10))  # 创建10x10子图

for ax, img_file in zip(axes.flatten(), img_files):  # 遍历每个子图和图片
    img = cv2.imread(img_file)  # 读取图片
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # BGR转RGB
    ax.imshow(img_rgb)  # 显示图片
    ax.axis('off')  # 关闭坐标轴

plt.subplots_adjust(wspace=0.1, hspace=0.1)  # 调整子图间距
plt.tight_layout()  # 自动调整布局
plt.show()  # 显示拼图
