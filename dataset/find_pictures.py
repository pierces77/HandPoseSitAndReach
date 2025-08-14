import os
import shutil
from pathlib import Path


def copy_images_with_labels(image_dir, label_dir, output_dir):
    """
    将与标注文件同名的图像复制到指定输出目录。

    参数:
    image_dir (str): 包含所有图像的目录路径
    label_dir (str): 包含标注文件(.txt)的目录路径
    output_dir (str): 输出目录路径，用于存放匹配的图像
    """
    # 确保输出目录存在
    os.makedirs(output_dir, exist_ok=True)

    # 获取标注文件列表（.txt）
    label_files = [f for f in os.listdir(label_dir) if f.endswith('.txt')]

    # 支持的图像扩展名
    image_extensions = ('.jpg', '.jpeg', '.png')

    # 计数器
    copied_count = 0
    missing_count = 0

    # 遍历每个标注文件
    for label_file in label_files:
        # 获取文件名（不含扩展名）
        base_name = os.path.splitext(label_file)[0]

        # 在图像目录中查找同名图像
        for ext in image_extensions:
            image_path = os.path.join(image_dir, base_name + ext)
            if os.path.exists(image_path):
                # 复制图像到输出目录
                output_path = os.path.join(output_dir, base_name + ext)
                shutil.copy2(image_path, output_path)
                copied_count += 1
                print(f"已复制: {base_name + ext}")
                break
        else:
            # 如果没有找到对应图像，记录缺失
            print(f"未找到对应图像: {base_name}")
            missing_count += 1

    print(f"\n完成！共复制 {copied_count} 张图像，{missing_count} 个标注文件未找到对应图像。")


if __name__ == "__main__":
    # 用户输入路径
    image_dir = 'E:\\images\\complete'
    label_dir = "E:\\images\\labeled"
    output_dir = "E:\\images\\labeled-picture"

    # 验证输入路径
    if not os.path.exists(image_dir):
        print(f"错误：图像目录 {image_dir} 不存在！")
    elif not os.path.exists(label_dir):
        print(f"错误：标注目录 {label_dir} 不存在！")
    else:
        copy_images_with_labels(image_dir, label_dir, output_dir)

