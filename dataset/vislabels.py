import os
import cv2
import numpy as np
from pathlib import Path


def visualize_annotations(image_dir, label_dir, output_dir, class_names):
    """
    可视化 LabelImg 标注的图像和边界框，并保存结果。

    参数:
    image_dir (str): 包含图像的目录路径
    label_dir (str): 包含 YOLO 格式标注文件(.txt)的目录路径
    output_dir (str): 保存可视化结果的目录路径
    class_names (list): 类别名称列表
    """
    # 确保输出目录存在
    os.makedirs(output_dir, exist_ok=True)

    # 支持的图像扩展名
    image_extensions = ('.jpg', '.jpeg', '.png')

    # 随机生成颜色用于不同类别
    np.random.seed(42)
    colors = np.random.randint(0, 255, size=(len(class_names), 3), dtype=np.uint8).tolist()

    # 遍历标注文件
    label_files = [f for f in os.listdir(label_dir) if f.endswith('.txt')]
    processed_count = 0
    missing_count = 0

    for label_file in label_files:
        # 获取文件名（不含扩展名）
        base_name = os.path.splitext(label_file)[0]

        # 查找对应图像
        image_path = None
        for ext in image_extensions:
            temp_path = os.path.join(image_dir, base_name + ext)
            if os.path.exists(temp_path):
                image_path = temp_path
                break

        if image_path is None:
            print(f"未找到对应图像: {base_name}")
            missing_count += 1
            continue

        # 读取图像
        image = cv2.imread(image_path)
        if image is None:
            print(f"无法读取图像: {image_path}")
            missing_count += 1
            continue

        # 获取图像尺寸
        height, width = image.shape[:2]

        # 读取标注文件
        label_path = os.path.join(label_dir, label_file)
        with open(label_path, 'r') as f:
            lines = f.readlines()

        # 绘制边界框
        for line in lines:
            if not line.strip():
                continue
            # 解析 YOLO 格式: class_id x_center y_center width height (归一化)
            class_id, x_center, y_center, box_width, box_height = map(float, line.strip().split())
            class_id = int(class_id)

            # 转换为像素坐标
            x_center *= width
            y_center *= height
            box_width *= width
            box_height *= height

            # 计算边界框左上角和右下角坐标
            x1 = int(x_center - box_width / 2)
            y1 = int(y_center - box_height / 2)
            x2 = int(x_center + box_width / 2)
            y2 = int(y_center + box_height / 2)

            # 获取类别名称和颜色
            class_name = class_names[class_id] if class_id < len(class_names) else f"Unknown_{class_id}"
            color = colors[class_id % len(colors)]

            # 绘制边界框
            cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)

            # 绘制类别标签
            label = f"{class_name}"
            (label_width, label_height), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(image, (x1, y1 - label_height - baseline), (x1 + label_width, y1), color, -1)
            cv2.putText(image, label, (x1, y1 - baseline), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        # 保存可视化结果
        output_path = os.path.join(output_dir, f"{base_name}_annotated{Path(image_path).suffix}")
        cv2.imwrite(output_path, image)
        processed_count += 1

        if processed_count % 100 == 0:
            print(f"已处理 {processed_count} 个文件...")

    print(f"\n完成！共处理 {processed_count} 个文件，{missing_count} 个文件缺失对应图像。")


if __name__ == "__main__":
    # 配置参数
    image_dir = r"E:\images\predict4\images"  # 图像目录
    label_dir = r"E:\images\predict4\labels"  # 标注目录
    output_dir = r"E:\images\predict4\visualized"  # 输出目录
    class_names = ['hand']  # 类别名称列表

    # 验证输入路径
    if not os.path.exists(image_dir):
        print(f"错误：图像目录 {image_dir} 不存在！")
    elif not os.path.exists(label_dir):
        print(f"错误：标注目录 {label_dir} 不存在！")
    else:
        visualize_annotations(image_dir, label_dir, output_dir, class_names) 