import os
from pathlib import Path


def update_label_classes(label_dir, output_dir=None):
    """
    批量修改 YOLO 格式标注文件的类别 ID，将 0,1,2,3 替换为 3,2,1,0。

    参数:
    label_dir (str): 包含 YOLO 格式标注文件(.txt)的目录路径
    output_dir (str, optional): 保存修改后标注文件的目录路径。如果为 None，则覆盖原文件
    """
    # 定义类别 ID 映射
    class_mapping = {0: 1, 1: 0, 2: 2, 3: 3}

    # 确保输出目录存在（如果指定）
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    # 获取所有 .txt 文件
    label_files = [f for f in os.listdir(label_dir) if f.endswith('.txt')]
    modified_count = 0
    error_count = 0

    for label_file in label_files:
        label_path = os.path.join(label_dir, label_file)
        try:
            # 读取标注文件
            with open(label_path, 'r') as f:
                lines = f.readlines()

            # 修改类别 ID
            new_lines = []
            for line in lines:
                if not line.strip():
                    new_lines.append(line)
                    continue
                parts = line.strip().split()
                if len(parts) < 5:
                    print(f"警告：文件 {label_file} 格式错误，跳过该行: {line.strip()}")
                    new_lines.append(line)
                    continue

                class_id = int(float(parts[0]))  # 确保类 ID 是整数
                if class_id not in class_mapping:
                    print(f"警告：文件 {label_file} 中发现未知类 ID {class_id}，跳过该行")
                    new_lines.append(line)
                    continue

                # 替换类 ID
                parts[0] = str(class_mapping[class_id])
                new_lines.append(' '.join(parts) + '\n')

            # 保存修改后的文件
            output_path = os.path.join(output_dir if output_dir else label_dir, label_file)
            with open(output_path, 'w') as f:
                f.writelines(new_lines)
            modified_count += 1
            print(f"已修改文件: {label_file}")

        except Exception as e:
            print(f"处理文件 {label_file} 时出错: {e}")
            error_count += 1

    print(f"\n完成！共修改 {modified_count} 个文件，{error_count} 个文件处理失败。")


if __name__ == "__main__":
    # 用户输入路径
    label_dir = 'E:\\try\\labels'
    output_dir = "E:\\try\\news"

    # 验证输入
    if not os.path.exists(label_dir):
        print(f"错误：标注目录 {label_dir} 不存在！")
    elif output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)
        update_label_classes(label_dir, output_dir)
    else:
        update_label_classes(label_dir, output_dir) 