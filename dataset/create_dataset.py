import os
import shutil
import random
import glob


def create_yolo_dataset_structure(image_folder, label_folder, output_folder='hands', val_split=0.2, seed=42):
    """
    构建 YOLO 所需的数据集结构，并按比例划分训练集和验证集。

    :param image_folder: 原始图片文件夹路径
    :param label_folder: 原始标签文件夹路径
    :param output_folder: 输出的根文件夹名（默认为 'hands'）
    :param val_split: 验证集比例（默认 20%）
    :param seed: 随机种子，保证可复现
    """
    # 设置随机种子
    random.seed(seed)

    # 检查输入路径是否存在
    if not os.path.exists(image_folder):
        raise FileNotFoundError(f"Image folder not found: {image_folder}")
    if not os.path.exists(label_folder):
        raise FileNotFoundError(f"Label folder not found: {label_folder}")

    # 获取所有图片文件（支持常见格式）
    image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.tif']
    image_files = []
    for ext in image_extensions:
        image_files.extend(glob.glob(os.path.join(image_folder, ext)))

    # 提取文件名（不含扩展名）作为唯一标识
    image_names = [os.path.splitext(os.path.basename(img))[0] for img in image_files]
    print(f"Found {len(image_names)} images.")

    # 确保每个图片都有对应的标签文件
    label_files = [os.path.join(label_folder, f"{name}.txt") for name in image_names]
    missing_labels = [label for label in label_files if not os.path.exists(label)]
    if missing_labels:
        print("Warning: Missing label files for some images:")
        for lbl in missing_labels[:10]:  # 只显示前10个
            print(f"  - {lbl}")
        # 可选择跳过或报错
        # raise FileNotFoundError(f"Missing {len(missing_labels)} label files.")

    # 过滤掉没有标签的图片
    valid_pairs = [(img, name) for img, name in zip(image_files, image_names)
                   if os.path.exists(os.path.join(label_folder, f"{name}.txt"))]
    if not valid_pairs:
        raise ValueError("No valid image-label pairs found!")

    print(f"Found {len(valid_pairs)} valid image-label pairs.")

    # 打乱顺序并划分
    random.shuffle(valid_pairs)
    n_val = int(len(valid_pairs) * val_split)
    val_set = valid_pairs[:n_val]
    train_set = valid_pairs[n_val:]

    print(f"Training set: {len(train_set)} samples")
    print(f"Validation set: {len(val_set)} samples")

    # 创建目录结构
    train_img_dir = os.path.join(output_folder, 'images', 'train')
    val_img_dir = os.path.join(output_folder, 'images', 'val')
    train_label_dir = os.path.join(output_folder, 'labels', 'train')
    val_label_dir = os.path.join(output_folder, 'labels', 'val')

    os.makedirs(train_img_dir, exist_ok=True)
    os.makedirs(val_img_dir, exist_ok=True)
    os.makedirs(train_label_dir, exist_ok=True)
    os.makedirs(val_label_dir, exist_ok=True)

    # 复制文件
    def copy_files(file_list, img_dest, label_dest):
        for img_path, name in file_list:
            # 复制图片
            shutil.copy2(img_path, img_dest)
            # 复制标签
            label_src = os.path.join(label_folder, f"{name}.txt")
            label_dest_file = os.path.join(label_dest, f"{name}.txt")
            shutil.copy2(label_src, label_dest_file)

    copy_files(train_set, train_img_dir, train_label_dir)
    copy_files(val_set, val_img_dir, val_label_dir)

    print(f"\nDataset structure created in '{output_folder}/'")
    print(f"Directory tree:")
    print(f"{output_folder}/")
    print(f"├── images/")
    print(f"│   ├── train/  [{len(train_set)} images]")
    print(f"│   └── val/    [{len(val_set)} images]")
    print(f"└── labels/")
    print(f"    ├── train/  [{len(train_set)} labels]")
    print(f"    └── val/    [{len(val_set)} labels]")


# ============= 使用示例 =============
if __name__ == "__main__":
    # 设置参数
    IMAGE_FOLDER = r"E:\images\predict4\images"  # 当前目录下的 images 文件夹
    LABEL_FOLDER = r"E:\images\predict4\labels"  # 当前目录下的 labels 文件夹
    OUTPUT_FOLDER = 'hands'  # 输出文件夹名
    VAL_SPLIT_RATIO = 0.3  # 验证集比例（这里是 20%）
    RANDOM_SEED = 42  # 随机种子

    create_yolo_dataset_structure(
        image_folder=IMAGE_FOLDER,
        label_folder=LABEL_FOLDER,
        output_folder=OUTPUT_FOLDER,
        val_split=VAL_SPLIT_RATIO,
        seed=RANDOM_SEED
    )

