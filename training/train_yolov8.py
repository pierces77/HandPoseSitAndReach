from ultralytics import YOLO
import multiprocessing

def train_yolov8():
    try:
        # 1. 加载模型
        model = YOLO(r'yolo11l.pt')  # 使用预训练模型 yolov8n.pt（轻量级，适合 RTX 3060）v

        # 2. 开始训练
        model.train(
            data='cfg/datasets/hands.yaml',  # 数据集配置文件路径（可替换为手掌数据集）
            epochs=100,                      # 训练轮数
            imgsz=640,                      # 输入图片尺寸（适配 4K 图像，resize 后）
            batch=16,
            multi_scale=True,
            # 批量大小（RTX 3060 12GB 显存，保守设置）
            device=0,                        # 使用 GPU（RTX 3060）
            workers=0,                       # 禁用多进程数据加载，规避 Windows 多进程问题
            project='runs/train-5000l-640',            # 训练结果保存目录
            name='yolov8-hands',            # 实验名称
            exist_ok=True,                   # 如果目录存在则继续
            amp=True,                        # 启用自动混合精度，节省显存
            patience=50,                     # 早停耐心值
            lr0=0.001,                       # 初始学习率（优化 4K 图像）
            optimizer='AdamW',               # 优化器
            cos_lr=True,                     # 使用余弦学习率调度
            verbose=True                     # 显示详细训练信息
        )
        print("Training completed successfully!")
    except Exception as e:
        print(f"Training failed with error: {str(e)}")

if __name__ == '__main__':
    # 确保在 Windows 上正确处理多进程
    multiprocessing.freeze_support()
    train_yolov8()

