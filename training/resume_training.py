from ultralytics import YOLO
import os

def resume_training(model_path, data_config, epochs=50, imgsz=640, batch=16, device=0):
    """
    Resume training a YOLOv8 model from a checkpoint.

    Args:
        model_path (str): Path to the checkpoint file (e.g., 'last.pt')
        data_config (str): Path to the data configuration file (e.g., 'data.yaml')
        epochs (int): Number of additional epochs to train
        imgsz (int): Input image size
        batch (int): Batch size
        device (int or str): Device to train on (e.g., 0 for GPU, 'cpu' for CPU)
    """
    try:
        # Verify model file exists
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file {model_path} not found")

        # Verify data config file exists
        if not os.path.exists(data_config):
            raise FileNotFoundError(f"Data config file {data_config} not found")

        # Load the model from checkpoint
        model = YOLO(model_path)

        # Resume training
        results = model.train(
            data=data_config,  # Path to dataset config
            epochs=epochs,  # Additional epochs to train
            imgsz=imgsz,  # Image size
            batch=batch,  # Batch size
            device=device,  # Device (GPU/CPU)
            resume=True,  # Explicitly enable resume from checkpoint
            project="runs/train-462resume",  # Output directory
            name="exp_resume",  # Experiment name
            exist_ok=True,  # Allow overwriting existing directory
            save_period=1,  # Save checkpoint every epoch
            patience=10,  # Early stopping after 10 epochs with no improvement
            optimizer="AdamW",  # Optimizer
            lr0=0.001,  # Initial learning rate
            cos_lr=True,  # Use cosine learning rate scheduler
            amp=True  # Automatic mixed precision training
        )

        print("Training resumed successfully")
        return results

    except Exception as e:
        print(f"Error during training: {str(e)}")
        raise


# Example usage
if __name__ == "__main__":
    # Define paths and parameters
    model_path = 'E:\\all-project\\ultralytics\\runs\\train-462\\yolov8-hands\\weights\\last.pt'  # Replace with your model path
    data_config = "E:\\all-project\\ultralytics\\cfg\\datasets\\hands.yaml"  # Replace with your data.yaml path
    epochs = 50
    imgsz = 1088
    batch = 16
    device = 0  # Use 0 for GPU, or 'cpu' for CPU

    # Start training
    resume_training(model_path, data_config, epochs, imgsz, batch, device)

