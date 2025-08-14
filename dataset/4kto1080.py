import cv2
import numpy as np
import os

# 配置路径
input_path = r"E:\try\frame_000224.jpg"  # 输入 4K 图片路径
output_path = r"E:\try\resized_frame_000224-640.jpg"  # 输出 1088x1088 图片路径

# 目标分辨率
target_size = 640

def resize_image(image_path: str, target_size: int) -> np.ndarray:
    """
    Resize 4K image to 1088x1088 with letterbox padding.
    """
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Failed to load image: {image_path}")

    original_shape = img.shape[:2]  # (height, width)
    scale = min(target_size / original_shape[1], target_size / original_shape[0])
    new_w, new_h = int(original_shape[1] * scale), int(original_shape[0] * scale)

    img_resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    img_padded = np.full((target_size, target_size, 3), 114, dtype=np.uint8)  # Gray padding
    img_padded[:new_h, :new_w] = img_resized

    return img_padded

if __name__ == "__main__":
    try:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        resized_img = resize_image(input_path, target_size)
        cv2.imwrite(output_path, resized_img)
        print(f"Processed and saved: {output_path}")
    except Exception as e:
        print(f"Error processing image: {str(e)}")

