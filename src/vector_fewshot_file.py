import torch
from transformers import CLIPProcessor, CLIPModel
from PIL import Image
import numpy as np
import os
from cub200_local import load_cub_2011_train_test_as_numpy

# === Cấu hình model CLIP ===
device = "cuda" if torch.cuda.is_available() else "cpu"
model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device)
processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

# === Hàm chuyển đổi ảnh numpy → PIL → embedding CLIP ===
def get_image_embedding(img_array):
    if img_array.dtype != np.uint8:
        img_array = (img_array * 255).clip(0, 255).astype(np.uint8)
    image = Image.fromarray(img_array)
    
    inputs = processor(images=image, return_tensors="pt").to(device)
    with torch.no_grad():
        embedding = model.get_image_features(**inputs)
    return embedding.cpu().numpy().squeeze()

# === Bắt đầu thực thi ===
if __name__ == "__main__":
    # 1. Nạp dữ liệu ảnhlo,000
    print("Đang nạp dữ liệu ảnh từ CUB2011...")
    train_images, _, _, _, _, _, _ = load_cub_2011_train_test_as_numpy()
    print(f"Đã nạp thành công {len(train_images)} ảnh vào bộ nhớ.")

    # 2. Nạp file .npy chứa 44 ảnh mẫu
    try:
        golden_images_info = np.load('result/uncertain_set/44imgs(FULL).npy', allow_pickle=True)
    except FileNotFoundError:
        print("Lỗi: Không tìm thấy file .npy chứa thông tin 44 ảnh.")
        exit()

    example_database = []
    print(f"\nBắt đầu tạo embedding cho {len(golden_images_info)} ảnh mẫu...")

    # 3. Tạo embedding cho từng ảnh
    for item in golden_images_info:
        try:
            image_index, label = item
            raw_image_data = train_images[image_index]
            embedding = get_image_embedding(raw_image_data)

            example_database.append({
                'id': image_index,
                'label': label,
                'embedding': embedding
            })
            print(f"Đã tạo embedding thành công cho ảnh có ID: {image_index}")

        except IndexError:
            print(f"Lỗi: ID ảnh {image_index} không hợp lệ hoặc nằm ngoài phạm vi của bộ dữ liệu.")
        except Exception as e:
            print(f"Lỗi khi xử lý ảnh có ID {image_index}: {e}")

    # 4. Lưu kết quả
    if example_database:
        os.makedirs("result", exist_ok=True)
        np.save('result/uncertain_set/44imgs(full)_vector_clip.npy', np.array(example_database, dtype=object))
        print(f"\nHoàn tất! Cơ sở dữ liệu vector đã được lưu vào file 'result/uncertain_set/44imgs(full)_vector_clip.npy'")
    else:
        print("\nKhông có embedding nào được tạo. File kết quả không được lưu.")
