import torch
import numpy as np
from PIL import Image
from transformers import CLIPProcessor, CLIPModel
from sklearn.metrics.pairwise import cosine_similarity
import matplotlib.pyplot as plt
from cub200_local import load_cub_2011_train_test_as_numpy

# ===== Hàm embedding CLIP =====
def get_clip_embedding(image_array, model, processor, device):
    if image_array.dtype != np.uint8:
        image_array = (image_array * 255).clip(0, 255).astype(np.uint8)
    image = Image.fromarray(image_array)
    inputs = processor(images=image, return_tensors="pt").to(device)
    with torch.no_grad():
        embedding = model.get_image_features(**inputs)
        embedding = embedding / embedding.norm(p=2, dim=-1, keepdim=True)
    return embedding.cpu().numpy().squeeze()

# ===== Main =====
def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device)
    processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

    # Load dataset
    train_images, train_labels_full, _, _, _, _, data_df = load_cub_2011_train_test_as_numpy()

    # Chọn ảnh target để kiểm tra
    target_id = 0  # đổi thử số ID khác nếu muốn
    target_img = train_images[target_id]
    target_label = data_df.iloc[target_id]["suffix"]

    print(f"Target ID = {target_id}, Label = {target_label}")

    # Tính embedding cho toàn bộ train set
    print("Đang tính toàn bộ embedding, có thể mất vài phút...")
    all_embeddings = []
    for i, img in enumerate(train_images):
        emb = get_clip_embedding(img, model, processor, device)
        all_embeddings.append(emb)
    all_embeddings = np.array(all_embeddings)

    # Tính embedding cho target
    target_emb = get_clip_embedding(target_img, model, processor, device)

    # Tính cosine similarity
    sims = cosine_similarity([target_emb], all_embeddings)[0]
    top_indices = np.argsort(sims)[-6:][::-1]  # lấy top 6 (gồm cả chính nó)

    # Hiển thị kết quả
    fig, axes = plt.subplots(1, 6, figsize=(15, 5))
    axes[0].imshow(target_img)
    axes[0].set_title(f"Target\n{target_label}")
    axes[0].axis("off")

    for j, idx in enumerate(top_indices[1:], start=1):  # bỏ index 0 chính nó
        axes[j].imshow(train_images[idx])
        axes[j].set_title(f"{data_df.iloc[idx]['suffix']}\n{round(sims[idx],2)}")
        axes[j].axis("off")

    plt.show()


if __name__ == "__main__":
    main()
