import torch
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from transformers import CLIPProcessor, CLIPModel
from sklearn.metrics.pairwise import cosine_similarity

# --- Load CLIP model ---
device = "cuda" if torch.cuda.is_available() else "cpu"
clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device)
clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

# --- Hàm tính embedding ---
def get_clip_embedding(image_data_numpy, model, processor, device):
    image = Image.fromarray(image_data_numpy)
    inputs = processor(images=image, return_tensors="pt").to(device)
    with torch.no_grad():
        embedding = model.get_image_features(**inputs)
    return embedding.cpu().numpy().squeeze()

# --- Load dữ liệu của bạn ---
from cub200_local import load_cub_2011_train_test_as_numpy
train_images, _, _, _, _, _, data_df = load_cub_2011_train_test_as_numpy()

# Load 44 vectors
example_database = np.load("result/uncertain_set/44imgs_vector_clip.npy", allow_pickle=True).tolist()
all_example_embeddings = np.array([ex['embedding'] for ex in example_database])

# --- Hàm hiển thị few-shot ---
def show_few_shot_top_k(image_id, top_k=5):
    target_embedding = get_clip_embedding(train_images[image_id], clip_model, clip_processor, device)
    similarities = cosine_similarity([target_embedding], all_example_embeddings)[0]
    top_indices = np.argsort(similarities)[-top_k:][::-1]

    plt.figure(figsize=(12, 3))
    # ảnh target
    plt.subplot(1, top_k+1, 1)
    plt.imshow(train_images[image_id])
    plt.title(f"Target {image_id}")
    plt.axis("off")

    # ảnh few-shot
    for i, idx in enumerate(top_indices):
        ex = example_database[idx]
        plt.subplot(1, top_k+1, i+2)
        plt.imshow(train_images[ex['id']])
        plt.title(f"{ex['label']}\n{similarities[idx]:.2f}")
        plt.axis("off")

    plt.show()

# --- Test ---
show_few_shot_top_k(0, top_k=5)
