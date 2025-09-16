import torch
import numpy as np
from PIL import Image
from cub200_local import load_cub_2011_train_test_as_numpy
import json
import sys
import time
import os
import glob
from tqdm import tqdm
import math
from io import BytesIO
from google import genai
from datetime import datetime
from transformers import CLIPProcessor, CLIPModel
from sklearn.metrics.pairwise import cosine_similarity


# ==================== CONFIGURATION ====================
CONFIG = {
    "SEEDS": [1],
    "BATCH_SIZE": 100,
    "CONFIDENCE_THRESHOLD": 0.85,
    "MAX_RETRIES": 5,
    "API_SLEEP_SECONDS": 1,
    "RETRY_SLEEP_SECONDS": 10,
    "BASE_RESULT_DIR": "result",
    "FULL_BATCHES_DIR": "258full_batches_output_after_few_shot(full)",
    "MODEL_NAME": "gemini-2.0-flash"
}

os.makedirs(f"result/258full_batches_output_after_few_shot(full)", exist_ok=True)

# === Logging
class Logger(object):
    def __init__(self, filename="result/258full_batches_output_after_few_shot(full)/log"):
        self.terminal = sys.stdout
        self.log = open(filename, "a", encoding="utf-8")

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)

    def flush(self):
        self.terminal.flush()
        self.log.flush()
        
os.makedirs("result", exist_ok=True)
sys.stdout = Logger("result/258full_batches_output_after_few_shot(full)/log")

print(f"Run started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print("Classify with 258imgs fewshot, similarity threshold=0.95, top k = 3 ")

# ============================ hàm tạo embedding CLIP cho ảnh mới ===============================
def get_clip_embedding(image_data_numpy, model, processor, device):
    image = Image.fromarray(image_data_numpy)
    inputs = processor(images=image, return_tensors="pt").to(device)
    with torch.no_grad():
        embedding = model.get_image_features(**inputs)
        embedding = embedding / embedding.norm(p=2, dim=-1, keepdim=True)  # normalize
    return embedding.cpu().numpy().squeeze()

# ==================== Hàm phân loại ảnh ====================

def classify_image_combined(client, train_images, image_array, example_database, all_example_embeddings,
                                  clip_model, clip_processor, device, seed, image_id, valid_labels,
                                  top_k=3, max_retries=5, similarity_threshold=0.95):
    """
    Phân loại ảnh bằng cách:
    - Tính embedding CLIP của ảnh cần phân loại
    - Nếu có ví dụ nào trong 44 ảnh mẫu có similarity >= similarity_threshold:
        → lấy tối đa top_k ví dụ gần nhất (few-shot)
    - Nếu không có ví dụ nào đủ gần:
        → zero-shot (chỉ gửi ảnh cần phân loại cho Gemini)
    - Trả về dict {image_id, seed, label} và response_raw
    """

    # --- Step 1: CLIP embedding ---
    target_embedding = get_clip_embedding(image_array, clip_model, clip_processor, device)
    similarities = cosine_similarity([target_embedding], all_example_embeddings)[0]

    # Sắp xếp các ví dụ theo similarity giảm dần
    sorted_indices = np.argsort(similarities)[::-1]

    # Lọc theo ngưỡng
    filtered_indices = [idx for idx in sorted_indices if similarities[idx] >= similarity_threshold]

    if filtered_indices:
        # Dùng few-shot (ví dụ đủ gần)
        top_indices = filtered_indices[:top_k]
        print(f"[Image {image_id}] Using {len(top_indices)} few-shot examples "
            f"(similarities: {[round(similarities[idx], 3) for idx in top_indices]})")
    else:
        # Không có ví dụ nào đủ gần → zero-shot
        top_indices = []

    # --- Step 2: Chuẩn bị few-shot examples (nếu có) ---
    few_shot_examples = []
    for idx in top_indices:
        ex = example_database[idx]
        ex_img_array = train_images[ex['id']]
        if ex_img_array.dtype != np.uint8:
            ex_img_array = (ex_img_array * 255).clip(0, 255).astype(np.uint8)
        im = Image.fromarray(ex_img_array)
        buf = BytesIO()
        im.save(buf, format="JPEG")
        few_shot_examples.append({
            "image_bytes": buf.getvalue(),
            "label": ex['label']
        })

    # --- Step 3: Ảnh cần phân loại ---
    if image_array.dtype != np.uint8:
        image_array = (image_array * 255).clip(0, 255).astype(np.uint8)
    im = Image.fromarray(image_array)
    im.thumbnail([1024, 1024], Image.Resampling.LANCZOS)
    buf = BytesIO()
    im.save(buf, format="JPEG")
    image_bytes = buf.getvalue()

    # --- Step 4: Tạo contents cho API ---
    contents = []
    for ex in few_shot_examples:
        contents.append(genai.types.Part.from_bytes(data=ex["image_bytes"], mime_type="image/jpeg"))
        contents.append(f"This image belongs to class: {ex['label']}")

    # Ảnh cần phân loại
    contents.append(genai.types.Part.from_bytes(data=image_bytes, mime_type="image/jpeg"))

    # Prompt
    class_list_str = " / ".join(valid_labels)
    prompt = f"Classify the image into one of the following {len(valid_labels)} classes:\n({class_list_str})\nOutput only the class name."
    contents.append(prompt)

    # --- Step 5: Gọi API với retry ---
    attempt = 0
    while attempt < max_retries:
        try:
            response = client.models.generate_content(
                model="gemini-2.0-flash",
                contents=contents,
                config=genai.types.GenerateContentConfig(temperature=0.0, seed=seed)
            )
            label = response.text.strip() if response and hasattr(response, "text") else None

            if label and any(label.lower() == v.lower() for v in valid_labels):
                return {"image_id": image_id, "seed": seed, "label": label}, response
            elif label:
                return {"image_id": image_id, "seed": seed, "label": "Unknown"}, response
            else:
                return {"image_id": image_id, "seed": seed, "label": "Empty_Response"}, response

        except Exception as e:
            attempt += 1
            print(f"[Seed {seed}] Image {image_id} - Attempt {attempt}/{max_retries} error: {e}")
            wait_time = 60 if "quota" in str(e).lower() else min(5 * attempt, 60)
            time.sleep(wait_time)

    # Nếu retry hết vẫn lỗi
    return {"image_id": image_id, "seed": seed, "label": "API_Overloaded"}, None




# ==================== Hàm gộp batch npy ====================
def merge_seed_batches_to_npy(seed_id, expected_batches=None, expected_images=None):
    all_labels = []
    batch_files = sorted(
        [
            f for f in glob.glob(f"result/258full_batches_output_after_few_shot(full)/258full_batches_output_after_few_shot(full)_seed{seed_id}/seed{seed_id}_batch*.npy")
            if not f.endswith(".tmp.npy")
        ],
        key=lambda x: int(os.path.basename(x).split("_batch")[1].split(".npy")[0])
    )

    print(f"[Seed {seed_id}] Found {len(batch_files)} batch files")
    if expected_batches is not None and len(batch_files) != expected_batches:
        print(f"Warning: Expected {expected_batches} batches but found {len(batch_files)}.")

    for f in batch_files:
        labels = np.load(f, allow_pickle=True).tolist()
        all_labels.extend(labels)

    if expected_images is not None and len(all_labels) != expected_images:
        print(f"Warning: Merged label count = {len(all_labels)}, but expected {expected_images}.")

    os.makedirs("result", exist_ok=True)
    merged_file_npy = f"result/258full_labels_after_few_shot(full)_seed{seed_id}.npy"
    np.save(merged_file_npy, np.array(all_labels, dtype=object))

    print(f"[Seed {seed_id}] Saved merged .npy file → {merged_file_npy}")
    return all_labels

# ==================== Xử lý chính ====================
def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    client = genai.Client(api_key="AIzaSyApPU-nWrdgytCzAHgh1m-XPK1cf0cDJGk") 

    train_images, train_labels_full, train_labels_weak, test_images, test_labels_full, test_labels_weak, data_df = load_cub_2011_train_test_as_numpy()

    clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device)
    clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

    # === Load database vector của 258 ảnh ví dụ ===
    example_database = np.load("result/uncertain_set/258imgs(full)_vector_clip.npy", allow_pickle=True).tolist()
    all_example_embeddings = np.array([ex['embedding'] for ex in example_database])
    support_ids = [ex['id'] for ex in example_database]



    # weak_class_names = data_df.drop_duplicates('suffix')['suffix'].tolist()
    full_class_names = data_df.drop_duplicates('class')['class'].tolist()
    
    class_list_str = " / ".join(full_class_names)
    # prompt = f"Classify the image into one of the following {len(full_class_names)} classes:\n({class_list_str})\nOutput only the class name."

    batch_size = CONFIG["BATCH_SIZE"]
    # num_batches = 1
    num_batches = (len(train_images) + batch_size - 1) // batch_size


    for seed_id in CONFIG["SEEDS"]:
        os.makedirs(f"result/258full_batches_output_after_few_shot(full)/258full_batches_output_after_few_shot(full)_seed{seed_id}", exist_ok=True)
        # os.makedirs(f"result/258logprobs_output/seed{seed_id}", exist_ok=True)
        
        accepted_count_per_seed = 0
        none_cfd_score = 0
        high_confidence_data = []
        low_confidence_data = []
        all_confidence_data = []
        all_labels = []

        print(f"\n=== Processing all batches for seed {seed_id} ===")

        for batch_idx in range(num_batches):
        # Chuẩn bị thư mục batch và đường dẫn lưu
            batch_dir = os.path.join(CONFIG["BASE_RESULT_DIR"], CONFIG["FULL_BATCHES_DIR"], f"258full_batches_output_after_few_shot(full)_seed{seed_id}")
            os.makedirs(batch_dir, exist_ok=True)

            batch_file_path_npy = os.path.join(batch_dir, f"seed{seed_id}_batch{batch_idx+1}.npy")
            batch_file_path_json = os.path.join(CONFIG["BASE_RESULT_DIR"], "logprobs_output", f"seed{seed_id}", f"batch{batch_idx+1}.json")
            os.makedirs(os.path.dirname(batch_file_path_json), exist_ok=True)

            if os.path.exists(batch_file_path_npy):
                print(f"Seed {seed_id} batch {batch_idx+1} finished, skipping...")
                labels_from_file = np.load(batch_file_path_npy, allow_pickle=True).tolist()
                all_labels.extend(labels_from_file)
                continue

            start = batch_idx * batch_size
            end = min((batch_idx + 1) * batch_size, len(train_images))
            print(f"Seed {seed_id} batch {batch_idx+1}/{num_batches} (images from {start} to {end - 1})")

            batch_labels_for_npy = []
            batch_results_for_json = []

            for i in tqdm(range(start, end), desc=f"Seed {seed_id} batch {batch_idx+1}"):
            # for i in tqdm(range(100), desc=f"Seed {seed_id} batch {batch_idx+1}"):
            
                im_array = train_images[i]

                response, response_raw = classify_image_combined(
                    client, 
                    train_images,
                    im_array,
                    example_database,
                    all_example_embeddings,
                    clip_model,
                    clip_processor,
                    device,
                    seed=seed_id,
                    image_id=i,
                    valid_labels=full_class_names,
                    top_k=3,
                    max_retries=CONFIG["MAX_RETRIES"]
                )



                if response["label"] == "API_Overloaded":
                    label_to_save = "API_Overloaded"
                else:
                    label_to_save = response["label"]

                # Lưu nhãn
                batch_labels_for_npy.append([i, label_to_save])
                all_labels.append([i, label_to_save])

                # JSON chỉ cần nhãn
                pred_result = {
                    "image_id": int(i),
                    "seed": seed_id,
                    "final_label": label_to_save,
                }
                batch_results_for_json.append(pred_result)

                time.sleep(CONFIG["API_SLEEP_SECONDS"])

            # Save batch
            print(f"Saving batch to: {batch_file_path_npy}")
            np.save(batch_file_path_npy, np.array(batch_labels_for_npy, dtype=object))
            with open(batch_file_path_json, "w", encoding="utf-8") as f:
                json.dump(batch_results_for_json, f, ensure_ascii=False, indent=2)
                
        # === Save final aggregated results for this seed ===
        print("\nMerging all batch files for final output...")
        merge_seed_batches_to_npy(
            seed_id=seed_id,
            expected_batches=num_batches,
            expected_images=len(train_images)
        )
        # merge_seed_batches_to_npy(
        #     seed_id=seed_id,
        #     expected_batches=1,
        #     expected_images=100
        # )


    print("\nDone")


if __name__ == "__main__":
    main()
