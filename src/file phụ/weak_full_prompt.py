from google import genai
import torch
import numpy as np
from PIL import Image
from cub200_local import load_cub_2011_train_test_as_numpy
from tqdm import tqdm
from io import BytesIO
import time
import os
import glob
import sys
import json
from datetime import datetime

# # === Logging
# class Logger(object):
#     def __init__(self, filename="result/log"):
#         self.terminal = sys.stdout
#         self.log = open(filename, "a", encoding="utf-8")

#     def write(self, message):
#         self.terminal.write(message)
#         self.log.write(message)

#     def flush(self):
#         self.terminal.flush()
#         self.log.flush()

# sys.stdout = Logger("result/log")
# print(f"Run started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

# === Hàm classify 1 ảnh với 1 seed có retry ===
def classify_single_seed(client, image_bytes, seed, image_id, 
                         weak_class_names, full_class_names, max_retries=5):
    attempt = 0
    while attempt < max_retries:
        try:
            # ==== Step 1: Đoán Weak ====
            prompt_weak = f"""
                            Classify the image into one of the following {len(weak_class_names)} weak classes:
                            ({ " / ".join(weak_class_names) })

                            Output only the class name (no explanation).
                            """
            resp_weak = client.models.generate_content(
                model="gemini-2.0-flash",
                contents=[
                    genai.types.Part.from_bytes(data=image_bytes, mime_type="image/jpeg"),
                    prompt_weak
                ],
                config=genai.types.GenerateContentConfig(
                    temperature=0.0,
                    seed=seed
                ),
            )
            weak_label = resp_weak.text.strip() if resp_weak and hasattr(resp_weak, "text") else "Unknown"

            # ==== Step 2: Đoán Full dựa trên Weak ====
            prompt_full = f"""
                            Given that the weak class is "{weak_label}", classify the image into one of the following {len(full_class_names)} full classes:
                            ({ " / ".join(full_class_names) })

                            Output only the class name (no explanation).
                            """
            resp_full = client.models.generate_content(
                model="gemini-2.0-flash",
                contents=[
                    genai.types.Part.from_bytes(data=image_bytes, mime_type="image/jpeg"),
                    prompt_full
                ],
                config=genai.types.GenerateContentConfig(
                    temperature=0.0,
                    seed=seed
                ),
            )
            full_label = resp_full.text.strip() if resp_full and hasattr(resp_full, "text") else "Unknown"

            return {"weak": weak_label, "full": full_label}

        except Exception as e:
            attempt += 1
            err_msg = str(e)
            print(f"[Seed {seed}] Image {image_id} - Attempt {attempt}/{max_retries} error: {err_msg}")

            # backoff retry
            if "quota" in err_msg.lower():
                wait_time = 60
            elif any(code in err_msg for code in ["502", "503"]) or "bad gateway" in err_msg.lower():
                wait_time = min(5 * attempt, 60)
            else:
                wait_time = 10

            print(f"Retrying in {wait_time}s...\n")
            time.sleep(wait_time)

    return {"weak": "API_Overloaded", "full": "API_Overloaded"}



# === Hàm merge batch-level và lưu full/weak riêng ===
def merge_seed_batches_to_npy(seed_id, outdir, expected_batches=None, expected_images=None):
    all_labels = []
    seed_folder = os.path.join(outdir, f"seed{seed_id}")
    batch_files = sorted(
        [
            f for f in glob.glob(os.path.join(seed_folder, f"seed{seed_id}_batch*.npy"))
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
        print(f"Warning: Merged labels count = {len(all_labels)}, but expected {expected_images}.")

    # Tách riêng full và weak
    full_labels = [x["full"] for x in all_labels]
    weak_labels = [x["weak"] for x in all_labels]

    # Lưu vào folder outdir
    merged_file_full = os.path.join(outdir, f"full_labels_seed{seed_id}.npy")
    merged_file_weak = os.path.join(outdir, f"weak_labels_seed{seed_id}.npy")
    np.save(merged_file_full, np.array(full_labels, dtype=object))
    np.save(merged_file_weak, np.array(weak_labels, dtype=object))

    print(f"[Seed {seed_id}] Saved full labels → {merged_file_full}")
    print(f"[Seed {seed_id}] Saved weak labels → {merged_file_weak}")

    return all_labels


# === Main processing ===
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    client = genai.Client(api_key="AIzaSyAen7f8Adl3k2J0bFE67OYf82UC_p8NMHo")

    # Load data
    train_images, train_labels_full, train_labels_weak, test_images, test_labels_full, test_labels_weak, data_df = load_cub_2011_train_test_as_numpy()

    weak_class_names = data_df.drop_duplicates('suffix')['suffix'].tolist()
    full_class_names = data_df.drop_duplicates('class')['class'].tolist()


    batch_size = 100
    num_batches = (len(train_images) + batch_size - 1) // batch_size

    # Folder chính
    outdir = "result/full_weak_output"
    os.makedirs(outdir, exist_ok=True)

    # Tạo folder riêng cho từng seed để lưu batch
    for seed_id in [1]:
        seed_folder = os.path.join(outdir, f"seed{seed_id}")
        os.makedirs(seed_folder, exist_ok=True)

    # Chạy từng seed
    for seed_id in [1]:
        print(f"\n=== Processing all batches for seed {seed_id} ===")
        seed_folder = os.path.join(outdir, f"seed{seed_id}")

        for batch_idx in range(num_batches):
            batch_file_path = os.path.join(seed_folder, f"seed{seed_id}_batch{batch_idx+1}.npy")

            if os.path.exists(batch_file_path):
                print(f"Seed {seed_id} batch {batch_idx+1} already done, skipping...")
                continue

            start = batch_idx * batch_size
            end = min((batch_idx + 1) * batch_size, len(train_images))
            print(f"Seed {seed_id} batch {batch_idx+1}/{num_batches} (images {start} to {end - 1})")

            predicted_labels = []

            for i in tqdm(range(start, end), desc=f"Seed {seed_id} batch {batch_idx+1}"):
                im_array = train_images[i]
                if im_array.dtype != np.uint8:
                    im_array = (im_array * 255).clip(0, 255).astype(np.uint8)

                im = Image.fromarray(im_array)
                im.thumbnail([1024, 1024], Image.Resampling.LANCZOS)
                buffered = BytesIO()
                im.save(buffered, format="JPEG")
                image_bytes = buffered.getvalue()

                pred = classify_single_seed(
                    client, image_bytes, seed=seed_id, image_id=i,
                    weak_class_names=weak_class_names, full_class_names=full_class_names
                )

                predicted_labels.append(pred)

                if pred["full"] == "API_Overloaded" or pred["weak"] == "API_Overloaded":
                    print(f"Seed {seed_id} - Image {i}: API overloaded, need retry.")

                np.save(batch_file_path + ".tmp.npy", np.array(predicted_labels, dtype=object))
                time.sleep(2)

            np.save(batch_file_path, np.array(predicted_labels, dtype=object))
            print(f"Saved seed{seed_id} batch{batch_idx+1}")

    # Merge batch-level và lưu full/weak cho từng seed
    for seed_id in [1]:
        merge_seed_batches_to_npy(seed_id, outdir)


if __name__ == "__main__":
    main()
