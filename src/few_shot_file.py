import numpy as np
from cub200_local import load_cub_2011_train_test_as_numpy
import os
from collections import defaultdict
import random



# --- Load ground truth ---
train_images, train_labels_full, train_labels_weak, test_images, test_labels_full, test_labels_weak, data_df = load_cub_2011_train_test_as_numpy()

# --- Load class names ---
weak_class_names = np.load("result/weak_class_names.npy", allow_pickle=True).tolist()
full_class_names = np.load("result/full_class_names.npy", allow_pickle=True).tolist()



# # =========================================== cho file not confident WEAK ==================================

# # --- Load file confident/not confident ---
# status_info = np.load("result/prompt_confident_or_not/all_labels_seed1.npy", allow_pickle=True)
# # Mỗi row: [id, 'Confident'/'Not Confident']
# image_ids = status_info[:, 0].astype(int)
# status_flags = status_info[:, 1]

# # --- Lọc ảnh Not Confident ---
# notconf_mask = status_flags == "Not Confident"
# notconf_ids = image_ids[notconf_mask]

# # --- Lấy ground truth labels cho những ảnh này ---
# true_labels_idx = [train_labels_weak[i] for i in notconf_ids]
# true_labels = [weak_class_names[idx] for idx in true_labels_idx]

# # --- Ghép id + true_label ---
# corrected_info = np.array(list(zip(notconf_ids, true_labels)), dtype=object)

# # --- Đảm bảo thư mục tồn tại ---
# save_dir = "result/uncertain_set"
# os.makedirs(save_dir, exist_ok=True)

# # --- Lưu file mới ---
# filename = f"{save_dir}/{len(notconf_ids)}imgs_not_confident.npy"
# np.save(filename, corrected_info)

# print(f"Đã lưu file: {filename}")


# # =========================================== cho file not confident FULL ==================================

# # --- Load file confident/not confident ---
# status_info = np.load("result/prompt_confident_or_not/all_labels_seed1.npy", allow_pickle=True)
# # Mỗi row: [id, 'Confident'/'Not Confident']
# image_ids = status_info[:, 0].astype(int)
# status_flags = status_info[:, 1]

# # --- Lọc ảnh Not Confident ---
# notconf_mask = status_flags == "Not Confident"
# notconf_ids = image_ids[notconf_mask]

# # --- Lấy nhãn ground truth ---
# true_labels_idx = [train_labels_full[i] for i in image_ids]
# true_labels = [full_class_names[idx] for idx in true_labels_idx]

# # --- Ghép id + true_label ---
# corrected_info = np.array(list(zip(notconf_ids, true_labels)), dtype=object)

# # --- Đảm bảo thư mục tồn tại ---
# save_dir = "result/uncertain_set"
# os.makedirs(save_dir, exist_ok=True)

# # --- Lưu file mới ---
# filename = f"{save_dir}/{len(notconf_ids)}imgs_not_confident(FULL).npy"
# np.save(filename, corrected_info)

# print(f"Đã lưu file: {filename}")



# # =========================================== cho file có xác xuất thấp 258 ảnh có xác suất thấp hơn 90% ghép nhãn weak đúng==================================

# # --- Load file hiện tại ---
# data = np.load("result/low_confidence_seed1.npy", allow_pickle=True)
# # mỗi row: [id, predicted_label, confidence]
# image_ids = data[:, 0].astype(int)

# # --- Lấy nhãn ground truth ---
# true_labels_idx = [train_labels_weak[i] for i in image_ids]
# true_labels = [weak_class_names[idx] for idx in true_labels_idx]


# # --- Ghép id + true_label ---
# corrected_info = np.array(list(zip(image_ids, true_labels)), dtype=object)

# # --- Lưu file mới ---
# filename = f"result/uncertain_set/{len(image_ids)}imgs_with_true_labels.npy"
# np.save(filename, corrected_info)

# print(f"Đã lưu file: {filename}")


# # =========================================== cho file có xác xuất thấp 258 ảnh có xác suất thấp hơn 90% ghép nhãn full đúng==================================

# # --- Load file hiện tại ---
# data = np.load("result/low_confidence_seed1.npy", allow_pickle=True)
# # mỗi row: [id, predicted_label, confidence]
# # print("data.shape:", data.shape)            # Kích thước dữ liệu
# # print("data[0]:", data[0])                  # Một row ví dụ

# image_ids = data[:, 0].astype(int)
# # print("image_ids.shape:", image_ids.shape)  # Số lượng ID
# # print("image_ids[:10]:", image_ids[:10])    # 10 ID đầu tiên

# # --- Lấy nhãn ground truth ---
# true_labels_idx = [train_labels_full[i] for i in image_ids]
# true_labels = [full_class_names[idx] for idx in true_labels_idx]
# # print("true_labels_idx[:10]:", true_labels_idx[:10])  # 10 nhãn chỉ số đầu tiên


# # --- Ghép id + true_label ---
# corrected_info = np.array(list(zip(image_ids, true_labels)), dtype=object)
# # print("corrected_info.shape:", corrected_info.shape)
# # print("corrected_info[:10]:\n", corrected_info[:10])  # 10 cặp id + nhãn đầu tiên

# # --- Lưu file mới ---
# filename = f"result/uncertain_set/{len(image_ids)}imgs_with_true_full_labels.npy"
# np.save(filename, corrected_info)

# print(f"Đã lưu file: {filename}")

# # =========================================== ghép mõi class 2 ảnh vào 258 ảnh có xác suất dưới 90% ==================================

# # --- Load file hiện tại (258 ảnh) ---
# data = np.load("result/low_confidence_seed1.npy", allow_pickle=True)
# image_ids = data[:, 0].astype(int)
# true_labels_idx = [train_labels_weak[i] for i in image_ids]
# true_labels = [weak_class_names[idx] for idx in true_labels_idx]
# corrected_info = np.array(list(zip(image_ids, true_labels)), dtype=object)

# # --- Lưu 258 ảnh (nếu muốn) ---
# save_dir = "result/uncertain_set"
# os.makedirs(save_dir, exist_ok=True)
# filename_258 = f"{save_dir}/{len(image_ids)}imgs_with_true_labels.npy"
# np.save(filename_258, corrected_info)
# print(f"Đã lưu file 258 ảnh với nhãn đúng: {filename_258}")

# # --- Xác định remaining_ids (5994 − 258) ---
# all_ids = np.arange(len(train_labels_weak))
# used_ids = set(image_ids)
# remaining_ids = [i for i in all_ids if i not in used_ids]

# # --- Nhóm ảnh remaining theo class ---
# class_to_ids = defaultdict(list)
# for i in remaining_ids:
#     label_idx = train_labels_weak[i]
#     class_to_ids[label_idx].append(i)

# # --- Chọn 2 ảnh ngẫu nhiên mỗi class yếu ---
# weak_class_indexes = list(range(len(weak_class_names)))  # 0~69
# selected_ids = []

# print("=== Chọn 2 ảnh/class yếu từ remaining_ids ===")
# for label_idx in weak_class_indexes:
#     ids = class_to_ids[label_idx]
#     if len(ids) >= 2:
#         chosen = random.sample(ids, 2)
#     else:
#         chosen = ids  # nếu còn <2 ảnh thì lấy hết
#     selected_ids.extend(chosen)
#     print(f"Class {label_idx} ({weak_class_names[label_idx]}): chọn {len(chosen)} ảnh {chosen}")

# # --- Lấy nhãn đúng cho 140 ảnh mới ---
# selected_labels = [weak_class_names[train_labels_weak[i]] for i in selected_ids]
# new_info = np.array(list(zip(selected_ids, selected_labels)), dtype=object)

# # --- Merge với 258 ảnh cũ ---
# final_info = np.concatenate([corrected_info, new_info], axis=0)

# # --- Lưu file 398 ảnh ---
# filename_398 = f"{save_dir}/398imgs_with_true_labels.npy"
# np.save(filename_398, final_info)
# print(f"\nĐã lưu file 398 ảnh với nhãn đúng: {filename_398}")






# # =========================================== cho file top 90-100% có confident score thấp nhất ==================================

# # --- Load predicted labels + confidence ---
# data = np.load("result/all_confidences_seed1.npy", allow_pickle=True)
# image_ids = data[:, 0].astype(int)
# pred_labels = data[:, 1]
# conf_scores = data[:, 2].astype(float)

# # --- Sắp xếp theo confidence giảm dần ---
# sorted_idx = np.argsort(conf_scores)[::-1]
# image_ids_sorted = image_ids[sorted_idx]
# conf_sorted = conf_scores[sorted_idx]

# N = len(conf_sorted)
# start = int(0.9 * N)  # top 90-100% = bottom 10% confidence
# end = N

# ids_lowest_conf = image_ids_sorted[start:end]

# # --- Lấy nhãn ground truth ---
# true_labels_idx = [train_labels_weak[i] for i in ids_lowest_conf]
# true_labels = [weak_class_names[idx] for idx in true_labels_idx]

# # --- Ghép id + true_label ---
# corrected_info = np.array(list(zip(ids_lowest_conf, true_labels)), dtype=object)

# # --- Lưu file ---
# save_dir = "result/uncertain_set"
# os.makedirs(save_dir, exist_ok=True)
# filename = f"{save_dir}/{len(ids_lowest_conf)}imgs_90to100percentile.npy"
# np.save(filename, corrected_info)

# print(f"Đã lưu file: {filename}")



# # =========================================== cho file top 95-100% có confident score thấp nhất  weak ==================================
# # --- Load predicted labels + confidence ---
# data = np.load("result/all_confidences_seed1.npy", allow_pickle=True)
# image_ids = data[:, 0].astype(int)
# pred_labels = data[:, 1]
# conf_scores = data[:, 2].astype(float)

# # --- Sắp xếp theo confidence giảm dần ---
# sorted_idx = np.argsort(conf_scores)[::-1]
# image_ids_sorted = image_ids[sorted_idx]
# conf_sorted = conf_scores[sorted_idx]

# N = len(conf_sorted)

# # --- Lấy top 95-100% (bottom 5% confidence) ---
# start = int(0.95 * N)  # từ 95%
# end = N                # đến 100%

# ids_bottom5 = image_ids_sorted[start:end]

# # --- Lấy nhãn ground truth ---
# true_labels_idx = [train_labels_weak[i] for i in ids_bottom5]
# true_labels = [weak_class_names[idx] for idx in true_labels_idx]

# # --- Ghép id + true_label ---
# corrected_info = np.array(list(zip(ids_bottom5, true_labels)), dtype=object)

# # --- Lưu file ---
# save_dir = "result/uncertain_set"
# os.makedirs(save_dir, exist_ok=True)
# filename = f"{save_dir}/{len(ids_bottom5)}imgs_95to100percentile.npy"
# np.save(filename, corrected_info)

# print(f"Đã lưu file: {filename}")




# # =========================================== cho file top 95-100% có confident score thấp nhất FULL ==================================
# # --- Load predicted labels + confidence ---
# data = np.load("result/all_confidences_seed1.npy", allow_pickle=True)
# image_ids = data[:, 0].astype(int)
# pred_labels = data[:, 1]
# conf_scores = data[:, 2].astype(float)

# # --- Sắp xếp theo confidence giảm dần ---
# sorted_idx = np.argsort(conf_scores)[::-1]
# image_ids_sorted = image_ids[sorted_idx]
# conf_sorted = conf_scores[sorted_idx]

# N = len(conf_sorted)

# # --- Lấy top 95-100% (bottom 5% confidence) ---
# start = int(0.95 * N)  # từ 95%
# end = N                # đến 100%

# ids_bottom5 = image_ids_sorted[start:end]

# # --- Lấy nhãn ground truth ---
# true_labels_idx = [train_labels_full[i] for i in image_ids]
# true_labels = [full_class_names[idx] for idx in true_labels_idx]

# # --- Ghép id + true_label ---
# corrected_info = np.array(list(zip(ids_bottom5, true_labels)), dtype=object)

# # --- Lưu file ---
# save_dir = "result/uncertain_set"
# os.makedirs(save_dir, exist_ok=True)
# filename = f"{save_dir}/{len(ids_bottom5)}imgs_95to100percentile(FULL).npy"
# np.save(filename, corrected_info)

# print(f"Đã lưu file: {filename}")


# =========================================== ghép mõi class 2 ảnh vào 300 ảnh có xác suất dưới 95-100% bottom ==================================

# # --- Load file hiện tại (300 ảnh) ---
# data = np.load("result/uncertain_set/300imgs_95to100percentile.npy", allow_pickle=True)

# image_ids = data[:, 0].astype(int)
# true_labels_idx = [train_labels_weak[i] for i in image_ids]
# true_labels = [weak_class_names[idx] for idx in true_labels_idx]
# corrected_info = np.array(list(zip(image_ids, true_labels)), dtype=object)

# # # --- Lưu 258 ảnh (nếu muốn) ---
# # save_dir = "result/uncertain_set"
# # os.makedirs(save_dir, exist_ok=True)
# # filename_258 = f"{save_dir}/{len(image_ids)}imgs_with_true_labels.npy"
# # np.save(filename_258, corrected_info)
# # print(f"Đã lưu file 258 ảnh với nhãn đúng: {filename_258}")

# # --- Xác định remaining_ids (5994 − 300) ---
# all_ids = np.arange(len(train_labels_weak))
# used_ids = set(image_ids)
# remaining_ids = [i for i in all_ids if i not in used_ids]
# print(len(remaining_ids))

# # --- Nhóm ảnh remaining theo class ---
# class_to_ids = defaultdict(list)
# for i in remaining_ids:
#     label_idx = train_labels_weak[i]
#     class_to_ids[label_idx].append(i)

# # --- Chọn 2 ảnh ngẫu nhiên mỗi class yếu ---
# weak_class_indexes = list(range(len(weak_class_names)))  # 0~69
# selected_ids = []

# print("=== Chọn 2 ảnh/class yếu từ remaining_ids ===")
# for label_idx in weak_class_indexes:
#     ids = class_to_ids[label_idx]
#     if len(ids) >= 2:
#         chosen = random.sample(ids, 2)
#     else:
#         chosen = ids  # nếu còn <2 ảnh thì lấy hết
#     selected_ids.extend(chosen)
#     print(f"Class {label_idx} ({weak_class_names[label_idx]}): chọn {len(chosen)} ảnh {chosen}")

# # --- Lấy nhãn đúng cho 140 ảnh mới ---
# selected_labels = [weak_class_names[train_labels_weak[i]] for i in selected_ids]
# new_info = np.array(list(zip(selected_ids, selected_labels)), dtype=object)

# # --- Merge với 300 ảnh cũ ---
# final_info = np.concatenate([corrected_info, new_info], axis=0)

# # --- Lưu file 440 ảnh ---
# filename_440 = f"{save_dir}/c"
# np.save(filename_440, final_info)
# print(f"\nĐã lưu file 440 ảnh với nhãn đúng: {filename_440}")



# # =========================================== cho file top 90-100% có confident score thấp nhất  WEAK ==================================
# # --- Load predicted labels + confidence ---
# data = np.load("result/all_confidences_seed1.npy", allow_pickle=True)
# image_ids = data[:, 0].astype(int)
# pred_labels = data[:, 1]
# conf_scores = data[:, 2].astype(float)

# # --- Sắp xếp theo confidence giảm dần ---
# sorted_idx = np.argsort(conf_scores)[::-1]
# image_ids_sorted = image_ids[sorted_idx]
# conf_sorted = conf_scores[sorted_idx]

# N = len(conf_sorted)

# # --- Lấy top 90-100% (bottom 10% confidence) ---
# start = int(0.90 * N)  # từ 90%
# end = N                # đến 100%

# ids_bottom5 = image_ids_sorted[start:end]

# # --- Lấy nhãn ground truth ---
# true_labels_idx = [train_labels_weak[i] for i in ids_bottom5]
# true_labels = [weak_class_names[idx] for idx in true_labels_idx]

# # --- Ghép id + true_label ---
# corrected_info = np.array(list(zip(ids_bottom5, true_labels)), dtype=object)

# # --- Lưu file ---
# save_dir = "result/uncertain_set"
# os.makedirs(save_dir, exist_ok=True)
# filename = f"{save_dir}/{len(ids_bottom5)}imgs_95to100percentile.npy"
# np.save(filename, corrected_info)

# print(f"Đã lưu file: {filename}")


# =========================================== cho file top 90-100% có confident score thấp nhất  FULL ==================================
# # --- Load predicted labels + confidence ---
# data = np.load("result/all_confidences_seed1.npy", allow_pickle=True)
# image_ids = data[:, 0].astype(int)
# pred_labels = data[:, 1]
# conf_scores = data[:, 2].astype(float)

# # --- Sắp xếp theo confidence giảm dần ---
# sorted_idx = np.argsort(conf_scores)[::-1]
# image_ids_sorted = image_ids[sorted_idx]
# conf_sorted = conf_scores[sorted_idx]

# N = len(conf_sorted)

# # --- Lấy top 90-100% (bottom 10% confidence) ---
# start = int(0.90 * N)  # từ 90%
# end = N                # đến 100%

# ids_bottom5 = image_ids_sorted[start:end]

# # --- Lấy nhãn ground truth ---
# true_labels_idx = [train_labels_full[i] for i in image_ids]
# true_labels = [full_class_names[idx] for idx in true_labels_idx]

# # --- Ghép id + true_label ---
# corrected_info = np.array(list(zip(ids_bottom5, true_labels)), dtype=object)

# # --- Lưu file ---
# save_dir = "result/uncertain_set"
# os.makedirs(save_dir, exist_ok=True)
# filename = f"{save_dir}/{len(ids_bottom5)}imgs_95to100percentile(FULL).npy"
# np.save(filename, corrected_info)

# print("corrected_info[:10]:\n", corrected_info[:10])  # 10 cặp id + nhãn đầu tiên
# print(f"Đã lưu file: {filename}")




# =========================================== cho file 44 ảnh  FULL ==================================

# --- Load predicted labels + confidence ---
data = np.load("result/uncertain_set/44imgs.npy", allow_pickle=True)
image_ids = data[:, 0].astype(int)

# --- Lấy nhãn ground truth ---
true_labels_idx = [train_labels_full[i] for i in image_ids]
true_labels = [full_class_names[idx] for idx in true_labels_idx]

# --- Ghép id + true_label ---
corrected_info = np.array(list(zip(image_ids, true_labels)), dtype=object)

# --- Lưu file ---
save_dir = "result/uncertain_set"
os.makedirs(save_dir, exist_ok=True)
filename = f"{save_dir}/{len(image_ids)}imgs(FULL).npy"
np.save(filename, corrected_info)

print("corrected_info[:10]:\n", corrected_info[:10])  # 10 cặp id + nhãn đầu tiên
print(f"Đã lưu file: {filename}")