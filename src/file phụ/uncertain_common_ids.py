import numpy as np
import os

os.makedirs("result/uncertain_set", exist_ok=True)

# ===================== 1. Sắp xếp lại file npy log_prob để theo thứ tự từ bé tới lớn  ===================== 
# --- Load file gốc ---
data = np.load("result/all_confidences_seed1.npy", allow_pickle=True)

# --- Sắp xếp theo cột thứ 3 (probability) ---
sorted_data = data[data[:, 2].astype(float).argsort()]

# --- Save
np.save("result/uncertain_set/prop_small_to_big.npy", sorted_data)
# print("Đã lưu file sorted thành result/uncertain_set/prop_small_to_big")


# =================== 3.Lấy các output khác nhau từ 3 seeds ===============================
# --- Load labels từ 3 file ---
labels1 = np.load("result/3_seeds_output/weak_labels_seed1.npy", allow_pickle=True)
labels2 = np.load("result/3_seeds_output/weak_labels_seed2.npy", allow_pickle=True)
labels3 = np.load("result/3_seeds_output/weak_labels_seed3.npy", allow_pickle=True)

# --- Đảm bảo số lượng ảnh giống nhau ---
assert len(labels1) == len(labels2) == len(labels3), "Số lượng label không khớp!"

# --- Tìm những id có kết quả khác nhau ---
diff_ids = []
diff_outputs = []

for idx in range(len(labels1)):
    if not (labels1[idx] == labels2[idx] == labels3[idx]):
        diff_ids.append(idx)
        diff_outputs.append((labels1[idx], labels2[idx], labels3[idx]))

# --- Lưu kết quả: (id, (label_seed1, label_seed2, label_seed3)) ---
results = [(i, outs) for i, outs in zip(diff_ids, diff_outputs)]
np.save("result/uncertain_set/3seed_conflict.npy", np.array(results, dtype=object))


# print(f"Đã lưu {len(results)} ảnh có label khác nhau vào uncertain_sets/seed_conflict.npy")


# ============  Main : Xét tập chung giữa 3 file output ====================

# --- Load dữ liệu ---
data1 = np.load("result/uncertain_set/prop_small_to_big.npy", allow_pickle=True)
# print(type(data1))
# print(data1.shape)
# print(data1[:5])  # in 5 phần tử đầu

# data2 = np.load("result/low_confidence_seed1.npy", allow_pickle=True)
data2 = np.load("result/uncertain_set/not_confident_ids_seed1.npy", allow_pickle=True)
# print(type(data2))
# print(data2.shape)
# print(data2[:5])  # in 5 phần tử đầu

data3 = np.load("result/uncertain_set/3seed_conflict.npy", allow_pickle=True)
# # print(type(data3))
# # print(data3.shape)
# # print(data3[:5])  # in 5 phần tử đầu

# --- Hàm lấy id từ dữ liệu ---
def extract_ids(data):
    """
    Lấy id từ npy với 3 dạng:
    1. 2D array (n,3) : [id, label, prob]
    2. 1D array (n,) : chỉ chứa id
    3. 2D array (n,2) : [id, (label1, label2, label3)]
    """
    if isinstance(data, np.ndarray):
        if data.ndim == 2:
            return set(data[:, 0])
        elif data.ndim == 1:
            return set(data)  # 1D array chỉ id
    raise ValueError("Không rõ cấu trúc dữ liệu trong npy")


# --- Lấy id từ mỗi tập ---
ids1 = extract_ids(data1)
ids2 = extract_ids(data2)
ids3 = extract_ids(data3)

# --- Tìm giao 3 tập id ---
common_ids = ids1 & ids2 & ids3
print(f"Số lượng id chung: {len(common_ids)}")

# --- Lọc lại dữ liệu theo id chung ---
subset = [item for item in data1 if (item['id'] if isinstance(item, dict) else item[0]) in common_ids]

# Lưu lại để dùng sau
np.save("result/uncertain_set/common_subset.npy", subset)
print("Đã lưu tập con chung vào result/uncertain_set/common_subset.npy")
