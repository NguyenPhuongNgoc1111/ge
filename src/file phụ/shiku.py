import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from cub200_local import load_cub_2011_train_test_as_numpy


# --- Load ---
weak_class_names = np.load("result/weak_class_names.npy", allow_pickle=True).tolist()
predicted_weak_labels = np.load("result/all_confidences_seed1.npy", allow_pickle=True)

# Ground truth
_, _, train_labels_weak, _, test_labels_full, test_labels_weak, _ = load_cub_2011_train_test_as_numpy()
true_labels = train_labels_weak  # (5994,)

# --- Map class text -> index ---
class_to_idx = {cls: i for i, cls in enumerate(weak_class_names)}

pred_ids = predicted_weak_labels[:, 0].astype(int)
pred_classes = predicted_weak_labels[:, 1]
pred_conf = predicted_weak_labels[:, 2].astype(float)

pred_labels = []
for c in pred_classes:
    if c in class_to_idx:
        pred_labels.append(class_to_idx[c])
    else:
        # Nếu nhãn không nằm trong weak_class_names -> gán nhãn -1 (sai)
        pred_labels.append(-1)

pred_labels = np.array(pred_labels)


# --- So sánh đúng sai ---
correct = (pred_labels == true_labels).astype(int)


# --- Sắp xếp theo confidence ---
sorted_idx = np.argsort(pred_conf)[::-1]  # từ cao -> thấp

pred_ids_sorted = pred_ids[sorted_idx]
pred_labels_sorted = pred_labels[sorted_idx]
true_labels_sorted = true_labels[sorted_idx]
conf_sorted = pred_conf[sorted_idx]
correct_sorted = correct[sorted_idx]

# --- Chia nhóm percentile ---
n_bins = 10
N = len(conf_sorted)
bin_size = N // n_bins
labels = []

rows = []

for i in range(n_bins):
    start = i * bin_size
    end = (i+1) * bin_size if i < n_bins - 1 else N
    group_ids = pred_ids_sorted[start:end]
    group_preds = pred_labels_sorted[start:end]
    group_trues = true_labels_sorted[start:end]
    group_confs = conf_sorted[start:end]
    group_correct = correct_sorted[start:end]

    percentile_label = f"{i*10}-{(i+1)*10}%"
    
    for j in range(len(group_ids)):
        rows.append({
            "Image_id": int(group_ids[j]),
            "True_label": weak_class_names[group_trues[j]],
            "Pred_label": weak_class_names[group_preds[j]],
            "Confidence": float(group_confs[j]),
            "Correct": int(group_correct[j]),
            "Percentile_bin": percentile_label
        })

# --- Xuất CSV ---
df = pd.DataFrame(rows)
df.to_csv("confidence_accuracy_detailed.csv", index=False, encoding="utf-8-sig")

# --- Tính accuracy từng nhóm percentile ---
accuracies = []
labels_plot = []

for i in range(n_bins):
    start = i * bin_size
    end = (i+1) * bin_size if i < n_bins - 1 else N
    group_correct = correct_sorted[start:end]
    acc = group_correct.mean() * 100  # %
    accuracies.append(acc)
    labels_plot.append(f"{i*10}-{(i+1)*10}%")

x = np.arange(len(labels_plot))  # 0,1,2,...,9
plt.figure(figsize=(10,6))
plt.plot(x, accuracies, marker='o', linestyle='-', color='red')
plt.xticks(x, labels_plot)  # gán nhãn x bằng percentile
plt.xlabel("Top confidence percentile")
plt.ylabel("Accuracy (%)")
plt.title("Accuracy by Top Confidence")
plt.ylim(0, 100)
plt.grid(True)
plt.show()

