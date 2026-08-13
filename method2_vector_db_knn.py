"""
PHƯƠNG PHÁP 2 - SPAM CLASSIFICATION với SENTENCE EMBEDDINGS + FAISS + KNN
Pipeline: Training Messages -> Sentence Embeddings (E5) -> FAISS Vector Database
          -> Similarity Search -> Top-K Neighbors -> Majority Vote -> SPAM / HAM

Lưu ý phương pháp luận (đánh giá đáng tin cậy):
- Group-split theo message chuẩn hóa: message trùng nằm trọn trong 1 split.
- FAISS index CHỈ chứa các training message DUY NHẤT (dedup) để một câu
  không bị tính thành nhiều phiếu giống hệt nhau.
- Chọn k bằng tập VALIDATION tách từ train; test chỉ được đánh giá 1 lần
  với k đã chọn.
- Embedding dùng để đánh giá được sinh với prefix "query:" giống hệt
  đường inference thực tế của người dùng.
"""

import sys
import os
import json
import hashlib
import importlib.metadata as md
from datetime import datetime

# Fix encoding console Windows khi in tiếng Việt
if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf8"):
    sys.stdout.reconfigure(encoding="utf-8")

import pandas as pd
import numpy as np
import torch
import torch.nn.functional as F
import faiss

from transformers import AutoTokenizer, AutoModel
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tqdm import tqdm

# ---- III.2. LOAD DATASET ----
DATASET_PATH = "data/2cls_spam_text_cls.csv"

df = pd.read_csv(DATASET_PATH)
messages = df["Message"].values.tolist()
labels = df["Category"].values.tolist()

print("=" * 60)
print("PHƯƠNG PHÁP 2: SENTENCE EMBEDDINGS + FAISS + KNN")
print("=" * 60)
print(f"Số message: {len(messages)}")

# ---- III.3. SENTENCE EMBEDDING MODEL (E5) ----
MODEL_NAME = "intfloat/multilingual-e5-base"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModel.from_pretrained(MODEL_NAME)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)
print(f"Device: {device}")

model = model.to(device)
model.eval()

# Revision chính xác của model trên HuggingFace (để tái lập lại)
try:
    MODEL_REVISION = getattr(model.config, "_commit_hash", None) \
        or getattr(tokenizer, "_commit_hash", None) or "unknown"
except Exception:
    MODEL_REVISION = "unknown"
print(f"Model revision: {MODEL_REVISION}")


# ---- III.4. AVERAGE POOLING ----
def average_pool(last_hidden_states, attention_mask):
    """
    Average pooling có trọng số theo attention_mask:
    không tính padding token khi lấy trung bình.
    """
    last_hidden = last_hidden_states.masked_fill(
        ~attention_mask[..., None].bool(), 0.0
    )
    return last_hidden.sum(dim=1) / attention_mask.sum(dim=1)[..., None]


# ---- III.5. GENERATE EMBEDDINGS ----
def get_embeddings(
    texts,
    model,
    tokenizer,
    device,
    batch_size=32,
    prefix="passage:"
):
    """
    Sinh embedding cho danh sách text theo batch.
    prefix mặc định "passage:" dùng cho text đưa vào database;
    "query:" dùng cho câu truy vấn (đường inference thực tế).
    Sau average pooling thì L2 normalize.
    Trả về NumPy matrix chứa embeddings.
    """
    all_embeddings = []

    for i in tqdm(range(0, len(texts), batch_size), desc=f"Embedding ({prefix.strip()})"):
        batch_texts = texts[i:i + batch_size]

        # Thêm prefix theo quy ước của E5
        batch_texts_with_prefix = [
            f"{prefix} {text}"
            for text in batch_texts
        ]

        encoded = tokenizer(
            batch_texts_with_prefix,
            max_length=512,
            padding=True,
            truncation=True,
            return_tensors="pt"
        )
        encoded = {key: value.to(device) for key, value in encoded.items()}

        # Inference không cần gradient
        with torch.no_grad():
            outputs = model(**encoded)

        batch_embeddings = average_pool(
            outputs.last_hidden_state,
            encoded["attention_mask"]
        )
        # L2 normalization để dùng Inner Product = Cosine Similarity
        batch_embeddings = F.normalize(batch_embeddings, p=2, dim=1)

        all_embeddings.append(batch_embeddings.cpu().numpy())

    return np.vstack(all_embeddings)


# ---- III.6. METADATA + EMBEDDINGS TOÀN BỘ DATASET ----
le = LabelEncoder()
y = le.fit_transform(labels)  # ham -> 0, spam -> 1

print(f"\nLabel encoding: {dict(zip(le.classes_, le.transform(le.classes_)))}")

X_embeddings = get_embeddings(
    messages,
    model,
    tokenizer,
    device
)
print(f"Embeddings matrix shape: {X_embeddings.shape}")

# Metadata cho từng message trong database
metadata = [
    {
        "index": i,
        "message": message,
        "label": label,
        "label_encoded": y[i]
    }
    for i, (message, label)
    in enumerate(zip(messages, labels))
]

# ---- III.7. TRAIN/TEST SPLIT (group-split theo message chuẩn hóa) ----
# Gộp các dòng trùng nhau (sau chuẩn hóa) thành 1 nhóm để không
# bị rơi vào nhiều split khác nhau -> loại bỏ leakage.
normalize = lambda m: " ".join(m.lower().split())

group_map = {}
for i, message in enumerate(messages):
    group_map.setdefault(normalize(message), []).append(i)

groups = list(group_map.values())
n_unique = len(groups)
print(f"\nTổng dòng: {len(messages)} | Message duy nhất (chuẩn hóa): {n_unique}")
print(f"Số dòng trùng được gộp: {len(messages) - n_unique}")

TEST_SIZE = 0.1
VAL_SIZE = 0.2       # 20% của phần train còn lại -> dùng CHỌN k
SEED = 42

group_idx = np.arange(n_unique)
group_strat = np.array([labels[g[0]] for g in groups])

# Bước 1: tách Test (90/10) theo nhóm
train_groups_idx, test_groups_idx = train_test_split(
    group_idx,
    test_size=TEST_SIZE,
    stratify=group_strat,
    random_state=SEED
)

# Bước 2: tách tiếp Validation từ Train để chọn k
train_groups_idx, val_groups_idx = train_test_split(
    train_groups_idx,
    test_size=VAL_SIZE,
    stratify=group_strat[train_groups_idx],
    random_state=SEED
)

# Mỗi nhóm chỉ giữ 1 message đại diện (dedup) cho cả index lẫn evaluation
def rep_indices(group_indices):
    return [groups[g][0] for g in group_indices]

train_reps = rep_indices(train_groups_idx)
val_reps = rep_indices(val_groups_idx)
test_reps = rep_indices(test_groups_idx)

# Kiểm tra không có message chuẩn hóa nào xuất hiện ở nhiều split
train_keys = {normalize(messages[i]) for i in train_reps}
val_keys = {normalize(messages[i]) for i in val_reps}
test_keys = {normalize(messages[i]) for i in test_reps}
assert train_keys.isdisjoint(val_keys), "Train/Val bị trùng message!"
assert train_keys.isdisjoint(test_keys), "Train/Test bị trùng message!"
assert val_keys.isdisjoint(test_keys), "Val/Test bị trùng message!"
print("Kiểm tra leakage: OK - không có message trùng giữa các split")

print(f"\nTrain (unique): {len(train_reps)} | Val (unique): {len(val_reps)} | Test (unique): {len(test_reps)}")

X_train_emb = X_embeddings[train_reps]
train_metadata = [metadata[i] for i in train_reps]

# Embedding đánh giá phải dùng prefix "query:" đúng đường inference thực tế
val_texts = [messages[i] for i in val_reps]
test_texts = [messages[i] for i in test_reps]

X_val_emb = get_embeddings(val_texts, model, tokenizer, device, prefix="query:")
X_test_emb = get_embeddings(test_texts, model, tokenizer, device, prefix="query:")

val_metadata = [metadata[i] for i in val_reps]
test_metadata = [metadata[i] for i in test_reps]
val_labels = [labels[i] for i in val_reps]
test_labels = [labels[i] for i in test_reps]

# ---- III.8. FAISS VECTOR DATABASE ----
# IndexFlatIP: tìm kiếm theo Inner Product (sau khi đã L2 normalize
# thì Inner Product chính là Cosine Similarity).
embedding_dim = X_train_emb.shape[1]

index = faiss.IndexFlatIP(embedding_dim)

# FAISS index CHỈ chứa training embeddings (đã dedup, không có test)
index.add(
    X_train_emb.astype("float32")
)
print(f"\nFAISS index đã lưu {index.ntotal} training vectors (dim={embedding_dim})")

# ---- Kiểm tra tham số k ----
def _validate_k(k, index):
    """Bắt buộc 1 <= k <= số vector trong index, tránh FAISS trả index -1."""
    if not isinstance(k, int) or isinstance(k, bool) or k < 1:
        raise ValueError(f"k phải là số nguyên >= 1, nhận được k={k}")
    if k > index.ntotal:
        raise ValueError(
            f"k={k} vượt quá số vector trong index ({index.ntotal}). "
            f"Hãy chọn 1 <= k <= {index.ntotal}."
        )


# ---- Majority vote có xử lý hòa phiếu ----
def majority_vote(neighbor_labels, neighbor_scores):
    """
    Majority vote: nhãn có nhiều phiếu nhất thắng.
    Nếu hòa phiếu, chọn nhãn có mean score (độ tương đồng) cao hơn
    để kết quả luôn xác định.
    """
    unique_labels, counts = np.unique(neighbor_labels, return_counts=True)

    def mean_score(label):
        scores_of_label = [
            s for l, s in zip(neighbor_labels, neighbor_scores) if l == label
        ]
        return float(np.mean(scores_of_label))

    best_idx = max(
        range(len(unique_labels)),
        key=lambda i: (counts[i], mean_score(unique_labels[i]))
    )
    return unique_labels[best_idx]


# ---- III.9. KNN CLASSIFICATION ----
def classify_with_knn(
    query_text,
    model,
    tokenizer,
    device,
    index,
    train_metadata,
    k=1
):
    """
    Phân loại một query bằng KNN trên FAISS:
    query: "query: ..." -> Tokenize -> Transformer -> average_pool
           -> L2 Normalize -> float32 -> FAISS search -> Top-K
    """
    _validate_k(k, index)

    # Query mới thêm prefix "query:" (quy ước của E5)
    query_with_prefix = f"query: {query_text}"

    encoded = tokenizer(
        [query_with_prefix],
        max_length=512,
        padding=True,
        truncation=True,
        return_tensors="pt"
    )
    encoded = {key: value.to(device) for key, value in encoded.items()}

    with torch.no_grad():
        outputs = model(**encoded)

    query_embedding = average_pool(
        outputs.last_hidden_state,
        encoded["attention_mask"]
    )
    query_embedding = F.normalize(query_embedding, p=2, dim=1)
    query_embedding = query_embedding.cpu().numpy().astype("float32")

    # Tìm k neighbor gần nhất trên FAISS index
    scores, indices = index.search(
        query_embedding,
        k
    )

    predictions = []
    neighbor_info = []

    # Với từng neighbor lấy score, label, message
    for score, idx in zip(scores[0], indices[0]):
        neighbor = train_metadata[idx]
        label = neighbor["label"]
        predictions.append(label)
        neighbor_info.append({
            "score": float(score),
            "label": label,
            "message": neighbor["message"]
        })

    # ---- III.10. MAJORITY VOTE ----
    final_prediction = majority_vote(predictions, [n["score"] for n in neighbor_info])

    return final_prediction, neighbor_info


# ---- III.11. EVALUATE KNN (k = 1, 3, 5) ----
def evaluate_knn_accuracy(
    test_embeddings,
    test_labels,
    test_metadata,
    index,
    train_metadata,
    k_values=[1, 3, 5]
):
    """
    Đánh giá KNN: với từng test sample (đã embedding theo đường
    inference thực tế), FAISS search lấy Top-K, majority vote rồi
    so với nhãn thật. Trả về (results, all_errors).
    """
    results = {}
    all_errors = {}

    test_embeddings = test_embeddings.astype("float32")

    for k in k_values:
        _validate_k(k, index)

        scores, indices = index.search(test_embeddings, k)

        correct = 0
        errors = []

        for i, (meta, true_label) in enumerate(zip(test_metadata, test_labels)):
            # Collect labels của Top-K neighbors
            neighbor_labels = [
                train_metadata[idx]["label"]
                for idx in indices[i]
            ]
            neighbor_scores = [float(s) for s in scores[i]]
            neighbor_messages = [
                train_metadata[idx]["message"]
                for idx in indices[i]
            ]

            # Majority vote (có xử lý hòa phiếu)
            pred_label = majority_vote(neighbor_labels, neighbor_scores)

            if pred_label == true_label:
                correct += 1
            else:
                # Lưu thông tin lỗi phục vụ error analysis
                unique_labels, counts = np.unique(
                    neighbor_labels,
                    return_counts=True
                )
                errors.append({
                    "index": i,
                    "original_index": meta["index"],
                    "message": meta["message"],
                    "true_label": true_label,
                    "predicted_label": pred_label,
                    "neighbors": [
                        {"label": nl, "score": ns, "message": nm}
                        for nl, ns, nm in zip(neighbor_labels, neighbor_scores, neighbor_messages)
                    ],
                    "label_distribution": dict(zip(unique_labels, counts.tolist()))
                })

        accuracy = correct / len(test_metadata)
        results[k] = accuracy
        all_errors[k] = errors

        print(f"\nAccuracy with k={k}: {accuracy}")
        print(f"Number of errors: {len(errors)}")

    return results, all_errors


# ---- CHỌN k TRÊN VALIDATION, ĐÁNH GIÁ TEST ĐÚNG 1 LẦN ----
print("\n[1] Tìm k tốt nhất trên tập VALIDATION...")
val_results, val_errors = evaluate_knn_accuracy(
    X_val_emb,
    val_labels,
    val_metadata,
    index,
    train_metadata,
    k_values=[1, 3, 5]
)

# Chọn k có validation accuracy cao nhất (hòa thì chọn k nhỏ hơn)
best_k = min(
    [k for k in val_results if val_results[k] == max(val_results.values())]
)
print(f"\n=> k tốt nhất theo validation: k={best_k} (val acc = {val_results[best_k]:.4f})")

print("\n[2] Đánh giá tập TEST với k đã chọn...")
test_results, test_errors = evaluate_knn_accuracy(
    X_test_emb,
    test_labels,
    test_metadata,
    index,
    train_metadata,
    k_values=[best_k]
)
print(f"\n=> TEST accuracy (k={best_k}): {test_results[best_k]:.4f}")

# ---- III.12. ERROR ANALYSIS -> error_analysis.json ----
def dataset_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


error_analysis = {
    "timestamp": datetime.now().isoformat(),
    "model": MODEL_NAME,
    "model_revision": MODEL_REVISION,
    "test_size": TEST_SIZE,
    "n_total_rows": len(messages),
    "n_unique_messages": n_unique,
    "n_train_samples": len(train_reps),
    "n_val_samples": len(val_reps),
    "n_test_samples": len(test_reps),
    "seed": SEED,
    "dataset": {
        "path": DATASET_PATH,
        "sha256": dataset_sha256(DATASET_PATH)
    },
    "packages": {
        name: md.version(name)
        for name in ["numpy", "pandas", "scikit-learn", "transformers",
                     "faiss-cpu", "torch", "nltk", "tqdm"]
    },
    "k_selection": {
        "val_accuracy": {str(k): acc for k, acc in val_results.items()},
        "chosen_k": best_k
    },
    "accuracy_results": {
        "validation": {str(k): acc for k, acc in val_results.items()},
        "test": {
            "k": best_k,
            "accuracy": test_results[best_k]
        }
    },
    "errors_by_k": {
        "validation": {
            str(k): {
                "total_errors": len(errors),
                "error_rate": len(errors) / len(val_metadata),
                "errors": errors
            }
            for k, errors in val_errors.items()
        },
        "test": {
            f"k={best_k}": {
                "total_errors": len(test_errors[best_k]),
                "error_rate": len(test_errors[best_k]) / len(test_metadata),
                "errors": test_errors[best_k]
            }
        }
    }
}

ERROR_ANALYSIS_PATH = "outputs/error_analysis.json"
os.makedirs(os.path.dirname(ERROR_ANALYSIS_PATH), exist_ok=True)

with open(ERROR_ANALYSIS_PATH, "w", encoding="utf-8") as f:
    json.dump(error_analysis, f, ensure_ascii=False, indent=2)

print(f"\nĐã lưu error analysis tại: {ERROR_ANALYSIS_PATH}")

# ---- III.13. COMPLETE SPAM CLASSIFICATION PIPELINE ----
def spam_classifier_pipeline(
    user_input,
    k=3
):
    """
    Pipeline hoàn chỉnh:
    User Input -> classify_with_knn() -> Embedding -> FAISS
                -> Top-K neighbors -> Majority Vote -> Prediction
    """
    _validate_k(k, index)

    print(f'Classifying: "{user_input}"')
    print(f"\nUsing top-{k} nearest neighbors\n")

    prediction, neighbors = classify_with_knn(
        user_input,
        model,
        tokenizer,
        device,
        index,
        train_metadata,
        k=k
    )

    print(f"Prediction: {prediction.upper()}\n")
    print("Top neighbors:")

    label_counts = {}

    for i, neighbor in enumerate(neighbors, 1):
        label = neighbor["label"]
        label_counts[label] = label_counts.get(label, 0) + 1

        print(f"{i}.")
        print(f"Label: {label}")
        print(f"Score: {neighbor['score']:.4f}")
        print(f"Message: {neighbor['message']}")
        print()

    return {
        "prediction": prediction,
        "neighbors": neighbors,
        "label_distribution": label_counts
    }


# ---- III.14. TEST COMPLETE PIPELINE ----
if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("KIỂM TRA PIPELINE HOÀN CHỈNH")
    print("=" * 60)

    test_examples = [
        "I am actually thinking a way of doing something useful",
        "FREE!! Click here to win $1000 NOW! Limited time offer!"
    ]

    for example in test_examples:
        result = spam_classifier_pipeline(
            example,
            k=3
        )
        print(f"Label distribution: {result['label_distribution']}")
        print("-" * 60)

    # Interactive test
    user_text = "Win a free iPhone! Click here now!"
    k_value = 5

    result = spam_classifier_pipeline(
        user_text,
        k=k_value
    )
    print(f"Kết quả cuối: {result}")
