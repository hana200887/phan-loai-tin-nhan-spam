"""
PHƯƠNG PHÁP 1 - SPAM CLASSIFICATION với NAIVE BAYES + BAG-OF-WORDS
Pipeline: Message -> Lowercase -> Remove punctuation -> Tokenize
          -> Remove stopwords -> Stemming -> BoW features -> GaussianNB

Lưu ý phương pháp luận (đánh giá đáng tin cậy):
- Split RAW TEXT TRƯỚC, vocabulary CHỈ được fit trên tập train
  (val/test không tham gia xác định feature space).
- Group-split theo message đã chuẩn hóa: các dòng trùng nhau nằm
  trọn trong 1 split, tránh holdout bị nhiễm dữ liệu trùng.
"""

import sys
import os
import string

# Fix encoding console Windows khi in tiếng Việt
if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf8"):
    sys.stdout.reconfigure(encoding="utf-8")

# Máy dùng proxy: cho phép NLTK download data qua proxy (fix kỹ thuật)
os.environ["NLTK_ALLOW_PROXIED_URLOPEN"] = "1"

import nltk
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
)
from sklearn.preprocessing import LabelEncoder

from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
from nltk.tokenize import word_tokenize

# ---- II.1. LOAD DATASET ----
DATASET_PATH = "data/2cls_spam_text_cls.csv"

df = pd.read_csv(DATASET_PATH)
raw_messages = df["Message"].values.tolist()
labels = df["Category"].values.tolist()

# Hiển thị một vài samples để kiểm tra dữ liệu
print("=" * 60)
print("PHƯƠNG PHÁP 1: NAIVE BAYES + BAG-OF-WORDS")
print("=" * 60)
print(f"Dataset shape: {df.shape}")
print("\nMột vài samples:")
print(df.head())
print(f"\nPhân bố nhãn:\n{df['Category'].value_counts()}")

# ---- II.2. DOWNLOAD NLTK RESOURCES ----
nltk.download("stopwords", quiet=True)
nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)  # cần cho nltk mới khi word_tokenize

STOP_WORDS = set(stopwords.words("english"))
STEMMER = PorterStemmer()


# ---- II.3. TEXT PREPROCESSING (tự implement từng bước) ----
def lowercase(text):
    """Chuyển tất cả ký tự về chữ thường."""
    return text.lower()


def punctuation_removal(text):
    """Loại bỏ dấu câu bằng string.punctuation."""
    translator = str.maketrans("", "", string.punctuation)
    return text.translate(translator)


def tokenize(text):
    """Tách câu thành danh sách token bằng NLTK word_tokenize."""
    return word_tokenize(text)


def remove_stopwords(tokens):
    """Loại bỏ stopwords bằng NLTK stopwords corpus."""
    return [token for token in tokens if token not in STOP_WORDS]


def stemming(tokens):
    """Đưa token về dạng gốc bằng PorterStemmer."""
    return [STEMMER.stem(token) for token in tokens]


def preprocess_text(text):
    """
    Pipeline đầy đủ:
    Message -> Lowercase -> Remove punctuation -> Tokenize
             -> Remove stopwords -> Stemming -> Processed tokens
    """
    text = lowercase(text)
    text = punctuation_removal(text)
    tokens = tokenize(text)
    tokens = remove_stopwords(tokens)
    tokens = stemming(tokens)
    return tokens


# Preprocessing toàn bộ dataset (từng message độc lập, không gây leakage)
messages = [preprocess_text(message) for message in raw_messages]

print("\nVí dụ message sau preprocessing:")
print(f"  Gốc     : {raw_messages[0]}")
print(f"  Xử lý   : {messages[0]}")

# ---- II.7. SPLIT RAW TEXT TRƯỚC (group-split theo message chuẩn hóa) ----
# Gộp các dòng có nội dung chuẩn hóa giống nhau thành 1 nhóm,
# để các bản trùng không bị rơi vào nhiều split khác nhau (tránh leakage).
normalize = lambda m: " ".join(m.lower().split())

group_map = {}
for i, message in enumerate(raw_messages):
    group_map.setdefault(normalize(message), []).append(i)

groups = list(group_map.values())
print(f"\nTổng dòng: {len(raw_messages)} | Message duy nhất (chuẩn hóa): {len(groups)}")
print(f"Số dòng trùng đã được gộp nhóm: {len(raw_messages) - len(groups)}")

VAL_SIZE = 0.2
TEST_SIZE = 0.125   # 0.125 * 80% = 10% tổng dữ liệu
SEED = 0

group_idx = np.arange(len(groups))
group_strat = np.array([labels[g[0]] for g in groups])

# Bước 1: tách Validation theo NHÓM
train_groups_idx, val_groups_idx = train_test_split(
    group_idx,
    test_size=VAL_SIZE,
    shuffle=True,
    random_state=SEED,
    stratify=group_strat
)

# Bước 2: tách tiếp Test từ phần Train còn lại
train_groups_idx, test_groups_idx = train_test_split(
    train_groups_idx,
    test_size=TEST_SIZE,
    shuffle=True,
    random_state=SEED,
    stratify=group_strat[train_groups_idx]
)

# Mở phẳng nhóm về chỉ số dòng gốc
train_indices = [i for g in train_groups_idx for i in groups[g]]
val_indices = [i for g in val_groups_idx for i in groups[g]]
test_indices = [i for g in test_groups_idx for i in groups[g]]

# Kiểm tra không có message chuẩn hóa nào xuất hiện ở nhiều split
train_keys = {normalize(raw_messages[i]) for i in train_indices}
val_keys = {normalize(raw_messages[i]) for i in val_indices}
test_keys = {normalize(raw_messages[i]) for i in test_indices}
assert train_keys.isdisjoint(val_keys), "Train/Val bị trùng message!"
assert train_keys.isdisjoint(test_keys), "Train/Test bị trùng message!"
assert val_keys.isdisjoint(test_keys), "Val/Test bị trùng message!"
print("Kiểm tra leakage: OK - không có message trùng giữa các split")

print(f"\nSplit sizes - Train: {len(train_indices)} ({len(train_indices)/len(raw_messages):.0%}), "
      f"Val: {len(val_indices)} ({len(val_indices)/len(raw_messages):.0%}), "
      f"Test: {len(test_indices)} ({len(test_indices)/len(raw_messages):.0%})")

# ---- II.4. BUILD VOCABULARY (chỉ fit trên TRAIN) ----
def create_dictionary(messages):
    """
    Dictionary chứa tất cả token xuất hiện trong tập train,
    không chứa token trùng lặp.
    """
    dictionary = []
    for tokens in messages:
        for token in tokens:
            if token not in dictionary:
                dictionary.append(token)
    return dictionary


dictionary = create_dictionary([messages[i] for i in train_indices])
print(f"Kích thước vocabulary (fit trên train): {len(dictionary)} token")


# ---- II.5. BAG-OF-WORDS FEATURES ----
def create_features(tokens, dictionary):
    """
    Biểu diễn message thành vector tần suất xuất hiện của từng token
    trong dictionary (Bag-of-Words).
    """
    features = np.zeros(len(dictionary))

    for token in tokens:
        if token in dictionary:
            features[dictionary.index(token)] += 1

    return features


# Token không có trong train dictionary sẽ tự động bị bỏ qua (= 0)
X_all = np.array([create_features(tokens, dictionary) for tokens in messages])
print(f"BoW matrix shape: {X_all.shape} (mỗi hàng = 1 message)")

# ---- II.6. ENCODE LABELS ----
le = LabelEncoder()
y = le.fit_transform(labels)  # ham -> 0, spam -> 1

print(f"\nle.classes_: {le.classes_}")
print(f"y (encoded): {y[:20]} ...")

X_train = X_all[train_indices]
X_val = X_all[val_indices]
X_test = X_all[test_indices]
y_train = y[train_indices]
y_val = y[val_indices]
y_test = y[test_indices]

# ---- II.8. TRAIN GAUSSIAN NAIVE BAYES ----
model = GaussianNB()

print("\nStart training...")
model.fit(X_train, y_train)
print("Training completed!")

# ---- II.9. EVALUATION ----
y_val_pred = model.predict(X_val)
y_test_pred = model.predict(X_test)

val_acc = accuracy_score(y_val, y_val_pred)
test_acc = accuracy_score(y_test, y_test_pred)

print(f"\nVal accuracy: {val_acc}")
print(f"Test accuracy: {test_acc}")

# Báo cáo thêm confusion matrix + precision/recall/F1 (lớp spam) + balanced accuracy
# để không bị accuracy che khuất chất lượng trên lớp thiểu số.
tn, fp, fn, tp = confusion_matrix(y_test, y_test_pred).ravel()

print("\nTest - Confusion Matrix (hàng = thật, cột = dự đoán):")
print(f"          Predicted ham  Predicted spam")
print(f"True ham : {tn:>13d}  {fp:>14d}")
print(f"True spam: {fn:>13d}  {tp:>14d}")
print(f"\nPrecision (spam): {precision_score(y_test, y_test_pred):.4f}")
print(f"Recall (spam)   : {recall_score(y_test, y_test_pred):.4f}")
print(f"F1 (spam)       : {f1_score(y_test, y_test_pred):.4f}")
print(f"Balanced acc    : {balanced_accuracy_score(y_test, y_test_pred):.4f}")

# ---- II.10. NAIVE BAYES PREDICTION PIPELINE ----
def predict(text, model, dictionary, label_encoder):
    """
    Pipeline dự đoán cho text mới:
    New Text -> preprocess_text() -> create_features()
             -> reshape(1, -1) -> model.predict()
             -> label_encoder.inverse_transform() -> ham / spam
    """
    processed_text = preprocess_text(text)
    features = create_features(processed_text, dictionary)
    features = features.reshape(1, -1)
    prediction = model.predict(features)
    prediction = label_encoder.inverse_transform(prediction)
    return prediction[0]


test_input = "I am actually thinking a way of doing something useful"
prediction = predict(test_input, model, dictionary, le)
print(f"\nTest input: \"{test_input}\"")
print(f"Prediction: {prediction}")

print("\nNaive Bayes pipeline hoàn tất.")
