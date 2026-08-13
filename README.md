# Phân loại tin nhắn Spam/Ham — Naive Bayes & Vector Database

Project học tập giải bài toán Spam/Ham Classification bằng 2 phương pháp trên cùng dataset.

## Cấu trúc project

```
├── data/
│   └── 2cls_spam_text_cls.csv      # Dataset (Category, Message) - 5574 tin nhắn
├── method1_naive_bayes.py          # Phương pháp 1: Naive Bayes + Bag-of-Words
├── method2_vector_db_knn.py        # Phương pháp 2: E5 Embeddings + FAISS + KNN
├── main.py                         # Chạy tuần tự cả 2 phương pháp
├── outputs/
│   └── error_analysis.json         # Phân tích lỗi + thông tin tái lập (Phương pháp 2)
├── requirements.txt                # Đã khóa version
└── README.md
```

## Cài đặt

```powershell
# Python 3.12 (khuyến nghị, vì faiss/torch hỗ trợ tốt nhất)
uv venv .venv --python 3.12
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
uv pip install --python .venv\Scripts\python.exe torch==2.13.0 --index-url https://download.pytorch.org/whl/cpu
```

## Chạy

```powershell
.venv\Scripts\python.exe method1_naive_bayes.py     # Phương pháp 1
.venv\Scripts\python.exe method2_vector_db_knn.py   # Phương pháp 2
.venv\Scripts\python.exe main.py                    # Cả 2
```

## Phương pháp luận đánh giá (quan trọng)

- **Group-split theo message chuẩn hóa**: 415 dòng trùng được gộp nhóm, message
  trùng nằm trọn trong 1 split → không có mẫu test nào xuất hiện trong train.
- **Naive Bayes**: split RAW TEXT trước, vocabulary CHỈ fit trên train
  (val/test không tham gia xác định feature space).
- **KNN**: FAISS index chỉ chứa training message DUY NHẤT (dedup) → một câu
  không bị tính thành nhiều phiếu giống hệt nhau.
- **Chọn k bằng validation** (tách từ train), test chỉ được đánh giá đúng 1 lần.
- **Đường inference thực tế**: embedding đánh giá dùng prefix `query:` giống
  pipeline người dùng (không đánh giá bằng `passage:` như lúc xây index).
- `_validate_k`: bắt buộc `1 <= k <= index.ntotal` (tránh FAISS trả index -1);
  majority vote có xử lý hòa phiếu theo mean score.

## Kết quả

| Phương pháp | Metric | Kết quả |
|---|---|---|
| Naive Bayes | Val accuracy | 0.8804 |
| Naive Bayes | Test accuracy | 0.8668 |
| Naive Bayes | Balanced accuracy (test) | 0.8804 |
| Naive Bayes | Precision / Recall / F1 (spam) | 0.4844 / 0.8986 / 0.6294 |
| E5 + FAISS + KNN | Val accuracy k=1 / k=3 / k=5 | 0.9774 / 0.9849 / 0.9860 |
| E5 + FAISS + KNN | **k chọn theo val** | **k=5** |
| E5 + FAISS + KNN | Test accuracy (k=5) | 0.9806 |

Confusion matrix Naive Bayes (test, hàng = thật / cột = dự đoán):

```
          Predicted ham  Predicted spam
True ham :           413              66
True spam:             7              62
```

## Thông tin tái lập lại

`outputs/error_analysis.json` lưu: timestamp, tên model, **model revision**
(commit hash trên HuggingFace), **SHA-256 dataset**, seed, số mẫu từng split,
**version từng package**, kết quả chọn k và accuracy, chi tiết từng lỗi.

## Thứ tự đọc source để hiểu project

1. `data/2cls_spam_text_cls.csv` — xem dữ liệu đầu vào.
2. `method1_naive_bayes.py` — đọc từ trên xuống: load data → preprocessing →
   group-split → vocabulary (fit trên train) → BoW → train → eval → predict.
3. `method2_vector_db_knn.py` — đọc từ trên xuống: load E5 → average pooling →
   embeddings → metadata → group-split + dedup → FAISS → KNN → chọn k trên
   validation → evaluate test → error analysis → pipeline hoàn chỉnh.
4. `outputs/error_analysis.json` — cấu trúc phân tích lỗi và metadata tái lập.
5. `main.py` — cách chạy toàn bộ project.
