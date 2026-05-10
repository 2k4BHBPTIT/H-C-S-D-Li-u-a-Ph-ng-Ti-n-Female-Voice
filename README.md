# Advanced Female Voice Retrieval System

Hệ thống **nhận dạng & truy hồi giọng nói** dựa trên:
- **VAD + Normalize** (Silero VAD)
- **Speaker Embedding** (ECAPA-TDNN / SpeechBrain, vector 192D)
- **Vector Search** (FAISS, cosine similarity qua inner product với vector đã normalize)
- **Metadata (tuỳ chọn)**: MongoDB

## Sơ đồ khối (Block Diagram)

```mermaid
flowchart LR
  A[Audio files<br/>.wav/.mp3/.flac] --> B[VAD (Silero)<br/>Remove silence]
  B --> C[Normalize<br/>Peak normalize]
  C --> D{Segment?}
  D -->|Index mode| E[Split into 5s segments]
  D -->|Search mode| F[Use 1 segment / whole]

  E --> G[ECAPA-TDNN<br/>Extract 192D embedding]
  F --> H[ECAPA-TDNN<br/>Extract 192D embedding]

  G --> I[FAISS IndexFlatIP<br/>(cosine via normalized vectors)]
  H --> I

  I --> J[Top-K Nearest Neighbors]
  I --> K[Persist index<br/>index/speaker_index.index]

  G --> L[(MongoDB - optional)]
  I --> L
  L --> M[Metadata (filename, path, segment_id)]
```

## Quy trình thực hiện

### 1) Index (Lập chỉ mục)

- **Input**: 1 thư mục chứa audio (`--path data`)
- **Steps**:
  - Lọc file `.wav/.mp3/.flac`
  - Với từng file:
    - VAD → cắt bỏ im lặng
    - Normalize
    - Segment 5s (nếu đủ dài)
    - Trích xuất embedding 192D (ECAPA-TDNN)
    - Thêm vào FAISS index + lưu ra `index/speaker_index.index`
    - (Tuỳ chọn) lưu metadata vào MongoDB

### 2) Search (Truy hồi)

- **Input**: 1 file audio query
- **Steps**:
  - VAD → Normalize
  - Trích xuất embedding 192D
  - FAISS search Top-K
  - (Tuỳ chọn) lấy metadata từ MongoDB

## Phân tích file tải lên (Upload analysis)

Khi bạn upload/query 1 file, hệ thống sẽ tính một số **chỉ số nhẹ** để đánh giá nhanh chất lượng và phục vụ debug (hiển thị trên Streamlit và có thể lưu kèm metadata).

Các chỉ số đang dùng:
- **`duration_s`**: thời lượng (giúp phát hiện file quá ngắn/quá dài, ảnh hưởng segmentation & embedding).
- **`sample_rate`**, **`n_samples`**: kiểm tra chuẩn hoá sampling rate (pipeline dùng \(16 kHz\)).
- **`vad_segments`**, **`speech_s`**, **`speech_ratio`**: đo lượng tiếng nói thực sự sau VAD (file nhiều im lặng/nhiễu → embedding kém ổn định).
- **`peak`**: biên độ cực đại (phát hiện audio quá nhỏ hoặc sát ngưỡng).
- **`rms`**: mức năng lượng trung bình (so sánh loudness tương đối giữa file).
- **`clip_ratio`**: tỉ lệ mẫu bị clipping (biến dạng do quá to → giảm chất lượng embedding và kết quả truy hồi).

Vì sao chọn các chỉ số này:
- **Nhanh và rẻ**: tính được từ waveform + VAD, không cần mô hình phụ.
- **Bám sát lỗi thực tế**: phần lớn lỗi truy hồi đến từ *im lặng*, *audio quá nhỏ*, hoặc *clipping*.
- **Hữu ích cho vận hành**: dễ đặt ngưỡng lọc (vd. `speech_ratio < 0.2` hoặc `clip_ratio > 0.01`) trước khi đưa vào index.

## Chạy bằng CLI

### Cài đặt

```bash
python -m venv .venv
.\.venv\Scripts\python -m pip install --upgrade pip
.\.venv\Scripts\python -m pip install -r requirements.txt
```

### Index

```bash
.\.venv\Scripts\python src\main.py --mode index --path data
```

### Search

```bash
.\.venv\Scripts\python src\main.py --mode search --path "data\0.wav" --top_k 5
```

## Giao diện Streamlit

Chạy UI:

```bash
.\.venv\Scripts\python -m streamlit run streamlit_app.py
```

UI gồm 2 tab:
- **Index**: nhập đường dẫn thư mục audio để lập chỉ mục
- **Search**: upload 1 file audio để tìm Top-K

## Ghi chú

- **MongoDB**: nếu không có MongoDB ở `mongodb://localhost:27017/` thì hệ thống vẫn chạy, chỉ không lưu/đọc metadata.
- **Model download**: lần chạy đầu có thể tải model từ HuggingFace/SpeechBrain nên sẽ chậm hơn.