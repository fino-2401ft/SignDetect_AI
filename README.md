# SignDetect_AI — ASL Word-level Recognition (WLASL100)

Hệ thống nhận diện ngôn ngữ ký hiệu Mỹ (ASL) từ video webcam realtime → text → TTS.
Mục tiêu MVP: 100 từ vựng, ghép thành câu bằng buffer + LLM polish, đọc to bằng TTS.

## 1. Cấu hình tham chiếu
- GPU: NVIDIA GTX 1650 (4GB VRAM)
- CPU: Intel i5-12500H (12 cores)
- RAM: 16GB
- OS: Windows 11

## 2. Cài đặt

```bash
# Tạo virtualenv
python -m venv venv
venv\Scripts\activate

# Cài PyTorch với CUDA 11.8 (cho GTX 1650)
pip install torch==2.2.0 torchvision==0.17.0 --index-url https://download.pytorch.org/whl/cu118

# Cài dependencies còn lại
pip install -r requirements.txt

# Verify GPU
python -c "import torch; print('CUDA:', torch.cuda.is_available(), '|', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU only')"
```

## 3. Cấu trúc thư mục

```
SignDetect_AI/
├── dts/WLASL_100/             # data gốc (train/val/test, 100 classes)
├── data/processed/            # .npy landmarks sau preprocess
├── models/                    # checkpoint .pth
├── notebooks/
│   └── 01_explore.ipynb       # khám phá data
├── src/
│   ├── config.py              # hyperparam tập trung
│   ├── utils.py               # helper: extract + normalize keypoints
│   ├── extract_landmarks.py   # preprocess MP4 → .npy (multiprocess)
│   ├── dataset.py             # PyTorch Dataset
│   ├── model.py               # LSTM + Transformer
│   ├── train.py               # training loop
│   └── inference.py           # realtime webcam demo
├── requirements.txt
└── README.md
```

## 4. Quy trình chạy (lần đầu)

```bash
# Bước 1: Khám phá data (Jupyter)
jupyter notebook notebooks/01_explore.ipynb

# Bước 2: Preprocess MP4 → .npy (chạy 1 lần, ~30-60 phút trên i5-12500H)
python src/extract_landmarks.py

# Bước 3: Train LSTM (~20-40 phút trên GTX 1650)
python src/train.py

# Bước 4: Demo realtime webcam
python src/inference.py
```

## 5. Hyperparameters (xem `src/config.py`)

- `NUM_FRAMES = 30`
- `KEEP_FACE = False` (chỉ pose + 2 hands = 258 features/frame)
- `BATCH_SIZE = 32` (vừa GTX 1650 4GB)
- `EPOCHS = 80`
- `LR = 1e-3`

## 6. Lộ trình

- **Phase 1** (Day 1–2): Setup, explore, preprocess
- **Phase 2** (Day 3–4): Train baseline LSTM
- **Phase 3** (Day 5–7): Tự thu webcam supplement, retrain
- **Phase 4** (Day 8–10): Inference realtime + sentence buffer
- **Phase 5** (Day 11–14): UI Streamlit + Gemini polish + TTS
