"""Realtime webcam → sign words → câu.

    python -m src.inference --ckpt models/best_bilstm.pth
    python -m src.inference --threshold 0.5      # giảm threshold cho dễ append
    python -m src.inference --top-k 3            # hiển thị top-3 dự đoán

Phím:
    q  thoát
    c  clear câu hiện tại
    s  flush câu ngay (gọi TTS nếu --tts)
    +  tăng threshold (+0.05)
    -  giảm threshold (-0.05)
"""
from __future__ import annotations
import argparse
import sys
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Auto-load .env (Gemini API key, ...)
try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
except ImportError:
    pass

from src import config as C
from src.model import build_model
from src.utils import extract_keypoints, normalize_sequence
from src.sentence_builder import polish as polish_sentence


def speak(text: str) -> None:
    try:
        import pyttsx3
        engine = pyttsx3.init()
        engine.say(text)
        engine.runAndWait()
    except Exception as e:
        print(f"[tts] error: {e}")


def draw_text(frame, text, pos, color, scale=0.6, thickness=2):
    cv2.putText(frame, text, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness)


def run(
    ckpt_path: str,
    camera_index: int,
    use_tts: bool,
    threshold: float,
    top_k: int,
    polish_mode: str = "auto",
) -> None:
    import mediapipe as mp
    mp_holistic = mp.solutions.holistic  # type: ignore[attr-defined]
    mp_drawing = mp.solutions.drawing_utils  # type: ignore[attr-defined]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_path, map_location=device)
    classes: list[str] = ckpt["classes"]
    model_name: str = ckpt.get("model", "bilstm")

    model = build_model(model_name, num_classes=len(classes)).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    print(f"[info] loaded {model_name}: {len(classes)} classes, val_top1={ckpt.get('val_top1','?')}")
    print(f"[info] threshold: {threshold:.2f}  (use +/- to adjust)")

    holistic = mp_holistic.Holistic(
        static_image_mode=False,
        model_complexity=1,
        min_detection_confidence=C.MIN_DETECTION_CONFIDENCE,
        min_tracking_confidence=C.MIN_TRACKING_CONFIDENCE,
    )
    drawer = mp_drawing

    cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        print(f"[error] cannot open camera {camera_index}")
        return

    buffer: deque = deque(maxlen=C.NUM_FRAMES)
    sentence: list[str] = []
    last_word = None
    cooldown = 0
    last_word_time = time.time()

    # Câu hoàn chỉnh đã flush gần nhất — hiển thị 8s sau khi flush
    last_completed_sentence = ""
    last_completed_time = 0.0
    COMPLETED_DISPLAY_SEC = 8.0

    fps_t = time.time()
    fps = 0.0

    print("[info] q=quit  c=clear  s=flush+speak  +/-=threshold")

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        results = holistic.process(rgb)
        rgb.flags.writeable = True

        kp = extract_keypoints(results, keep_face=C.KEEP_FACE)
        buffer.append(kp)

        # Skeleton overlay
        drawer.draw_landmarks(frame, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS)
        drawer.draw_landmarks(frame, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS)
        drawer.draw_landmarks(frame, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS)

        pred_word = None
        conf_val = 0.0
        topk_str = ""

        if len(buffer) == C.NUM_FRAMES:
            seq = np.stack(buffer, axis=0)
            seq = normalize_sequence(seq)
            x = torch.from_numpy(seq).unsqueeze(0).to(device)
            with torch.no_grad():
                logits = model(x)
                prob = torch.softmax(logits, dim=1)
                conf, idx = prob.max(dim=1)
                # Top-K
                if top_k > 1:
                    tk_conf, tk_idx = prob.topk(top_k, dim=1)
                    parts = [f"{classes[int(i)]}({float(c):.2f})"
                             for i, c in zip(tk_idx[0], tk_conf[0])]
                    topk_str = " | ".join(parts)
            conf_val = float(conf.item())
            pred_word = classes[int(idx.item())]

            if (
                conf_val >= threshold
                and pred_word != last_word
                and cooldown == 0
            ):
                sentence.append(pred_word)
                last_word = pred_word
                last_word_time = time.time()
                cooldown = C.INFERENCE_COOLDOWN_FRAMES

        if cooldown > 0:
            cooldown -= 1

        # FPS
        now = time.time()
        fps = 0.9 * fps + 0.1 * (1.0 / max(now - fps_t, 1e-6))
        fps_t = now

        # === UI overlay ===
        h, w = frame.shape[:2]
        # Header (FPS + pred + threshold)
        cv2.rectangle(frame, (0, 0), (w, 100), (0, 0, 0), -1)
        draw_text(
            frame,
            f"FPS:{fps:4.1f}  thr:{threshold:.2f}  pred:{pred_word or '-'} ({conf_val:.2f})",
            (10, 25), (0, 255, 0), 0.6, 2,
        )
        if topk_str:
            draw_text(frame, f"top-{top_k}: {topk_str[:90]}", (10, 50), (180, 220, 180), 0.45, 1)

        # Building sentence (vàng)
        building = " ".join(sentence) if sentence else "(empty)"
        draw_text(frame, f"BUILDING: {building[:70]}", (10, 80),
                  (0, 255, 255), 0.55, 2)

        # Last completed sentence (xanh, hiển thị COMPLETED_DISPLAY_SEC sau flush)
        if last_completed_sentence and (time.time() - last_completed_time) < COMPLETED_DISPLAY_SEC:
            cv2.rectangle(frame, (0, h - 60), (w, h), (40, 40, 40), -1)
            draw_text(frame, f">> {last_completed_sentence[:80]}",
                      (10, h - 25), (0, 255, 100), 0.7, 2)

        cv2.imshow("SignDetect", frame)

        # Auto-flush sau idle
        if sentence and (time.time() - last_word_time) > C.SENTENCE_IDLE_SECONDS:
            raw = " ".join(sentence)
            result = polish_sentence(sentence, modality="statement", mode=polish_mode)
            print(f"[raw] {raw}")
            print(f"[polished] ({result.source}, {result.sentence_type}) {result.text}")
            last_completed_sentence = result.text
            last_completed_time = time.time()
            if use_tts:
                speak(result.text)
            sentence.clear()
            last_word = None
            last_word_time = time.time()

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("c"):
            sentence.clear()
            last_word = None
        if key == ord("s") and sentence:
            raw = " ".join(sentence)
            result = polish_sentence(sentence, modality="statement", mode=polish_mode)
            print(f"[manual raw] {raw}")
            print(f"[manual polished] ({result.source}) {result.text}")
            last_completed_sentence = result.text
            last_completed_time = time.time()
            if use_tts:
                speak(result.text)
            sentence.clear()
            last_word = None
        if key in (ord("+"), ord("=")):
            threshold = min(0.99, threshold + 0.05)
            print(f"[threshold] {threshold:.2f}")
        if key in (ord("-"), ord("_")):
            threshold = max(0.05, threshold - 0.05)
            print(f"[threshold] {threshold:.2f}")

    cap.release()
    holistic.close()
    cv2.destroyAllWindows()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default=str(C.MODELS_DIR / "best_bilstm.pth"))
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--tts", action="store_true", help="bật pyttsx3 đọc câu")
    p.add_argument("--threshold", type=float, default=0.75,
                   help="confidence threshold để append từ vào câu (default 0.75)")
    p.add_argument("--top-k", type=int, default=3,
                   help="hiển thị top-K dự đoán mỗi frame (default 3)")
    p.add_argument("--polish", default="auto", choices=["auto", "rule", "llm"],
                   help="ghép câu: auto=llm-if-key-else-rule, rule=offline, llm=Gemini")
    args = p.parse_args()
    run(args.ckpt, args.camera, args.tts, args.threshold, args.top_k, args.polish)


if __name__ == "__main__":
    main()
