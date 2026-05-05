"""Ghép từ vựng đã nhận diện thành câu English tự nhiên.

Hỗ trợ 2 chế độ:
  - rule: dùng heuristic đơn giản (offline, không cần API)
  - llm:  gọi Gemini API (cần GEMINI_API_KEY trong env)

Cách dùng standalone:
    set GEMINI_API_KEY=your_key
    python -m src.sentence_builder --words "i go school" --mode llm
    python -m src.sentence_builder --words "you book read" --mode rule
"""
from __future__ import annotations
import argparse
import os
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Auto-load .env ở project root
try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
except ImportError:
    pass  # dotenv không bắt buộc


WH_WORDS = {"who", "what", "where", "when", "why", "how"}
NEGATION_WORDS = {"no", "not"}
PRONOUN_MAP = {"i": "I", "me": "me", "you": "you", "we": "we", "they": "they"}


@dataclass
class SentenceResult:
    text: str
    sentence_type: str    # statement / yn_question / wh_question / negation
    source: str           # 'rule' or 'llm'


def detect_sentence_type(words: list[str], modality: str = "statement") -> str:
    has_wh = any(w.lower() in WH_WORDS for w in words)
    has_neg = any(w.lower() in NEGATION_WORDS for w in words)

    if has_wh:
        return "wh_question"
    if modality == "question":
        return "yn_question"
    if modality == "negation" or has_neg:
        return "negation"
    return modality if modality in ("statement", "emphasis") else "statement"


def polish_with_rules(words: list[str], modality: str = "statement") -> SentenceResult:
    """Ghép câu bằng quy tắc đơn giản — offline, instant."""
    if not words:
        return SentenceResult("", "statement", "rule")

    stype = detect_sentence_type(words, modality)
    cleaned = [PRONOUN_MAP.get(w.lower(), w.lower()) for w in words]
    text = " ".join(cleaned)
    text = text[0].upper() + text[1:] if text else text

    if stype == "wh_question":
        text = text + "?"
    elif stype == "yn_question":
        text = text + "?"
    elif stype == "negation":
        text = text + "."
    elif stype == "emphasis":
        text = text + "!"
    else:
        text = text + "."
    return SentenceResult(text, stype, "rule")


def polish_with_llm(
    words: list[str],
    modality: str = "statement",
    api_key: str | None = None,
    model_name: str | None = None,
) -> SentenceResult:
    """Gọi Gemini để ghép câu English tự nhiên.

    Cần env GEMINI_API_KEY. Nếu thiếu hoặc lỗi → fallback rules.
    """
    if not words:
        return SentenceResult("", "statement", "llm")

    api_key = api_key or os.environ.get("GEMINI_API_KEY")
    if not api_key:
        result = polish_with_rules(words, modality)
        result.source = "rule (no GEMINI_API_KEY)"
        return result

    model_name = model_name or os.environ.get("GEMINI_MODEL", "gemini-2.0-flash-exp")

    try:
        import google.generativeai as genai

        genai.configure(api_key=api_key)
        model = genai.GenerativeModel(model_name)

        sentence_type = detect_sentence_type(words, modality)
        word_list = " ".join(words)

        type_hint = {
            "wh_question": "this is a wh-question (what/where/who/...)",
            "yn_question": "this is a yes/no question",
            "negation": "this is a negation/negative statement",
            "emphasis": "the speaker emphasizes the meaning",
            "statement": "this is a regular statement",
        }.get(sentence_type, "")

        prompt = f"""You are an ASL interpreter. Convert these recognized sign-language words \
into ONE grammatically correct English sentence.

Recognized words (in signing order): {word_list}
Detected sentence type: {sentence_type} ({type_hint})

Strict rules:
- Output exactly ONE sentence on a single line.
- Stay FAITHFUL to the recognized words. DO NOT invent new objects, actions, or context not present in the input.
- Only add minimal grammar fillers needed: articles (a/an/the), "to", "is/are/am", verb tense, pronouns.
- If only ONE word is recognized: output it as a minimal phrase. Examples:
    "play"    → "Play."
    "bowling" → "Bowling."
    "bed"     → "Bed."
    "family"  → "Family."
- For multi-word inputs, preserve the original meaning:
    "go paint" → "Go paint." or "Going to paint."
    "meet family" → "Meet family." or "Meeting family."
- Match sentence type (use ? for questions).
- Do NOT add explanations, quotes, or prefix labels — just the sentence."""

        response = model.generate_content(prompt)
        text = response.text.strip().strip('"').strip("'")
        text = text.split("\n")[0].strip()
        if not text:
            return polish_with_rules(words, modality)
        return SentenceResult(text, sentence_type, "llm")
    except Exception as e:
        result = polish_with_rules(words, modality)
        result.source = f"rule (llm error: {type(e).__name__})"
        return result


def polish(
    words: list[str],
    modality: str = "statement",
    mode: str = "auto",
    api_key: str | None = None,
) -> SentenceResult:
    """Entry point.

    mode='auto'  → dùng llm nếu có API key, fallback rule
    mode='llm'   → bắt buộc llm
    mode='rule'  → bắt buộc rule
    """
    if mode == "rule":
        return polish_with_rules(words, modality)
    if mode == "llm":
        return polish_with_llm(words, modality, api_key)
    if mode == "auto":
        if api_key or os.environ.get("GEMINI_API_KEY"):
            return polish_with_llm(words, modality, api_key)
        return polish_with_rules(words, modality)
    raise ValueError(f"unknown mode: {mode}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--words", required=True, help="space-separated word stream")
    p.add_argument(
        "--modality",
        default="statement",
        choices=["statement", "question", "negation", "emphasis"],
    )
    p.add_argument("--mode", default="auto", choices=["auto", "rule", "llm"])
    args = p.parse_args()

    words = args.words.split()
    result = polish(words, args.modality, args.mode)
    print(f"input:    {words}")
    print(f"modality: {args.modality}")
    print(f"type:     {result.sentence_type}")
    print(f"source:   {result.source}")
    print(f"output:   {result.text}")


if __name__ == "__main__":
    main()
