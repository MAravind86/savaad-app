import logging
import re
from typing import List, Optional

from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS
from pydantic import BaseModel, Field
try:
    from transformers import pipeline  # type: ignore
    HAS_TRANSFORMERS = True
except Exception:
    pipeline = None  # type: ignore
    HAS_TRANSFORMERS = False
from deep_translator import GoogleTranslator


class Settings(BaseModel):
    app_name: str = Field(default="Saavad API")
    log_level: str = Field(default="info")
    summarizer_model: str = Field(default="facebook/bart-large-cnn")
    supported_langs: List[str] = Field(default_factory=lambda: [
        "en", "es", "fr", "de", "hi", "ta", "te", "bn", "zh", "ja"
    ])


settings = Settings()


class SummarizeRequest(BaseModel):
    text: str
    max_tokens: int = Field(default=160, ge=16, le=1024)


class SummarizeResponse(BaseModel):
    summary: str
    model: str


class TranslateRequest(BaseModel):
    text: str
    target_lang: str
    source_lang: Optional[str] = None


class TranslateResponse(BaseModel):
    translation: str
    model: str


_STOPWORDS = set(
    """
    a about above after again against all am an and any are aren't as at be because been before being below
    between both but by can't cannot could couldn't did didn't do does doesn't doing don't down during each few
    for from further had hadn't has hasn't have haven't having he he'd he'll he's her here here's hers herself
    him himself his how how's i i'd i'll i'm i've if in into is isn't it it's its itself let's me more most
    mustn't my myself no nor not of off on once only or other ought our ours  ourselves out over own same shan't
    she she'd she'll she's should shouldn't so some such than that that's the their theirs them themselves then there
    there's these they they'd they'll they're they've this those through to too under until up very was wasn't we
    we'd we'll we're we've were weren't what what's when when's where where's which while who who's whom why why's will
    with won't would wouldn't you you'd you'll you're you've your yours yourself yourselves
    """.split()
)

_SLANG_MAP = {
    "u": "you",
    "ur": "your",
    "r": "are",
    "pls": "please",
    "plz": "please",
}


def _basic_tokenize(text: str) -> List[str]:
    return re.findall(r"[\w']+", text.lower())


def _normalize_slang(tokens: List[str]) -> List[str]:
    return [_SLANG_MAP.get(t, t) for t in tokens]


def _remove_stopwords(tokens: List[str]) -> List[str]:
    return [t for t in tokens if t not in _STOPWORDS]


def preprocess_text(text: str) -> str:
    tokens = _basic_tokenize(text)
    tokens = _normalize_slang(tokens)
    tokens = _remove_stopwords(tokens)
    return " ".join(tokens)


def normalize_text(text: str) -> str:
    # Fix Windows line endings and excessive whitespace
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Merge hyphenated line breaks: "exam-\nple" -> "example"
    text = re.sub(r"-\s*\n\s*", "", text)
    # Replace multiple newlines with two newlines to preserve paragraphs
    text = re.sub(r"\n{3,}", "\n\n", text)
    # Convert lone newlines inside paragraphs to spaces (avoid if preceded by sentence end)
    text = re.sub(r"(?<![\.!?])\n(?!\n)", " ", text)
    # Collapse excessive spaces
    text = re.sub(r"[\t ]{2,}", " ", text)
    return text.strip()


def chunk_by_length(sentences: List[str], max_chars: int = 4000) -> List[str]:
    chunks: List[str] = []
    buf: List[str] = []
    length = 0
    for s in sentences:
        s = s.strip()
        if not s:
            continue
        if length + len(s) + (1 if length else 0) > max_chars:
            if buf:
                chunks.append(" ".join(buf))
            buf = [s]
            length = len(s)
        else:
            buf.append(s)
            length += len(s) + (1 if length else 0)
    if buf:
        chunks.append(" ".join(buf))
    return chunks


class NLP:
    def __init__(self):
        self._summarizer = None
        pass

    def get_summarizer(self):
        if self._summarizer is None and HAS_TRANSFORMERS:
            try:
                self._summarizer = pipeline("summarization", model=settings.summarizer_model)
            except Exception:
                self._summarizer = None
        return self._summarizer

    def _ensure_lang(self, lang: str):
        if lang not in settings.supported_langs:
            raise ValueError(f"Unsupported language: {lang}")

    def summarize(self, text: str, max_tokens: int) -> SummarizeResponse:
        # Normalize common PDF artifacts and whitespace before processing
        text = normalize_text(text)
        summarizer = self.get_summarizer()
        if summarizer is not None:
            result = summarizer(text, max_length=max_tokens, min_length=max(16, max_tokens // 4), do_sample=False)
            return SummarizeResponse(summary=result[0]["summary_text"], model=settings.summarizer_model)

        # Fallback: simple extractive summarization by sentence scoring
        # Split on sentence punctuation or hard line breaks as fallback
        sentences = re.split(r"(?<=[\.!?])\s+|\n+", text.strip())
        if len(sentences) <= 1:
            return SummarizeResponse(summary=text[: max_tokens * 6], model="fallback-extractive")
        # Score words by frequency (excluding stopwords), score sentences by sum of word scores
        words = _basic_tokenize(text)
        freq = {}
        for w in words:
            if w in _STOPWORDS:
                continue
            freq[w] = freq.get(w, 0) + 1
        sent_scores = []
        for s in sentences:
            score = 0
            for w in _basic_tokenize(s):
                if w in _STOPWORDS:
                    continue
                score += freq.get(w, 0)
            sent_scores.append((score, s))
        sent_scores.sort(key=lambda x: x[0], reverse=True)
        # Select top sentences until approx token budget (roughly words)
        budget = max_tokens
        selected = []
        count = 0
        for _, s in sent_scores:
            wc = len(_basic_tokenize(s))
            if count + wc <= budget:
                selected.append(s)
                count += wc
            if count >= budget:
                break
        if not selected:
            selected = [sentences[0]]
        return SummarizeResponse(summary=" ".join(selected), model="fallback-extractive")

    def translate(self, text: str, source: Optional[str], target: str) -> TranslateResponse:
        text = normalize_text(text)
        if not source:
            source = "auto"
        if source != "auto":
            self._ensure_lang(source)
        self._ensure_lang(target)
        # Chunk long text to avoid provider limits and improve quality
        sentences = re.split(r"(?<=[\.!?])\s+|\n+", text.strip())
        chunks = chunk_by_length(sentences, max_chars=4500)
        out_parts: List[str] = []
        translator = GoogleTranslator(source=source, target=target)
        for ch in chunks:
            translated_part = translator.translate(ch)
            out_parts.append(translated_part)
        return TranslateResponse(translation="\n\n".join(out_parts), model="google-translator")


nlp = NLP()

def create_app() -> Flask:
    app = Flask(
        __name__,
        static_folder='../../frontend',
        static_url_path=''
    )
    CORS(app)
    logging.basicConfig(level=getattr(logging, settings.log_level.upper(), logging.INFO))

    @app.route('/')
    def root():
        return send_from_directory(app.static_folder, 'index.html')

    @app.get('/healthcheck')
    def healthcheck():
        return jsonify({"status": "ok", "app": settings.app_name})

    @app.post('/summarize')
    def summarize():
        data = request.get_json(silent=True) or {}
        text = normalize_text((data.get('text') or '').strip())
        max_tokens = int(data.get('max_tokens') or 160)
        if not text:
            return jsonify({"detail": "Text is required"}), 400
        try:
            # Use RAW text for summarization to avoid losing meaning
            out = nlp.summarize(text, max_tokens)
            return jsonify(out.model_dump())
        except Exception as e:
            return jsonify({"detail": str(e)}), 500

    @app.post('/translate')
    def translate():
        data = request.get_json(silent=True) or {}
        text = normalize_text((data.get('text') or '').strip())
        target_lang = data.get('target_lang')
        source_lang = data.get('source_lang')
        if not text:
            return jsonify({"detail": "Text is required"}), 400
        if not target_lang:
            return jsonify({"detail": "target_lang is required"}), 400
        try:
            # Use RAW text for translation so language detection works correctly
            out = nlp.translate(text, source_lang, target_lang)
            return jsonify(out.model_dump())
        except ValueError as e:
            return jsonify({"detail": str(e)}), 400
        except Exception as e:
            return jsonify({"detail": str(e)}), 500

    return app


app = create_app()

if __name__ == '__main__':
    # Runs both API and serves the frontend
    app.run(host='0.0.0.0', port=8000, debug=True)


