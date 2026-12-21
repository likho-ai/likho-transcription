"""Text cleanup applied to every transcript line.

A speech model sometimes gets stuck and repeats a phrase over and over ("theek hai ji, theek
hai ji, theek hai ji, ..."). collapse_repeats() trims such runs while leaving natural
repetition ("haan haan", "theek hai theek hai") alone.

Whisper also writes lines nobody said, learnt from video subtitles: "सब्सक्राइब कर दो",
"thanks for watching". is_invented() recognises them, and a line the model itself rates as
probably not speech.
"""

import re

MAX_PHRASE_WORDS = 8
_PUNCTUATION = ",.?!;:\"'।॥"  # ASCII marks and the Devanagari danda

# Whisper's own skip rule: probably silence, and not decoded with confidence either.
NO_SPEECH_PROBABILITY = 0.6
LOW_AVERAGE_LOGPROB = -1.0
# A short line built around a video outro is an invention: calls do not ask anyone to subscribe.
STOCK_LINE_WORDS = 8
ECHO_SECONDS = 5.0  # a stretch of glossary words alone this long is the prompt repeated back
_STOCK = re.compile(
    r"subscribe|सब्सक्राइब|सबस्क्राइब|thanks? (you )?for watching|देखने के लिए (धन्यवाद|शुक्रिया)"
    r"|like,? (and )?share|लाइक,? (और )?शेयर|बेल आइकन|bell icon",
    re.IGNORECASE,
)


def is_invented(text: str, no_speech_prob: float = 0.0, avg_logprob: float = 0.0) -> bool:
    """True for a line the model most likely made up rather than heard."""
    if no_speech_prob > NO_SPEECH_PROBABILITY and avg_logprob < LOW_AVERAGE_LOGPROB:
        return True
    return is_stock_line(text)


def is_stock_line(text: str) -> bool:
    """True for a short line built around a video outro ("सब्सक्राइब कर दो", "thanks for watching").

    The model writes one over real speech too ("हेलो हेलो हेलो सब्सक्राइब" for the first ten seconds of a
    call), so the engine decodes such a stretch once more before leaving it out.
    """
    return len(text.split()) <= STOCK_LINE_WORDS and _STOCK.search(text) is not None


def echoes_hotwords(text: str, hotwords: str | None, seconds: float) -> bool:
    """True for a long stretch that is nothing but the hotword prompt's names, two or more of them.

    On weak audio Whisper repeats the prompt it was given ("प्लस प्लस", "पिनकोड, लैंडमार्क") instead of
    speech. One name alone ("ओटीपी", "कैश ऑन डिलीवरी") may be a real answer between pauses, so it is
    kept; a list of names, or one name said again and again, over five seconds is an echo.
    """
    if not hotwords or seconds < ECHO_SECONDS:
        return False
    terms = {tuple(_normalise(w) for w in term.split()) for term in hotwords.split(",") if term.strip()}
    words = {w for term in terms for w in term}
    tokens = [w for w in (_normalise(t) for t in text.split()) if w]
    if len(tokens) < 2 or any(token not in words for token in tokens):
        return False
    names, i = 0, 0
    longest = max(len(term) for term in terms)
    while i < len(tokens):
        size = next((n for n in range(min(longest, len(tokens) - i), 0, -1) if tuple(tokens[i : i + n]) in terms), 0)
        # A glossary word outside a whole name (e.g. the "प्लस" of "हल्दी प्लस") is the prompt in pieces.
        i += size or 1
        names += 1
    return names >= 2


def _normalise(token: str) -> str:
    return token.strip(_PUNCTUATION).lower()


def _is_periodic(phrase: list[str]) -> bool:
    """True when the phrase is itself a shorter unit repeated ("ji ji", "a b a b")."""
    n = len(phrase)
    return any(n % d == 0 and phrase == phrase[:d] * (n // d) for d in range(1, n))


def collapse_repeats(text: str) -> str:
    """Collapse a word repeated 4+ times in a row to 2, and a phrase repeated 3+ times to 1."""
    tokens = text.split()
    norm = [_normalise(t) for t in tokens]
    out: list[str] = []
    i = 0
    while i < len(tokens):
        for n in range(min(MAX_PHRASE_WORDS, len(tokens) - i), 0, -1):  # longest phrase first
            phrase = norm[i : i + n]
            if _is_periodic(phrase):
                continue  # let the shorter unit handle it
            repeats = 1
            while norm[i + repeats * n : i + (repeats + 1) * n] == phrase:
                repeats += 1
            keep, limit = (2, 4) if n == 1 else (1, 3)
            if repeats >= limit:
                out.extend(tokens[i : i + keep * n])
                i += repeats * n
                break
        else:
            out.append(tokens[i])
            i += 1
    return " ".join(out)
