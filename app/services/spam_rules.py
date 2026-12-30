"""Free, deterministic rules for the spam check — no model, no network.

The local BERT-tiny classifier mostly reacts to comment length (it flags none
of the comments under 20 characters and most of those over 200), so its verdict
is treated as a *suspicion* only. These rules settle the cases that need no
judgement at all, and decide which of the rest are worth a paid second opinion.

Everything here is a pure function over text, so it is cheap to run on every
comment and easy to test.
"""
from __future__ import annotations

import re
import unicodedata
from functools import lru_cache

from app.models.database_models import OTHER_LANGUAGE_MARKER as _OTHER_LANGUAGE_MARKER

#: The three outcomes of the spam check.
NORMAL = "normal"
SPAM = "spam"
OTHER_LANGUAGE = "other_language"
VALID_LABELS = frozenset({NORMAL, SPAM, OTHER_LANGUAGE})

#: Written into ``CommentAnalysis.spam_model_version`` so a video analysed by an
#: older build is corrected the next time it is analysed. The "-degraded" form
#: records that the AI second opinion was unavailable for that run, so those
#: rows — and only those — are checked again next time.
SPAM_DECISION_VERSION = "rules+bert-tiny+ai-v4"
SPAM_DECISION_VERSION_DEGRADED = "rules+bert-tiny+ai-v4-degraded"

#: Re-exported so callers of this module do not need to reach into the models
#: package for it. See ``database_models`` for why this column is the marker.
OTHER_LANGUAGE_MARKER = _OTHER_LANGUAGE_MARKER

#: Single characters that are real reactions rather than noise.
_KEPT_SINGLE_CHARACTERS = frozenset({"w", "l", "f", "?", "!"})


# --------------------------------------------------------------------------
# Character helpers
# --------------------------------------------------------------------------


def _core_characters(text: str) -> list[str]:
    """Visible characters, with whitespace and combining/format marks removed.

    Emoji carry a variation selector (U+FE0F) and skin-tone modifiers that would
    otherwise make a one-emoji comment look like several characters.
    """
    return [
        ch
        for ch in text.strip()
        if not ch.isspace() and unicodedata.category(ch) not in {"Mn", "Me", "Cf"}
    ]


def _is_emoji(ch: str) -> bool:
    return unicodedata.category(ch) in {"So", "Sk"}


@lru_cache(maxsize=4096)
def _is_latin_letter(ch: str) -> bool:
    try:
        return unicodedata.name(ch).startswith("LATIN")
    except ValueError:
        return False


def _letter_scripts(text: str) -> tuple[int, int]:
    """Return (latin_letters, non_latin_letters)."""
    latin = non_latin = 0
    for ch in text:
        if not ch.isalpha():
            continue
        if _is_latin_letter(ch):
            latin += 1
        else:
            non_latin += 1
    return latin, non_latin


# --------------------------------------------------------------------------
# 1. Free rules
# --------------------------------------------------------------------------


def is_channel_owner(author_channel_id: str | None, video_channel_id: str | None) -> bool:
    """True only when both ids are present and identical."""
    if not author_channel_id or not video_channel_id:
        return False
    return author_channel_id.strip() == video_channel_id.strip()


def is_single_meaningless_character(text: str) -> bool:
    """One lone character that carries no meaning, e.g. "x" or "7".

    Emoji and the handful of real one-character reactions ("W", "L") are kept,
    because losing those would cost the audience a sentiment.
    """
    core = _core_characters(text)
    if len(core) != 1:
        return False
    ch = core[0]
    if _is_emoji(ch):
        return False
    return ch.lower() not in _KEPT_SINGLE_CHARACTERS


def is_mostly_non_latin(text: str, *, min_letters: int = 4, ratio: float = 0.5) -> bool:
    """True when most of the letters are from a non-Latin script.

    Catches Russian, Arabic, Hindi, Chinese and similar without a language
    package. A Latin comment quoting one foreign word stays below the ratio.
    """
    latin, non_latin = _letter_scripts(text)
    total = latin + non_latin
    if total < min_letters:
        return False
    return (non_latin / total) > ratio


def rule_decision(
    *,
    original_text: str,
    processed_text: str,
    author_channel_id: str | None,
    video_channel_id: str | None,
) -> str | None:
    """Settle a comment without any model, or return None to carry on.

    Applied in the order the rules are written down: the channel owner first,
    then meaningless single characters, then non-Latin scripts.
    """
    if is_channel_owner(author_channel_id, video_channel_id):
        return NORMAL

    text = processed_text or original_text or ""
    if is_single_meaningless_character(text):
        return SPAM

    if is_mostly_non_latin(text):
        return OTHER_LANGUAGE

    return None


# --------------------------------------------------------------------------
# 3b. Clear spam signs — read from the ORIGINAL text
# --------------------------------------------------------------------------

# The cleaning step strips URLs before the model ever sees the text, so a link
# is invisible to the classifier. These patterns run on the original comment.
_URL = re.compile(r"(https?://|www\.)\S+", re.IGNORECASE)
_BARE_DOMAIN = re.compile(
    r"\b[\w-]+\.(com|net|org|io|co|ru|info|biz|shop|xyz|link|site|me|ly)\b", re.IGNORECASE
)
_CONTACT = re.compile(
    r"(telegram|whats\s?app|t\.me|wa\.me|viber|signal\s+app|"
    r"\bdm\s+me\b|\bmessage\s+me\b|\bcontact\s+me\b|\binbox\s+me\b|\bhit\s+me\s+up\b)",
    re.IGNORECASE,
)
_PHONE = re.compile(r"\+?\d[\d\s().-]{8,}\d")
_MONEY = re.compile(
    r"(\$\s?\d{2,}|\d+\s?(usd|eur|gbp)\b|\bearn\b[^.]{0,20}\b(week|day|month|online)\b|"
    r"\bmake\s+money\b|\bguaranteed\s+(profit|returns?|income)\b|\bforex\b|"
    r"\binvestment\s+(plan|opportunity)\b|\bcrypto\s+(signals?|expert)\b|"
    r"\bfree\s+(tokens?|coins?|crypto|bitcoin|airdrop|gift\s?cards?)\b|\bairdrop\b)",
    re.IGNORECASE,
)
_PROMO = re.compile(
    r"(check\s+(out\s+)?my\s+(channel|page|profile|bio|link)|visit\s+my\s+(channel|page)|"
    r"\bsub(scribe)?\s+to\s+my\b|\blink\s+in\s+(bio|description)\b|\bpromo\s+code\b|"
    r"\bcheap\s+(followers|subs|views)\b|\bfollow\s+me\s+on\b)",
    re.IGNORECASE,
)
#: A timestamp is never a phone number, and podcast comments are full of them.
_TIMESTAMP = re.compile(r"\b\d{1,2}:\d{2}(:\d{2})?\b")


def has_spam_signal(original_text: str) -> bool:
    """A clear, mechanical sign of advertising or contact bait."""
    text = original_text or ""
    if _URL.search(text) or _BARE_DOMAIN.search(text):
        return True
    if _CONTACT.search(text) or _PROMO.search(text) or _MONEY.search(text):
        return True
    without_timestamps = _TIMESTAMP.sub(" ", text)
    return bool(_PHONE.search(without_timestamps))


# --------------------------------------------------------------------------
# 3c. Possible hidden advert
# --------------------------------------------------------------------------

_PRODUCT = re.compile(
    r"\b(book|e-?book|course|app|program(me)?|method|system|guide|webinar|masterclass|"
    r"coach|mentor|training|bootcamp|test|quiz|supplement)s?\b",
    re.IGNORECASE,
)
_SUCCESS_STORY = re.compile(
    r"(after\s+i\s+(used|read|tried|started|applied)|my\s+(life|reality|mindset|income)\s+"
    r"(changed|shifted|transformed|improved)|changed\s+my\s+life|transformed\s+my\s+life|"
    r"i\s+went\s+from\s+\w+\s+to|it\s+worked\s+for\s+me|\bsince\s+i\s+started\s+using\b)",
    re.IGNORECASE,
)
_CALL_TO_ACTION = re.compile(
    r"(you\s+(should|must|need\s+to)\s+(try|read|get|buy|check|watch)|"
    r"\b(read|try|get)\s+(this|it)\b[^.]{0,30}\b(before|now|today)\b|"
    r"before\s+you\s+waste|\bhighly\s+recommend\b[^.]{0,30}|\bmust[- ]read\b|\btrust\s+me,?\s+(try|read|get)\b)",
    re.IGNORECASE,
)


def looks_like_hidden_ad(text: str) -> bool:
    """A named book/course/app sold through a personal success story.

    Requires a product *and* either the story or the push to try it, so an
    ordinary "which book did you mean?" question is left alone.
    """
    body = text or ""
    if not _PRODUCT.search(body):
        return False
    return bool(_SUCCESS_STORY.search(body) or _CALL_TO_ACTION.search(body))


# --------------------------------------------------------------------------
# 3d. Latin text that is probably not English
# --------------------------------------------------------------------------

_WORD = re.compile(r"[A-Za-zÀ-ÿ']+")

_ENGLISH_WORDS = frozenset(
    """a an the and or but if so not no yes this that these those there here it its is are was were
    be been being am do does did done have has had having i you he she we they me him her us them my
    your his our their of to in on at for with from about into over after before between without
    what when where which who whom why how all any both each few more most other some such only own
    same than too very can will just should now would could may might must shall get got go going
    gone make made say said see saw seen know knew think thought like love great good best really
    thank thanks please episode podcast video comment guest host interview question answer people
    time year day work life world part point way thing lot much many well also even still back
    because while though through again always never ever every let us out up down off then once""".split()
)

#: Function words from the languages that actually show up in these comment
#: sets (Spanish, German, Dutch, French, Portuguese, Italian, Roman Urdu/Hindi).
#: Two or more of them is a strong hint that the comment is not English.
_FOREIGN_WORDS = frozenset(
    """el la los las un una y de del por para con sin muy eso este esta pero como mas más qué cómo
    gracias hola nada todo siempre
    der die das den dem ein eine und oder aber nicht sehr auch noch schon dieses diese dieser ist
    sind war vielen dank fuer für mit wirklich immer alles
    het een van zijn niet maar heel erg veel geweldige aflevering heb geleerd ook nog altijd
    le les des du et ou pas très avec sans pour dans cette merci beaucoup toujours
    um uma os as e ou não muito com sem obrigado sempre
    il lo gli una e di da per con non molto grazie sempre
    hai hain tha thi the ka ki ke ko se me mein aur bhi nahi nahin kya bohat bahut bhai yaar
    zabardast mazaa aa gaya kar sun acha accha shukriya""".split()
)


def _words(text: str) -> list[str]:
    return [w.lower() for w in _WORD.findall(text or "")]


def probably_not_english(text: str, *, min_words: int = 4) -> bool:
    """A cheap local guess, with no extra package, for Latin-script text.

    Two independent signals, because either alone is unreliable on the short,
    oddly written text comments are made of:

    * two or more function words from another language, with little English; or
    * a long enough comment with almost no English function words at all.

    English text that borrows a foreign greeting keeps its high English share
    and is left alone — in doubt the comment is treated as English.
    """
    words = _words(text)
    if len(words) < min_words:
        return False

    english_hits = sum(1 for w in words if w in _ENGLISH_WORDS)
    foreign_hits = sum(1 for w in words if w in _FOREIGN_WORDS)
    english_ratio = english_hits / len(words)

    if foreign_hits >= 2 and english_ratio < 0.5:
        return True
    return len(words) >= 9 and english_ratio < 0.2


#: Pieces of a comment that are not words in any language, so they must not be
#: counted when deciding whether a comment has enough words to judge.
_NOT_A_WORD = re.compile(
    r"(https?://\S+|www\.\S+|\b[\w-]+\.(?:com|net|org|io|co|ru|info|biz|shop|xyz|link|site|me|ly)\b"
    r"|@[\w.-]+|\b\d{1,2}:\d{2}(?::\d{2})?\b)",
    re.IGNORECASE,
)


def _real_words(text: str) -> list[str]:
    """The words of a comment, ignoring the noise around them.

    Emoji and bare numbers fall out with ``_WORD`` itself; links, @mentions and
    timestamps have to be removed first, or "youtube.com" would read as two
    words and a comment of nothing but timestamps would look like a sentence.
    """
    return _words(_NOT_A_WORD.sub(" ", text or ""))


def barely_any_english(
    text: str, *, min_words: int = 3, max_english_hits: int = 1, max_english_ratio: float = 0.25
) -> bool:
    """Latin-script text with real words but almost no common English ones.

    The foreign-word list above can only carry the languages someone thought
    to add, so it misses short comments like "Sabia que ele canta muito bem".
    This looks at the other side of the same question — how much *English* is
    there — which needs no list per language.

    It decides nothing on its own: a comment this flags is sent to the AI,
    which alone says whether it is another language. That is why the bar is
    low: names and slang ("Elon Musk legend") are flagged too and simply come
    back as normal.
    """
    words = _real_words(text)
    if len(words) < min_words:
        return False
    english_hits = sum(1 for w in words if w in _ENGLISH_WORDS)
    if english_hits > max_english_hits:
        return False
    return (english_hits / len(words)) < max_english_ratio


def needs_language_check(text: str) -> bool:
    """True when the AI should be asked which language this comment is in."""
    return probably_not_english(text) or barely_any_english(text)


# --------------------------------------------------------------------------
# Which comments are worth a second opinion
# --------------------------------------------------------------------------


def needs_ai_review(*, model_suspects: bool, original_text: str, processed_text: str) -> bool:
    """True for the comments listed under step 3 of the spam check."""
    if model_suspects:
        return True
    if has_spam_signal(original_text):
        return True
    if looks_like_hidden_ad(original_text):
        return True
    return needs_language_check(processed_text or original_text)


# --------------------------------------------------------------------------
# Reading the stored result back
# --------------------------------------------------------------------------


def is_other_language(analysis) -> bool:
    """True when a stored ``CommentAnalysis`` row is an other-language comment."""
    if analysis is None:
        return False
    return getattr(analysis, "sentiment_model_version", None) == OTHER_LANGUAGE_MARKER
