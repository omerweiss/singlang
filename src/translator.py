"""
Maps spoken words to ISL signs.

Strategy (in priority order for each word):
  1. Direct Hebrew lookup in the dictionary — exact or normalized match
  2. Direct English lookup (via translation index)
  3. Claude synonym — for words with no direct sign, Claude picks the
     closest available dictionary word that carries the same meaning
  4. Skip — stop-words and untranslatable words are dropped

This word-by-word approach preserves per-word timing and maximises
sign coverage (unlike the previous single-pass gloss approach).
"""
import os
import re
from typing import Dict, List, Optional, Tuple, TYPE_CHECKING

if TYPE_CHECKING:
    from .isl_dictionary import ISLDictionary
    from .transcriber import WordTiming

# Words always skipped — no ISL sign needed
_STOP = frozenset({
    # Hebrew
    "את", "של", "לא", "כי", "או", "על", "עם", "אל", "כן",
    "הוא", "היא", "הם", "הן", "אני", "אתה", "אנחנו", "אתם",
    # English
    "a", "an", "the", "is", "are", "am", "was", "were",
    "be", "been", "being", "do", "does", "did",
    "have", "has", "had", "will", "would", "shall",
    "should", "may", "might", "must", "can", "could",
    "to", "of", "in", "on", "at", "by", "for", "with", "from",
    "and", "or", "but", "so", "that", "this",
    "i", "you", "he", "she", "we", "they", "it",
})

# Hebrew prefixes that attach to words (ב, ל, ה, ו, מ, כ, ש)
_HEB_PREFIX = re.compile(r"^[בלהומכש](.{2,})$")


def _strip_prefix(word: str) -> Optional[str]:
    """Return word without a common Hebrew single-letter prefix, or None."""
    m = _HEB_PREFIX.match(word)
    return m.group(1) if m else None


def _lookup_with_fallbacks(
    word: str, dictionary: "ISLDictionary"
) -> Tuple[Optional[str], Optional[int]]:
    """
    Try to find a sign for *word*.
    Returns (hebrew_sign_word, sign_id) or (None, None).
    """
    # 1. Direct Hebrew
    ids = dictionary.lookup_hebrew(word)
    if ids:
        return word, ids[0]

    # 2. Hebrew without prefix
    stripped = _strip_prefix(word)
    if stripped:
        ids = dictionary.lookup_hebrew(stripped)
        if ids:
            return stripped, ids[0]

    # 3. English lookup
    ids = dictionary.lookup_english(word)
    if ids:
        # find the Hebrew word that owns this ID
        for hw, hids in dictionary._groups.items():
            if any(i in ids for i in hids):
                return hw, ids[0]

    return None, None


def _claude_synonyms(
    unknowns: List[str],
    dictionary: "ISLDictionary",
) -> Dict[str, str]:
    """
    Ask Claude to map each unknown word to the closest Hebrew word
    that EXISTS in the ISL dictionary.  Returns {unknown → hebrew_sign_word}.
    """
    try:
        import anthropic
    except ImportError:
        return {}

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        return {}

    # Build a rich, categorised sample of available words for Claude
    available = dictionary.available_hebrew_words()

    # Give Claude the full list (trimmed of parenthetical notes)
    clean = [re.sub(r"\s*\(.*?\)", "", w).strip() for w in available]
    clean = sorted(set(w for w in clean if w))
    word_list = ", ".join(clean[:600])

    unknown_str = "\n".join(f"- {w}" for w in unknowns)

    prompt = (
        "You are an Israeli Sign Language (ISL) expert.\n\n"
        "For each word in the INPUT LIST, find the single best matching word "
        "from the ISL DICTIONARY below. Rules:\n"
        "1. Match by MEANING, not spelling\n"
        "2. The output word MUST exist verbatim in the ISL dictionary list\n"
        "3. Prefer concrete nouns and action verbs over pronouns/articles\n"
        "4. If there is truly no reasonable match, output the word 'SKIP'\n"
        "5. Return ONLY a JSON object: {\"input_word\": \"dictionary_word\", ...}\n\n"
        f"ISL DICTIONARY (partial):\n{word_list}\n\n"
        f"INPUT LIST:\n{unknown_str}\n\n"
        "JSON output:"
    )

    client = anthropic.Anthropic(api_key=api_key)
    msg = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=2048,
        messages=[{"role": "user", "content": prompt}],
    )
    raw = msg.content[0].text.strip()
    raw = re.sub(r"^```[a-z]*\n?", "", raw)
    raw = re.sub(r"\n?```$", "", raw)

    try:
        mapping = json_loads_safe(raw)
    except Exception:
        return {}

    result = {}
    for unk, syn in mapping.items():
        syn = syn.strip()
        if syn and syn.upper() != "SKIP":
            ids = dictionary.lookup(syn)
            if ids:
                result[unk] = syn
    return result


def json_loads_safe(text: str) -> dict:
    import json
    # Try direct parse
    try:
        return json.loads(text)
    except Exception:
        pass
    # Extract first {...}
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if m:
        return json.loads(m.group())
    return {}


# ── Public API ────────────────────────────────────────────────────────────────

def map_to_signs(
    word_timings: List["WordTiming"],
    dictionary: "ISLDictionary",
    use_claude: bool = True,
) -> List["WordTiming"]:
    """
    Return a filtered list of WordTiming where each .word is a Hebrew sign
    word present in the ISL dictionary.

    - Stop-words are dropped
    - Each spoken word is looked up directly first
    - Remaining unknowns are batch-resolved via Claude
    - Original timestamps are preserved
    """
    from .transcriber import WordTiming

    signed: List[WordTiming]    = []   # directly matched
    unknown_wts: List[WordTiming] = [] # need Claude

    for wt in word_timings:
        clean_word = re.sub(r"[^\w֐-׿]+", "", wt.word).strip()
        if not clean_word or clean_word.lower() in _STOP:
            continue

        sign_word, _ = _lookup_with_fallbacks(clean_word, dictionary)
        if sign_word:
            signed.append(WordTiming(word=sign_word, start=wt.start, end=wt.end))
        else:
            unknown_wts.append(WordTiming(word=clean_word, start=wt.start, end=wt.end))

    # Batch Claude for unknowns
    if unknown_wts and use_claude and os.environ.get("ANTHROPIC_API_KEY"):
        unique_unknowns = list({wt.word for wt in unknown_wts})
        print(f"[translator] Asking Claude to resolve {len(unique_unknowns)} unknown words …")
        synonyms = _claude_synonyms(unique_unknowns, dictionary)
        for wt in unknown_wts:
            syn = synonyms.get(wt.word)
            if syn:
                signed.append(WordTiming(word=syn, start=wt.start, end=wt.end))

    # Sort back into timeline order
    signed.sort(key=lambda x: x.start)

    found    = len(signed)
    total    = len(word_timings)
    skipped  = total - len(unknown_wts) - found
    print(
        f"[translator] {found}/{total} words mapped to signs "
        f"({len(unknown_wts) - (len(unknown_wts) - (len(signed) - (total - len(unknown_wts) - skipped)))} via Claude, "
        f"{total - len(unknown_wts) - skipped} direct)"
    )
    return signed
