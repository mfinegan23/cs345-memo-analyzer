"""Part H, Option 2: confidence-aware retry pipeline.

* Word level: any word below WORD_THRESHOLD (0.70) is located in the REDACTED
  transcript so the UI can highlight it.
* Call level: if the overall confidence is below RETRY_THRESHOLD (0.85) the
  audio is re-submitted to Azure Speech with another language model hint
  (default en-GB) and the better transcript is kept.
* Every confidence score and every retry decision is written to a local SQLite
  database, and GET /stats returns aggregates.

PRIVACY RULE (same as the rest of the app): this module never stores or returns
raw transcript text. The database holds numbers and language codes only. The
words returned for highlighting are taken from the REDACTED text, so masked
personal details are never exposed. No Azure imports here, so it is testable
offline.
"""
import os
import re
import sqlite3
import tempfile
import threading
import time

WORD_THRESHOLD = float(os.environ.get("WORD_CONF_THRESHOLD", "0.70"))
RETRY_THRESHOLD = float(os.environ.get("STT_RETRY_THRESHOLD", "0.85"))
RETRY_LANGUAGES = [x.strip() for x in os.environ.get("STT_RETRY_LANGUAGES", "en-GB").split(",") if x.strip()]
RETRY_ENABLED = os.environ.get("STT_RETRY", "1") != "0"   # set STT_RETRY=0 to switch retries off


# ------------------------------------------------------------------ retry
def run_with_retry(transcribe_fn, wav_path, primary="en-US", threshold=None,
                   languages=None, enabled=None):
    """Transcribe, and retry with other language hints when confidence is low.

    transcribe_fn(wav_path, language) must return a dict with transcript,
    confidence and words (as transcribe_wav does).
    Returns (best_result, decision, attempts). `decision` is safe to return in
    an API response; `attempts` also carries per-word scores, for the database.
    A failed retry never breaks the call: the first result is kept.
    """
    threshold = RETRY_THRESHOLD if threshold is None else threshold
    languages = RETRY_LANGUAGES if languages is None else languages
    enabled = RETRY_ENABLED if enabled is None else enabled

    first = transcribe_fn(wav_path, primary)
    attempts = [{"language": primary, "result": first}]
    best, best_i = first, 0
    if enabled and first["transcript"].strip() and first["confidence"] < threshold:
        for lang in languages:
            if lang == primary:
                continue
            try:
                alt = transcribe_fn(wav_path, lang)
            except Exception:                       # keep the first result
                attempts.append({"language": lang, "result": None})
                continue
            attempts.append({"language": lang, "result": alt})
            if alt["transcript"].strip() and alt["confidence"] > best["confidence"]:
                best, best_i = alt, len(attempts) - 1
            if best["confidence"] >= threshold:
                break

    decision = {
        "enabled": enabled,
        "threshold": threshold,
        "retried": len(attempts) > 1,
        "initial_language": primary,
        "initial_confidence": first["confidence"],
        "final_language": best["language"],
        "final_confidence": best["confidence"],
        "gain": round(best["confidence"] - first["confidence"], 3),
        "chosen_attempt": best_i,
        "attempts": [{"language": a["language"],
                      "confidence": (a["result"]["confidence"] if a["result"] else None)}
                     for a in attempts],
    }
    return best, decision, attempts


# --------------------------------------------------- word-level highlighting
_TOKEN = re.compile(r"[A-Za-z0-9'\u2019]+|\*+")


def _norm(s):
    return re.sub(r"[^a-z0-9']", "", s.lower().replace("\u2019", "'"))


def locate_low_confidence(words, redacted_text, sentences, threshold=None, window=4):
    """Find words below `threshold` inside the redacted transcript.

    Speech returns lexical words ("five five five") while the transcript shows
    display text ("555-0142"), so alignment is best effort: words are matched
    in order against the redacted tokens within a small window. Words that
    cannot be matched (spoken digits, redacted text) are counted but not
    highlighted. Returns:
      count        low-confidence words found by Speech
      words        [{"text": <token from the redacted text>, "confidence": c}]
      by_sentence  one list of [start, end] character spans per sentence
    """
    threshold = WORD_THRESHOLD if threshold is None else threshold
    tokens = [(m.start(), m.end(), m.group()) for m in _TOKEN.finditer(redacted_text)]
    starts, pos = [], 0
    for s in sentences:
        i = redacted_text.find(s["text"], pos)
        if i < 0:
            i = pos
        starts.append(i)
        pos = i + len(s["text"])
    by_sentence = [[] for _ in sentences]

    shown, count, ptr = [], 0, 0
    for w in words:
        c = w.get("confidence")
        wn = _norm(w.get("word", ""))
        idx = None
        if wn:
            for j in range(ptr, min(ptr + window, len(tokens))):
                if tokens[j][2][0] != "*" and _norm(tokens[j][2]) == wn:
                    idx = j
                    break
        if idx is not None:
            ptr = idx + 1
        if c is not None and c < threshold:
            count += 1
            if idx is not None and sentences:
                s0, e0, txt = tokens[idx]
                k = 0
                for n in range(len(sentences) - 1, -1, -1):
                    if s0 >= starts[n]:
                        k = n
                        break
                by_sentence[k].append([s0 - starts[k], e0 - starts[k]])
                shown.append({"text": txt, "confidence": round(c, 2)})
    return {"count": count, "words": shown, "by_sentence": by_sentence}


# ----------------------------------------------------------------- SQLite
class ConfidenceLog:
    """Local SQLite log. Default path is the OS temp dir, which is writable on
    App Service and resets when the container restarts (a 'session')."""

    def __init__(self, path=None):
        self.path = path or os.environ.get("STT_DB_PATH") or os.path.join(
            tempfile.gettempdir(), "stt_confidence.db")
        self._lock = threading.Lock()
        with self._lock, sqlite3.connect(self.path, timeout=10) as c:
            c.executescript("""
            CREATE TABLE IF NOT EXISTS calls (
              id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, audio_format TEXT,
              duration_seconds REAL, retried INTEGER, initial_language TEXT,
              initial_confidence REAL, final_language TEXT, final_confidence REAL,
              gain REAL, word_count INTEGER, low_conf_count INTEGER);
            CREATE TABLE IF NOT EXISTS attempts (
              call_id INTEGER, attempt INTEGER, language TEXT, confidence REAL,
              word_count INTEGER, low_conf_count INTEGER, chosen INTEGER);
            CREATE TABLE IF NOT EXISTS word_scores (
              call_id INTEGER, attempt INTEGER, idx INTEGER, confidence REAL);
            """)

    def log_call(self, decision, attempts, audio_format, duration_seconds,
                 threshold=None):
        threshold = WORD_THRESHOLD if threshold is None else threshold

        def low(res):
            return sum(1 for w in res["words"]
                       if w.get("confidence") is not None and w["confidence"] < threshold)

        chosen_i = decision["chosen_attempt"]
        best = attempts[chosen_i]["result"]
        with self._lock, sqlite3.connect(self.path, timeout=10) as c:
            cur = c.execute(
                "INSERT INTO calls (ts, audio_format, duration_seconds, retried, initial_language,"
                " initial_confidence, final_language, final_confidence, gain, word_count, low_conf_count)"
                " VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime()), audio_format, duration_seconds,
                 int(decision["retried"]), decision["initial_language"], decision["initial_confidence"],
                 decision["final_language"], decision["final_confidence"], decision["gain"],
                 len(best["words"]), low(best)))
            cid = cur.lastrowid
            for n, a in enumerate(attempts):
                r = a["result"]
                if not r:
                    c.execute("INSERT INTO attempts VALUES (?,?,?,?,?,?,?)",
                              (cid, n, a["language"], None, None, None, 0))
                    continue
                c.execute("INSERT INTO attempts VALUES (?,?,?,?,?,?,?)",
                          (cid, n, a["language"], r["confidence"], len(r["words"]), low(r),
                           int(n == chosen_i)))
                c.executemany("INSERT INTO word_scores VALUES (?,?,?,?)",
                              [(cid, n, i, w.get("confidence")) for i, w in enumerate(r["words"])])
        return cid

    def stats(self):
        with self._lock, sqlite3.connect(self.path, timeout=10) as c:
            n, = c.execute("SELECT COUNT(*) FROM calls").fetchone()
            if not n:
                return {"message": "No transcriptions yet"}
            r = c.execute("""SELECT SUM(retried), AVG(initial_confidence), AVG(final_confidence),
                MIN(final_confidence), MAX(final_confidence), SUM(low_conf_count > 0),
                AVG(low_conf_count), SUM(low_conf_count), SUM(word_count), MIN(ts)
                FROM calls""").fetchone()
            retried, avg_i, avg_f, mn, mx, with_low, avg_low, sum_low, sum_words, since = r
            retried = retried or 0
            g = c.execute("SELECT AVG(gain), SUM(gain > 0) FROM calls WHERE retried = 1").fetchone()
            langs = dict(c.execute("SELECT final_language, COUNT(*) FROM calls GROUP BY final_language"))
        return {
            "total_transcriptions": n,
            "since": since,
            "avg_initial_confidence": round(avg_i, 3),
            "avg_final_confidence": round(avg_f, 3),
            "min_final_confidence": round(mn, 3),
            "max_final_confidence": round(mx, 3),
            "retried_calls": retried,
            "retry_rate": round(retried / n, 3),
            "retries_that_improved": int(g[1] or 0),
            "avg_gain_when_retried": round(g[0], 3) if g[0] is not None else None,
            "calls_with_low_conf_words": int(with_low or 0),
            "avg_low_conf_words_per_call": round(avg_low, 2),
            "low_conf_word_share": round(sum_low / sum_words, 3) if sum_words else 0.0,
            "final_language_counts": langs,
            "thresholds": {"word": WORD_THRESHOLD, "retry": RETRY_THRESHOLD,
                           "retry_languages": RETRY_LANGUAGES, "retry_enabled": RETRY_ENABLED},
        }
