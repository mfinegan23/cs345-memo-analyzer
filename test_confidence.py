"""Offline tests for confidence.py (no Azure needed): python3 test_confidence.py"""
import os, tempfile
import confidence as c

def fake_result(lang, conf, words=None, transcript="hello world"):
    return {"transcript": transcript, "language": lang, "confidence": conf,
            "words": words or [{"word": "hello", "confidence": conf}, {"word": "world", "confidence": conf}]}

def test_retry_improves():
    calls = []
    def fn(path, lang):
        calls.append(lang); return fake_result(lang, 0.70 if lang == "en-US" else 0.88)
    best, d, att = c.run_with_retry(fn, "x.wav", threshold=0.85, languages=["en-GB"], enabled=True)
    assert calls == ["en-US", "en-GB"] and best["language"] == "en-GB"
    assert d["retried"] and d["final_confidence"] == 0.88 and d["gain"] == 0.18 and d["chosen_attempt"] == 1

def test_no_retry_when_confident():
    calls = []
    def fn(path, lang):
        calls.append(lang); return fake_result(lang, 0.90)
    best, d, _ = c.run_with_retry(fn, "x.wav", threshold=0.85, languages=["en-GB"], enabled=True)
    assert calls == ["en-US"] and not d["retried"] and d["gain"] == 0

def test_keep_first_when_retry_is_worse():
    def fn(path, lang): return fake_result(lang, 0.80 if lang == "en-US" else 0.60)
    best, d, _ = c.run_with_retry(fn, "x.wav", threshold=0.85, languages=["en-GB"], enabled=True)
    assert best["language"] == "en-US" and d["retried"] and d["gain"] == 0 and d["chosen_attempt"] == 0

def test_retry_failure_keeps_first():
    def fn(path, lang):
        if lang != "en-US": raise RuntimeError("boom")
        return fake_result(lang, 0.7)
    best, d, att = c.run_with_retry(fn, "x.wav", threshold=0.85, languages=["en-GB"], enabled=True)
    assert best["language"] == "en-US" and att[1]["result"] is None and d["attempts"][1]["confidence"] is None

def test_disabled():
    calls = []
    def fn(path, lang): calls.append(lang); return fake_result(lang, 0.5)
    c.run_with_retry(fn, "x.wav", threshold=0.85, languages=["en-GB"], enabled=False)
    assert calls == ["en-US"]

def test_locate_low_confidence_and_privacy():
    redacted = ("Hi, I have a question about my bill. My phone number is ******** and my e-mail is "
                "*********************. Could you please tell me when my next payment is due?")
    sentences = [{"text": "Hi, I have a question about my bill. "},
                 {"text": "My phone number is ******** and my e-mail is *********************. "},
                 {"text": "Could you please tell me when my next payment is due?"}]
    spoken = ("hi i have a question about my bill my phone number is five five five zero one four two "
              "and my e mail is jordan lee at example dot com could you please tell me when my next "
              "payment is due").split()
    low = {"question", "bill", "five", "payment", "jordan"}
    words = [{"word": w, "confidence": 0.5 if w in low else 0.9} for w in spoken]
    r = c.locate_low_confidence(words, redacted, sentences, threshold=0.70)
    shown = [w["text"] for w in r["words"]]
    assert "question" in shown and "bill" in shown and "payment" in shown
    assert all("*" not in t for t in shown)                  # masked text is never exposed
    assert "five" not in shown and "jordan" not in shown      # spoken digits / redacted name: counted, not shown
    assert r["count"] == 7                                    # question, bill, 3x five, jordan, payment
    for k, spans in enumerate(r["by_sentence"]):              # spans point at the right characters
        for s, e in spans:
            assert sentences[k]["text"][s:e] in shown
    assert r["by_sentence"][0] and r["by_sentence"][2] and not r["by_sentence"][1]

def test_sqlite_log_and_stats():
    path = os.path.join(tempfile.mkdtemp(), "t.db")
    log = c.ConfidenceLog(path)
    assert log.stats()["message"] == "No transcriptions yet"
    def fn(p, lang): return fake_result(lang, 0.70 if lang == "en-US" else 0.88)
    best, d, att = c.run_with_retry(fn, "x.wav", threshold=0.85, languages=["en-GB"], enabled=True)
    log.log_call(d, att, "m4a", 17.9, threshold=0.90)
    best, d, att = c.run_with_retry(lambda p, l: fake_result(l, 0.92), "x.wav", threshold=0.85,
                                    languages=["en-GB"], enabled=True)
    log.log_call(d, att, "wav", 10.0, threshold=0.90)
    s = log.stats()
    assert s["total_transcriptions"] == 2 and s["retried_calls"] == 1 and s["retry_rate"] == 0.5
    assert s["retries_that_improved"] == 1 and s["avg_gain_when_retried"] == 0.18
    assert s["final_language_counts"] == {"en-GB": 1, "en-US": 1}
    assert s["calls_with_low_conf_words"] == 1               # first call: chosen en-GB words score 0.88, below 0.90
    import sqlite3
    cols = [r[1] for t in ("calls", "attempts", "word_scores")
            for r in sqlite3.connect(path).execute(f"PRAGMA table_info({t})")]
    assert not any("text" in x or x == "word" for x in cols)  # no transcript text is stored

if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("PASS", name)
