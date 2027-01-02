"""Redaction and scanning rules for the AI history.

redact() is applied to the items fetched from GitHub after the archive
version (fetch_post_archive.py), using the archive's own replacement labels,
so pending items read like archived ones.

scan() is run over every file this folder publishes, before each push
(check_history.py). It flags anything that looks like a credential, a private
link, or a personal detail beyond a name or GitHub handle, for a person to
look at. Flags it confirms are redacted through redactions.tsv, which the
build applies and the record lists.
"""

import re

# Same labels as the Zenodo archive's redaction ("[REDACTED e-mail address]" ...).
RULES = [
    ("credential", re.compile(
        r"(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,}"
        r"|sk-ant-[A-Za-z0-9_\-]{20,}|sk-[A-Za-z0-9]{32,}|AKIA[0-9A-Z]{16}"
        r"|xox[baprs]-[A-Za-z0-9-]{10,}"
        r"|-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----)")),
    ("credential assignment", re.compile(
        r"(?i)(?:email_token|access_token|api_key|apikey|password|passwd|secret)"
        r"=[A-Za-z0-9%._\-]{12,}")),
    ("e-mail address", re.compile(
        r"(?<![\w.@-])[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}(?![\w-])")),
    ("share link", re.compile(
        r"https?://(?:[\w-]+\.)*(?:box\.com/s/|sharepoint\.com/|1drv\.ms/"
        r"|onedrive\.live\.com/|drive\.google\.com/|docs\.google\.com/"
        r"|dropbox\.com/(?:s|scl)/|app\.clipchamp\.com/)[^\s)\]>\"']*")),
    ("phone number", re.compile(
        r"(?<!\d)(?:\+1[ .-]?)?\(?\d{3}\)?[ .-]\d{3}[ .-]\d{4}(?!\d)")),
]

KEEP_EMAIL = re.compile(r"(?i)@(?:users\.noreply\.github\.com|anthropic\.com)$")


def redact(text):
    """Replace credentials, e-mail addresses, share links and phone numbers."""
    if not text:
        return text
    for label, rx in RULES:
        def sub(m, label=label):
            if label == "e-mail address" and KEEP_EMAIL.search(m.group(0)):
                return m.group(0)
            return f"[REDACTED {label}]"
        text = rx.sub(sub, text)
    return text


# Extra patterns that are only flagged for review, not redacted automatically.
FLAG_ONLY = [
    ("private-host link", re.compile(
        r"https?://[^\s)\]>\"']*(?:\.ts\.net|tailscale|zoom\.us/j|teams\.microsoft\.com"
        r"|/actions/artifacts/|agent-staging|slack\.com/archives|overleaf\.com|notion\.so"
        r"|loom\.com/share|figma\.com|box\.com|secure-platform\.com|wetransfer)[^\s)\]>\"']*", re.I)),
    ("other-repo link", re.compile(
        r"https?://github\.com/(?!sparks-baird/matsci-opt-benchmarks\b)"
        r"[\w.-]+/[\w.-]+", re.I)),
    ("IP address", re.compile(r"(?<![\w.])(?:\d{1,3}\.){3}\d{1,3}(?![\w.])")),
    ("cluster path", re.compile(r"(?:/fslhome|/fslgroup|/nobackup|/grphome|/home/(?!runner\b)[a-z][\w.-]*)/[^\s)\]>\"'`]*")),
    ("street or room address", re.compile(
        r"(?i)\b\d{2,5}[A-Z]?\s+(?:EB|CTB|WIDB|N\s+\d+|S\s+\d+|E\s+\d+|W\s+\d+)\b")),
]


def scan(text):
    """Yield (label, match) for every span a person should look at."""
    for label, rx in RULES + FLAG_ONLY:
        for m in rx.finditer(text or ""):
            s = m.group(0)
            if label == "e-mail address" and KEEP_EMAIL.search(s):
                continue
            yield label, s


# Redactions this history adds to the archive's own (see redactions.tsv). They
# are applied to every text the build publishes, and the checks apply the same
# rules before comparing prompt text with the archive.
_EXTRA = None


def extra_rules():
    global _EXTRA
    if _EXTRA is None:
        import csv
        import os
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "redactions.tsv")
        _EXTRA = []
        with open(path, encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh, delimiter="\t"):
                _EXTRA.append((re.compile(row["pattern"]), row["replacement"], row["reason"],
                               row.get("key") or ""))
    return _EXTRA


def apply_extra(text):
    """Apply redactions.tsv to a text; returns the text unchanged if nothing matches."""
    if not text:
        return text
    for rx, rep, *_ in extra_rules():
        text = rx.sub(rep, text)
    return text


def count_extra(text):
    """How many times each rule of redactions.tsv matches a text, by the rule's key."""
    out = {}
    for rx, _, _, key in extra_rules():
        out[key] = out.get(key, 0) + len(rx.findall(text or ""))
    return out
