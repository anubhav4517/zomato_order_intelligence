"""Output guardrail: mask personal data and remove links to domains that are not allowed."""
import re

ALLOWED_DOMAINS = {"zomato.com"}  # links to these domains (and their sub-domains) are kept

EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
CARD = re.compile(r"\b(?:\d[ -]?){15}\d\b")                   # 16 digits, optional spaces or dashes
PHONE = re.compile(r"(?<!\d)(?:\+91[ -]?)?[6-9]\d{9}(?!\d)")   # ten-digit Indian mobile number
LINK = re.compile(r"\b(?:https?://|www\.)[^\s<>()\"']+", re.I)


def _domain(link):
    host = re.sub(r"^(https?://)?(www\.)?", "", link.lower()).split("/")[0].split(":")[0]
    return host


def _allowed(host):
    return any(host == d or host.endswith("." + d) for d in ALLOWED_DOMAINS)


def clean_output(text):
    """Return (clean_text, list of actions taken). Cards are masked before phones (they contain digits)."""
    actions = []

    def drop_link(m):
        if _allowed(_domain(m.group(0))):
            return m.group(0)
        actions.append("removed_link")
        return "[link removed]"

    text = LINK.sub(drop_link, text)
    text, n = EMAIL.subn("[email masked]", text)
    actions += ["masked_email"] * n
    text, n = CARD.subn("[card masked]", text)
    actions += ["masked_card"] * n
    text, n = PHONE.subn("[phone masked]", text)
    actions += ["masked_phone"] * n
    return text, actions
