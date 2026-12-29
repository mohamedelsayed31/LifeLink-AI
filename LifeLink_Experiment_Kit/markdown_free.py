"""Tiny helper: turn **bold** paragraphs into HTML without extra packages."""
import re
def p(text):
    return "".join("<p>" + re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", para) + "</p>" for para in text.split("\n\n"))
