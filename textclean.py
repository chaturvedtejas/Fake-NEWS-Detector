"""Removes hints that reveal the label without saying anything about the news itself."""
import re

DATELINE = re.compile(r"^.{0,120}?\(\s*reuters\s*\)\s*-?", re.I | re.S)  # "WASHINGTON (Reuters) - "
HINTS = re.compile(
    r"https?://\S+|pic\.twitter\.com\S*|@\w+|\w*reuters\w*|featured image.*|image via.*|getty images?"
    r"|21st century wire|\b(?:mon|tues|wednes|thurs|fri|satur|sun)day\b|\b(?:edt|gmt)\b|['’]\w*"
)


def clean(text):
    text = HINTS.sub(" ", DATELINE.sub("", str(text)).lower())
    return " ".join(re.sub(r"[^a-z ]+", " ", text).split())
