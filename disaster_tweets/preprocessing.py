import re
import string
import spacy

import gensim
import nltk
import contractions
import pandas as pd
from emot.emo_unicode import EMOTICONS_EMO
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from textblob import TextBlob
from disaster_tweets.config import EXTERNAL_DATA_DIR

nlp = spacy.load("en_core_web_sm")

nltk.download("stopwords")
nltk.download('wordnet')

STOPWORDS = stopwords.words("english") + ["amp"]
PUNCTUATION = string.punctuation + "..."
EMOT_MAP = {
    k: v.replace(",", "").replace(" ", "_").lower() for k, v in EMOTICONS_EMO.items()
}
CHAT_WORDS = {}

wordnet_lemmatizer = WordNetLemmatizer()

with open(EXTERNAL_DATA_DIR / "slang.txt", encoding="utf-8") as f:
    for line in f:
        key, value = line.strip().split("=", 1)
        CHAT_WORDS[key] = value.lower()


def remove_html_tags(text: str) -> str:
    pattern = re.compile("<.*?>")
    return pattern.sub(r"", text)


def remove_url(text: str) -> str:
    pattern = re.compile(r"https?://\S+|www\.\S+")
    return pattern.sub(r"", text)


def _remove_punctuation(text: list[str]) -> list[str]:
    return [t for t in text if t not in PUNCTUATION]


def _chat_conversion(text: list[str]) -> list[str]:
    new_text = []
    for word in text:
        if word.upper() in CHAT_WORDS:
            new_text.extend(word_tokenize(CHAT_WORDS[word.upper()]))
        else:
            new_text.append(word)
    return new_text


def _correct_spelling(text: str) -> str:
    pass
    return text


def _remove_stopwords(text: list[str]) -> list[str]:
    text = [word for word in text if word not in STOPWORDS]
    return text


def _handle_emotions(text: str) -> str:
    text = " ".join(
        word if word not in EMOT_MAP else EMOT_MAP[word] for word in text.split()
    )
    return text


def _replace_mentions(text: str) -> str:
    return re.sub(r"@[A-Za-z0-9_]{1,15}", "USER", text)


def _lemmatize(text: list[str]) -> list[str]:
    new_text = [wordnet_lemmatizer.lemmatize(word) for word in text]
    return new_text


def clean(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z A-Z0-9]+", "", text)
    text = " ".join(_remove_stopwords(text.split()))

    return text


def preprocess(
    text: str, keep_ascii_emot: bool = True, replace_mentions: bool = False
) -> list[str]:
    text = text.lower()
    text = remove_html_tags(text)
    text = remove_url(text)
    text = contractions.fix(text)
    if keep_ascii_emot:
        text = _handle_emotions(text)
    if replace_mentions:
        text = _replace_mentions(text)
    text = _correct_spelling(text)

    text = word_tokenize(text)
    text = _chat_conversion(text)
    text = _remove_punctuation(text)
    text = _remove_stopwords(text)
    text = _lemmatize(text)

    return text


def get_bow_corpus(text: pd.Series):
    dic = gensim.corpora.Dictionary(text)
    dic.filter_extremes(no_below=2, no_above=0.5)
    bow_corpus = [dic.doc2bow(doc) for doc in text]

    return bow_corpus, dic


def get_polarity_pct(s: pd.Series) -> pd.Series:
    def sentiment(x):
        if x < 0:
            return "<0 (negative)"
        elif x == 0:
            return "0 (neutral)"
        else:
            return ">0 (positive)"

    polarity_score = s.apply(lambda x :TextBlob(x).sentiment.polarity)
    polarity = polarity_score.map(lambda x: sentiment(x))

    return polarity.value_counts() / len(s)


def ner(text: str) -> list[tuple[str, str]]:
    doc = nlp(text)
    return [(x.text,x.label_) for x in doc.ents]
