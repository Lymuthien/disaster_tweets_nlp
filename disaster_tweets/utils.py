import re
import pandas as pd
import nltk
from nltk import tokenize
from sklearn.feature_extraction.text import CountVectorizer


nltk.download("punkt_tab")


def get_word_count(text: pd.Series) -> pd.Series:
    return text.str.split().map(len)


def get_avg_word_len(text: pd.Series) -> pd.Series:
    return text.str.split().explode().str.len().groupby(level=0).mean()


def get_sent_len(text: pd.Series) -> pd.Series:
    all_sentences = text.apply(tokenize.sent_tokenize).explode()
    return all_sentences.str.len().groupby(level=0).mean()


def get_ngram_freq(text: pd.Series, n: int) -> pd.Series:
    cv = CountVectorizer(ngram_range=(n, n))
    ngrams = cv.fit_transform(text)

    count_values = ngrams.toarray().sum(axis=0)
    ngram_freq = pd.Series(count_values, index=cv.get_feature_names_out()).sort_values(
        ascending=False
    )

    return ngram_freq


def get_target_pct_by_topic(lda_model, bow_corpus, targets: pd.Series) -> pd.DataFrame:
    doc_topics = [lda_model.get_document_topics(bow) for bow in bow_corpus]
    main_topic = [max(t, key=lambda x: x[1])[0] for t in doc_topics]

    df_topics = pd.DataFrame({"main_topic": main_topic, "target": targets})

    class_pct = (
        df_topics.groupby("main_topic")["target"].value_counts(normalize=True).unstack()
    )
    class_pct = class_pct * 100
    return class_pct


def get_entity_types_count(ne_pairs: pd.Series) -> pd.Series:
    entity_types = ne_pairs.apply(lambda x: [pair[1] for pair in x])
    return entity_types.explode().value_counts()


def get_names_by_entity(ne_pairs: pd.Series, entity: str) -> pd.Series:
    entity_types = ne_pairs.apply(
        lambda x: [pair[0] for pair in x if pair[1] == entity]
    )
    return entity_types.explode().value_counts()
