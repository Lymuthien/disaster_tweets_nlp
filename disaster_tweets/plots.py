from typing import Callable, Protocol

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

DIS_TITLE = "disaster tweets"
NDIS_TITLE = "non-disaster tweets"


def set_plot_params():
    plt.rcParams["figure.figsize"] = (8, 5)
    plt.rcParams["grid.alpha"] = 0.3
    plt.rcParams["grid.linestyle"] = "--"
    sns.set_style("darkgrid")


def plot_chr_count_hist(data_dis: pd.Series, data_ndis: pd.Series):
    data_dis.hist(edgecolor="black", label=DIS_TITLE, alpha=0.5)
    data_ndis.hist(edgecolor="black", label=NDIS_TITLE, alpha=0.5)
    plt.xlabel("Character count")
    plt.ylabel("Number of tweets")
    plt.title("Character counts in the text - Histogram")
    plt.legend()
    plt.show()


def plot_wrd_count_hist(data_dis: pd.Series, data_ndis: pd.Series):
    data_dis.hist(edgecolor="black", label=DIS_TITLE, alpha=0.5)
    data_ndis.hist(edgecolor="black", label=NDIS_TITLE, alpha=0.5)
    plt.xlabel("Word count")
    plt.ylabel("Number of tweets")
    plt.title("Word count in the text - Histogram")
    plt.legend()
    plt.show()


def plot_wrd_len_hist(data_dis: pd.Series, data_ndis: pd.Series):
    data_dis.hist(edgecolor="black", bins=20, alpha=0.5, label=DIS_TITLE)
    data_ndis.hist(edgecolor="black", bins=20, alpha=0.5, label=NDIS_TITLE)
    plt.xlabel("Average word length of the tweet")
    plt.ylabel("Number of tweets")
    plt.title("Average word length in the text - Histogram")
    plt.legend()
    plt.show()


def plot_class_ratio(target: pd.Series):
    counts = target.value_counts()
    labels_dict = {1: DIS_TITLE, 0: NDIS_TITLE}
    labels = [labels_dict[val] for val in counts.index]
    plt.pie(counts, labels=labels, autopct="%1.1f%%")
    plt.title("Class ratio")
    plt.show()


def plot_snt_len_hist(data_dis: pd.Series, data_ndis: pd.Series):
    data_dis.hist(edgecolor="black", alpha=0.5, label=DIS_TITLE)
    data_ndis.hist(edgecolor="black", alpha=0.5, label=NDIS_TITLE)
    plt.xlabel("Average sentence length of the tweet")
    plt.ylabel("Number of tweets")
    plt.title("Average sentence length in the text - Histogram")
    plt.legend()
    plt.show()


def _subplot_top_ngrams(
    freq: pd.Series, ngrams: pd.Series, ax: plt.Axes, n: int, suffix: str
):
    sns.barplot(x=freq, y=ngrams, hue=ngrams, palette="viridis", ax=ax)
    if n == 1:
        ax.set_title(f"Top Most Frequently Occuring Words: {suffix}")
        ax.set_ylabel("Word")
    else:
        ax.set_title(f"Top Most Frequently Occuring {n}-grams: {suffix}")
        ax.set_ylabel(f"{n}-grams")
    ax.set_xlabel("Number of occurrences")


def plot_top_ngrams(data_dis: pd.Series, data_ndis: pd.Series, n: int, top_n: int = 10):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    data_dis = data_dis[:top_n]
    _subplot_top_ngrams(data_dis, data_dis.index, axes[0], n, DIS_TITLE)

    data_ndis = data_ndis[:top_n]
    _subplot_top_ngrams(data_ndis, data_ndis.index, axes[1], n, NDIS_TITLE)

    plt.tight_layout()
    plt.show()


def _subplot_top_kwords(freq: pd.Series, kw: pd.Series, ax: plt.Axes, suffix: str):
    sns.barplot(x=freq, y=kw, hue=kw, palette="viridis", ax=ax)
    ax.set_title(f"Top Most Frequently Keywords: {suffix}")
    ax.set_ylabel("Keyword")
    ax.set_xlabel("Number of occurrences")


def subplot_top_ent_types(freq: pd.Series, kw: pd.Series, ax: plt.Axes, suffix: str):
    sns.barplot(x=freq, y=kw, hue=kw, palette="viridis", ax=ax)
    ax.set_title(f"Top Most Frequently Entity Types: {suffix}")
    ax.set_ylabel("Entity Type")
    ax.set_xlabel("Number of occurrences")


def plot_top_data(
    data_dis: pd.Series,
    data_ndis: pd.Series,
    top_n: int = 10,
    func: Callable[[pd.Series, pd.Series, plt.Axes, str], None] = _subplot_top_kwords,
):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    data_dis = data_dis[:top_n]
    func(data_dis, data_dis.index, axes[0], DIS_TITLE)

    data_ndis = data_ndis[:top_n]
    func(data_ndis, data_ndis.index, axes[1], NDIS_TITLE)

    plt.tight_layout()
    plt.show()


def plot_polarity_pct(dis_pct: pd.Series, ndis_pct: pd.Series):
    plt.bar(dis_pct.index, dis_pct, label=DIS_TITLE, alpha=0.5, edgecolor="black")
    plt.bar(ndis_pct.index, ndis_pct, label=NDIS_TITLE, alpha=0.5, edgecolor="black")
    plt.title("Sentiment polarity")
    plt.ylabel("Percentage of all data")
    plt.legend()
    plt.show()


def plot_top_ent_names(values: pd.Series, ent_type: str, top_n: int = 10):
    fig, axes = plt.subplots(figsize=(12, 5))
    values = values[:top_n]
    index = values.index

    sns.barplot(x=values, y=index, hue=index, palette="viridis", ax=axes)
    axes.set_title(f"Top Most Frequently Values of {ent_type}.")
    axes.set_ylabel("Value")
    axes.set_xlabel("Number of occurrences")

    plt.show()
