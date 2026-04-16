from dotenv import load_dotenv
from getpass import getpass
import matplotlib.pyplot as plt
import numpy as np
import os, re, logging
from sklearn.feature_extraction import text
from sklearn.feature_extraction.text import TfidfVectorizer
from wordcloud import WordCloud



def set_if_undefined(var: str) -> str:
    """Get (and set) environment variable from .env file."""
    # load variables from .env file
    load_dotenv()

    # check if variable exists in the environment
    value = os.environ.get(var)
    if not value:
        # set the variable if it doesn't exist
        value = getpass(f"Please provide your {var}")
        os.environ[var] = value
    
    return value

def get_logger() -> logging.Logger:
    """Function to instantiate a basic logger to print out to the console."""
    logger = logging.getLogger("imdb-classifier-logger")
    # chose the console
    handler = logging.StreamHandler()
    # chose the format
    formatter = logging.Formatter("%(asctime)s %(levelname)s: %(message)s")
    # set configuration
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    logger.setLevel(logging.DEBUG)
    # return the logger
    return logger

def normalize_review(review: str) -> str:
    """Function (simple) to remove html tags from a review"""
    return re.sub(r"<.*?>", "", review)

def plot_wordcloud_tfidf(reviews: list[str], title: str, colormap: str) -> None:
    """Function to plot a wordcloud based on tf-idf scores."""
    # get a list of english stopwords to remove and add some common general words
    stopwords = list(text.ENGLISH_STOP_WORDS) + ["seen", "know", "like"]
    # TODO: lemming or stemming

    # initialize TF-IDF: remove stopwords and consider only bigrams
    vectorizer = TfidfVectorizer(
        stop_words=stopwords,
        ngram_range=(2, 2),
        lowercase=True
    )
    
    # fit and transform, obtain a sparse matrix: each row is a review, each column is a bigram
    matrix = vectorizer.fit_transform(reviews)
    # aggregate TF-IDF scores across all reviews (by column, obtain a score for each bigram)
    tfidf_scores = np.array(matrix.sum(axis=0)).flatten()
    
    # get a list of all bigrams
    bigrams = vectorizer.get_feature_names_out()
    
    # map bigrams to scores
    freq_dict = dict(zip(bigrams, tfidf_scores))
    
    # generate wordcloud from frequencies
    wc = WordCloud(
        width=800,
        height=400,
        background_color="white",
        random_state=42,
        colormap=colormap,
        max_words=100
    ).generate_from_frequencies(freq_dict)
    
    # plot
    plt.figure()
    plt.imshow(wc)
    plt.axis("off")
    plt.title(title)
    plt.show()
    