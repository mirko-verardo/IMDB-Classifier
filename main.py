import pandas as pd
import torch
from datasets import load_dataset
from sklearn.metrics import accuracy_score, f1_score
from models.bert_classifier import BertClassifier
from models.google_classifier import GoogleClassifier
from utils import set_if_undefined, get_logger, normalize_review, plot_wordcloud_tfidf



if __name__ == "__main__":
    # --- Constants ---
    SEED = 2026
    # select the GPU if available (not in my laptop)
    DEVICE = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

    # instantiate basic logger
    logger = get_logger()
    logger.info("Processing Unit detected: %s", DEVICE)

    # --- Dataset Loading ---

    # load the imdb movie reviews dataset
    logger.info("Loading dataset from IMDB...")
    imdb = load_dataset("imdb", cache_dir="cache-imdb")
    # evaluate on test set (NB: it is a Dataset object)
    imdb_test = imdb["test"]
    logger.info("Loaded reviews: %d", len(imdb_test))

    # --- Exploratory Data Analysis (EDA) ---

    # convert to pandas and print a random sample
    imdb_test_df = pd.DataFrame(imdb_test.to_pandas())
    logger.info("Some original samples...")
    print(imdb_test_df.sample(10, random_state=SEED))

    # data cleaning
    imdb_test_df["text"] = imdb_test_df["text"].apply(lambda review: normalize_review(review))
    logger.info("Some cleaned samples...")
    print(imdb_test_df.sample(10, random_state=SEED))

    # 1: POSITIVE, 0: NEGATIVE
    logger.info("Check if the dataset is balanced...")
    imdb_test_df_group = imdb_test_df.groupby(["label"]).count()
    print(imdb_test_df_group)
    logger.info("Balanced dataset")

    # plotting through Wordcloud (Positive reviews)
    logger.info("Wordcloud TF-IDF (Positive reviews) in progress...")
    imdb_test_df_pos = imdb_test_df[imdb_test_df["label"] == 1]["text"].to_list()
    plot_wordcloud_tfidf(imdb_test_df_pos, "Wordcloud: Positive reviews", colormap="Greens")

    # plotting through Wordcloud (Negative reviews)
    logger.info("Wordcloud TF-IDF (Negative reviews) in progress...")
    imdb_test_df_neg = imdb_test_df[imdb_test_df["label"] == 0]["text"].to_list()
    plot_wordcloud_tfidf(imdb_test_df_neg, "Wordcloud: Negative reviews", colormap="Reds")

    # --- Pre-trained model evaluation ---

    # take a smaller sample due to performance reason (I don't have GPU)
    imdb_test_df = imdb_test_df.sample(100, random_state=SEED)
    # get the ground truth
    labels = imdb_test_df["label"].to_list()
    # get the reviews
    reviews = imdb_test_df["text"].to_list()

    # check if the model has been set correctly
    model = set_if_undefined("MODEL")
    if model not in ["BERT", "GEMINI"]:
        logger.debug("Model has not been recognized: %s", model)
        exit(1)

    # perform classification
    logger.info("Chosen model: %s", model)
    if model == "BERT":
        classifier = BertClassifier("distilbert/distilbert-base-uncased-finetuned-sst-2-english", DEVICE)
        preds = classifier.classify(reviews)
    else:        
        # NB: low temperature because the requested task is quite deterministic
        classifier = GoogleClassifier("gemini-2.5-flash-lite", model_temperature=0.2)
        preds = classifier.classify(reviews, logger)

    # check if the model produced not expected results
    if len(labels) != len(preds):
        logger.debug("Model has classified an unexpected number of labels: %d", len(preds))
        exit(1)
    for pred in preds:
        if pred not in ["POSITIVE", "NEGATIVE"]:
            logger.debug("Model has classified an unexpected label: %s", pred)
            exit(1)
    
    # convert the labels to be compatible with ground truth
    preds = [ 1 if pred == "POSITIVE" else 0 for pred in preds ]

    # performance measurement: f1 combine precision and recall, it would be more useful than accuracy if the dataset was not balanced
    accuracy = accuracy_score(labels, preds)
    f1 = f1_score(labels, preds)
    logger.info("Accuracy: %.4f", accuracy)
    logger.info("F1: %.4f", f1)
