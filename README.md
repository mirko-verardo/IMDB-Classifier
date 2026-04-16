# IMDB Classifier

## Problem

This is a simple project for running a pre-trained classifier for *sentiment analysis* on the IMDB reviews dataset.  
Two different approaches has been deployed and can be run alternatevely:
- **The Encoder approach**, which use a open-source encoder model from HuggingFace (based on BERT).
- **The Decoder approach**, which use a proprietary decoder model from Google (Gemini 2.5 Flash-Lite).

Both approaches have the first part in common, where an Exploratory Data Analysis (EDA) has been performed with the following highlights:
- Dataset cleaning (removing HTML tags from reviews)
- Dataset visualization through Wordcloud

The chosen language for the project is **Python** (version: 3.13.12).  
The used packages and their versions are all inside the `requirements.txt` file used to create the virtual environment.   
The used IDE is **Visual Studio Code**.

## Dataset

The chosen dataset is a classical one for sentiment analysis: the IMDB reviews dataset.  
It contains 50k film reviews equally divided into training and test set (25k each).  
For the classifier performance evaluation, only test set has been used. Each review contains a *text* field (the review) and a *label* field (the sentiment of the review) which can be 1 for a POSITIVE review or 0 for a NEGATIVE review. The review can contain HTML tags.  

## The Encoder approach (BERT)

- This is the link to the [fine-tuned BERT model](https://huggingface.co/distilbert/distilbert-base-uncased-finetuned-sst-2-english) used. It is chosen for the following reasons:
    - it is smaller and faster than BERT base model (my laptop has no GPU).
    - it is already fine-tuned on the SST-2 film reviews dataset.
- Main library used: **Transformers**.
- The classification works through a bidirectional encoder model:
    - the text is *tokenized* (transformed into a token array) and a special \[CLS\] token is added to represent the whole sequence
    - the token array is mapped into *embedding* (transformed into a real values array)
    - the embedding array passes through different encoder layers, where each one contains the following components:
        - self-attention head (capturing the context, giving higher weights to the most important parts of the sequence)
        - feed-forward neural network with fully connected layers
    - the final array (corresponding to the [CLS] token) is passed to a classification head (typically a linear layer + softmax) to produce class probabilities
    - **idea**: "understand the whole sentence at once"

### Performance

- **Accuracy**: 0.91
- **F1**: 0.9143

### Fine-tuning

The `fine_tuning_bert_imdb.ipynb` file contains a Google Colab Notebook where I develop a simple fine-tuning strategy for the following [not fine-tuned BERT model](https://huggingface.co/distilbert/distilbert-base-uncased) based on the training set of the IMDB dataset.  
Fine-tuning is really time expensive, so I've used Google Colab to exploit T4 GPUs (check before running).

## The Decoder approach (GEMINI)

- This is the link to the [GEMINI model](https://ai.google.dev/gemini-api/docs/models/gemini-2.5-flash-lite) used. It is chosen because it is the cheapest (and less complex) Google LLM available (the classification task is not difficult).
- Main library used: **LangChain**.
- The classification should work through a left-to-right decoder model:
    - **idea**: "predict the next word"
    - a classifier agent is created and its output is forced to be a label that classifies the review (that is passed through the prompt)
- Some reviews refer to harmful content films so the prompt can be blocked by Gemini.

### Performance

- **Accuracy**: 0.97
- **F1**: 0.9730

## How to run

1. Create a virtual environment in Python and install the packages in the `requirements.txt` file.
2. Create a `.env` file with the following variables:
    - `MODEL`: it must be equal to *BERT* or *GEMINI* based on the approach to run.
    - `GOOGLE_API_KEY`: it must contain a valid Google API Key (only necessary if `MODEL` equals to *GEMINI*)
3. Run the `main.py` file in the virtual environment created above.



