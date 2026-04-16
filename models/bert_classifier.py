from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline



class BertClassifier:
    """
    Class to perform classification through a BERT model on a dataset of film reviews.

    Attributes:
        model_name (str): name of the BERT model.
        model_device (str): device where the model will run.
    """

    def __init__(self, model_name: str, model_device: str) -> None:
        self.device = model_device
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    def classify(self, reviews: list[str]) -> list[str]:
        self.model.to(self.device)
        
        # instantiate the classification pipeline (NB: padding and truncation parameters are set to unify tensors size)
        sentiment_pipeline = pipeline(
            "text-classification", 
            model = self.model, 
            tokenizer = self.tokenizer, 
            device = self.device,
            truncation = True,
            padding = "max_length"
        )
        
        # run the classification pipeline
        preds = sentiment_pipeline(reviews)
        
        # return only the labels predicted
        return [ pred["label"] for pred in preds ]
