from logging import Logger
from pydantic import BaseModel, SecretStr
from typing import Literal
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI, HarmCategory, HarmBlockThreshold
from utils import set_if_undefined



class ReviewClass(BaseModel):
    label: Literal["POSITIVE", "NEGATIVE"]

class GoogleClassifier:
    """
    Class to perform classification through a Google LLM on a dataset of film reviews.

    Attributes:
        model_name (str): name of the Google LLM.
        model_temperature (float): temperature of the model.
    """

    def __init__(self, model_name: str, model_temperature: float = 0.5) -> None:
        # get an API KEY for a Google Gemini LLM
        api_key_str = set_if_undefined("GOOGLE_API_KEY")
        # get an high threshold for contents
        threshold = HarmBlockThreshold.BLOCK_NONE
        # get a Google Gemini LLM (NB: some reviews are considered as dangerous content, disable to avoid problems)
        llm = ChatGoogleGenerativeAI(
            model = model_name,
            temperature = model_temperature,
            api_key = SecretStr(api_key_str),
            safety_settings={
                HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT: threshold,
                HarmCategory.HARM_CATEGORY_HARASSMENT: threshold,
                HarmCategory.HARM_CATEGORY_HATE_SPEECH: threshold,
                HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT: threshold
            }
        )
        # set an output with a predefined structure
        llm_structured = llm.with_structured_output(ReviewClass)

        # set the prompt
        prompt = ChatPromptTemplate.from_messages([
            ("system", "You are a classifier of film reviews. Classify the following review as POSITIVE or NEGATIVE based on its content."),
            ("user", "{review_text}")
        ])

        # set the invokable chain
        self.chain = prompt | llm_structured
        
    def classify(self, reviews: list[str], external_logger: Logger) -> list[str]:
        reviews_len = len(reviews)
        preds = []
        for i, review in enumerate(reviews):
            # invoke the Google LLM for each review asking for a classification
            try:
                pred: ReviewClass = self.chain.invoke({"review_text": review})
                message = f"OK {pred.label}"
            except Exception as e:
                # NB: some contents are too explicit, set a default
                pred = ReviewClass(label="NEGATIVE")
                message = f"ERROR ({e})\nReview: {review}"
            # log the LLM invokation
            external_logger.info("%d/%d - %s", i + 1, reviews_len, message)
            # add to predictions
            preds.append(pred.label)
        return preds
