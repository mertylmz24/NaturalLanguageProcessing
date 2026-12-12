import pandas as pd
import spacy


nlp = spacy.load("en_core_web_sm")

def lower_replace(series): # çalışması kolay olması için series veriyorum.
    output = series.str.lower()
    output = output.str.replace(r"\[.*?\]", "", regex=True).str.strip()
    output = output.str.replace(r"[^\w\s]", "", regex=True).str.strip()

    return output


def token_lemma_stop(text):
    doc = nlp(text)
    output = [token.lemma_ for token in doc if not token.is_stop and not token.is_space]
    output = " ".join(output)
    return output



def filter_pos(text, pos_list=["NOUN"]):
    doc = nlp(text)
    output = [(token.text) for token in doc if token.pos_ in pos_list]
    output = " ".join(output)

    return output



def clean_and_normalize(series) -> str:
    output = lower_replace(series)
    output = output.apply(token_lemma_stop)

    return output


if __name__ == "__main__":
    print("text processing module is ready to use.")



