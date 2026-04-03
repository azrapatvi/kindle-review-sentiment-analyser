import re
import nltk
from bs4 import BeautifulSoup
from nltk.tokenize import word_tokenize
from nltk import pos_tag
from nltk.corpus import wordnet, stopwords
from nltk.stem import WordNetLemmatizer


nltk.download('stopwords', quiet=True)
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)
nltk.download('averaged_perceptron_tagger', quiet=True)
nltk.download('averaged_perceptron_tagger_eng', quiet=True)
nltk.download('wordnet', quiet=True)


stopwords_list = set(stopwords.words('english'))

lemmatizer = WordNetLemmatizer()


def clean_text(text):
    text = str(text).lower()

    # Remove URLs
    text = re.sub(r'(http|https|ftp|ssh)://\S+', '', text)

    # Remove HTML tags
    text = BeautifulSoup(text, "lxml").get_text()

    # Remove special characters
    text = re.sub(r'[^a-zA-Z0-9 ]+', ' ', text)

    # Remove stopwords
    text = " ".join([word for word in text.split() if word not in stopwords_list])

    # Remove extra spaces
    text = " ".join(text.split())

    return text


def get_wordnet_pos(nltk_tag):
    if nltk_tag.startswith('J'):
        return wordnet.ADJ
    elif nltk_tag.startswith('V'):
        return wordnet.VERB
    elif nltk_tag.startswith('N'):
        return wordnet.NOUN
    elif nltk_tag.startswith('R'):
        return wordnet.ADV
    else:
        return wordnet.NOUN


def lemmatization(new_df):
    """Lemmatize the 'cleaned_text' column of a DataFrame.
    
    FIX 1: use .iloc[i] instead of [i] to avoid KeyError on non-default indexes.
    FIX 2: return corpus so callers can actually use the result.
    """
    corpus = []

    for i in range(len(new_df)):
        
        text = new_df['cleaned_text'].iloc[i]

        tokens = word_tokenize(str(text))
        pos_tags = pos_tag(tokens)

        cleaned = [
            lemmatizer.lemmatize(word, pos=get_wordnet_pos(pos))
            for word, pos in pos_tags
        ]

        corpus.append(" ".join(cleaned))

    return corpus  