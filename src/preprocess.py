#importing required libraries
import re
import json
from functools import lru_cache #helps to not calculate the same word again and again
from pathlib import Path # handles file paths
from threading import Lock
import snowballstemmer # library for stemming words

REMOVE_STOPWORDS = True # will be used to track whether to remove stopwords(the, is, are) or not 
MIN_TOKEN_LEN = 2

STOPWORDS = { #set of stopwords to be removed
    "a", "an", "and", "are", "as", "at", "be", "been", "but", "by", "for", "from",
    "has", "have", "he", "in", "is", "it", "its", "of", "on", "or", "that", "the",
    "their", "this", "to", "was", "we", "were", "which", "with", "our", "can",
    "also", "such", "these", "those", "than", "then", "into", "not", "may", "use",
}

_stemmer = snowballstemmer.stemmer("english") #creates object of stemmer class, will be used to stem words
_LATEX_MATH = re.compile(r"\$[^$]*\$") # will be used to remove latex(only dollar enclosed) math expressions from the text
_TOKEN = re.compile(r"[a-z0-9]+") # extracts lower case and numbers from the text, anything else acts as a separator

_stem_lock = Lock()


# Keep recent stems without growing the cache for every new query.
@lru_cache(maxsize=65536)
def stem(word):
    # The stemmer changes its internal state while processing a word.
    with _stem_lock:
        return _stemmer.stemWord(word)

# function that accepts string of text and returns a list of stemmed tokens, removing stopwords and short tokens
def preprocess(text, is_name=False):
    """Raw text -> list of stemmed tokens (list index = word position)."""
    if not text:
        return []                          # if text is empty return empty list
    text = _LATEX_MATH.sub(" ", text)      # remove math expressions
    text = text.lower()                    # convert to lower case
    tokens = _TOKEN.findall(text)          # anything not a-z/0-9 acts as a separator
    out = []    # to store final list of tokens after processing
    for t in tokens:                       # loop through each token
        if len(t) < MIN_TOKEN_LEN:         # removes short tokens, if length of token is less than 2
            continue
        if REMOVE_STOPWORDS and not is_name and t in STOPWORDS: # if token is a stopword then remove it 
            continue
        out.append(t if is_name else stem(t)) # converts the token to its stem form and adds to the final list
    return out

def preprocess_doc(record):
    title_tokens = preprocess((record.get("title") or "").strip()) # preprocesses the title of doc and returns a list of stemmed tokens
    abstract_tokens = preprocess((record.get("abstract") or "").strip()) #same for abstract of doc
    author_tokens = preprocess((record.get("authors") or "").strip(), is_name=True) # author names: no stopword removal, no stemming

    if not abstract_tokens: #only skip the document if abstract is has no searchable tokens
        return None
    #return the required fields of the document in a dictionary
    return {
        "id": record["id"],
        "title_tokens": title_tokens,
        "abstract_tokens": abstract_tokens,
        "author_tokens": author_tokens,
        "categories": (record.get("categories") or "").split(),
        "year": record.get("year"),
        "update_date": record.get("update_date"),
        "n_versions": record.get("n_versions", 1),
    }

    
