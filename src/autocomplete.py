# Autocomplete using a trie (prefix tree) with the top suggestions cached at every node
import re

from preprocess import STOPWORDS

TOP = 5          # suggestions kept at every node
MIN_LEN = 2      # shortest word to suggest (same as the search tokenizer)

# Same word shape as the search tokenizer: letters and digits, so "gpt4" and "3d" work.
_WORD = re.compile(r"[a-z0-9]+")


class TrieNode:
    __slots__ = ("children", "best")

    def __init__(self):
        self.children = {}   # character -> TrieNode
        self.best = None     # most frequent words with this prefix (created when needed)


class Autocomplete:

    def __init__(self):
        self.root = TrieNode()
        self.counts = {}     # word -> how many times it appears in titles

    def add_titles(self, titles):
        """Count the words in the titles, then update the trie once per changed word."""
        counts = self.counts
        changed = set()

        for title in titles:
            for word in _WORD.findall(title.lower()):
                # skip short words, stopwords and pure numbers like "2019"
                if len(word) < MIN_LEN or word in STOPWORDS or word.isdecimal():
                    continue
                counts[word] = counts.get(word, 0) + 1
                changed.add(word)

        for word in changed:
            self._insert(word)

    def _rank(self, word):
        return (-self.counts[word], word)   # most frequent first, then alphabetical

    def _insert(self, word):
        rank = self._rank(word)
        node = self.root

        for char in word:
            child = node.children.get(char)
            if child is None:
                child = node.children[char] = TrieNode()
            node = child

            best = node.best
            if best is None:
                node.best = [word]
            elif word in best:
                best.sort(key=self._rank)       # its count went up, so its position may change
            elif len(best) < TOP or rank < self._rank(max(best, key=self._rank)):
                # max() not best[-1]: counts of other changed words may not be re-sorted yet
                best.append(word)               # only sort when the word really makes the list
                best.sort(key=self._rank)
                del best[TOP:]
            # else: the list is full of better words, nothing to do at this node

    def suggest(self, prefix):
        """Walk down one node per character: O(length of prefix)."""
        node = self.root

        for char in prefix.lower():
            node = node.children.get(char)
            if node is None:
                return []

        return list(node.best) if node.best else []