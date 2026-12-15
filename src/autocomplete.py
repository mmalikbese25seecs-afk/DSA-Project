# Autocomplete using a trie (prefix tree)
import re

from preprocess import STOPWORDS

TOP = 5  # suggestions kept at every node


class TrieNode:
    __slots__ = ("children", "best")

    def __init__(self):
        self.children = {}   # letter -> TrieNode
        self.best = []       # most frequent words that start with this prefix


class Autocomplete:

    def __init__(self):
        self.root = TrieNode()
        self.counts = {}     # word -> how many times it appears in titles

    def add_titles(self, titles):
        """Count the words in the titles, then update the trie."""
        changed = set()

        for title in titles:
            for word in re.findall(r"[a-z]{3,}", title.lower()):
                if word not in STOPWORDS:
                    self.counts[word] = self.counts.get(word, 0) + 1
                    changed.add(word)

        for word in changed:
            self._insert(word)

    def _rank(self, word):
        return (-self.counts[word], word)   # most frequent, then alphabetical

    def _insert(self, word):
        node = self.root

        for letter in word:
            child = node.children.get(letter)
            if child is None:
                child = node.children[letter] = TrieNode()
            node = child

            # keep only the top words at this node
            if word not in node.best:
                node.best.append(word)
            node.best.sort(key=self._rank)
            del node.best[TOP:]

    def suggest(self, prefix):
        """Walk down one node per letter: O(length of prefix)."""
        node = self.root

        for letter in prefix.lower():
            node = node.children.get(letter)
            if node is None:
                return []

        return list(node.best)
