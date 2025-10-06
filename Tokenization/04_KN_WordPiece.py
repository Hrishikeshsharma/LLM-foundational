import unicodedata
from collections import Counter
import json

# ---------- Step 1: Load and Normalize Corpus ----------
def normalize_text(text):
    """Unicode NFC normalization"""
    return unicodedata.normalize('NFC', text)

def load_corpus(file_path):
    with open(file_path, 'r', encoding='utf-8') as f:
        corpus = [normalize_text(line.strip()) for line in f if line.strip()]
    return corpus

# ---------- Step 2: Initialize Vocabulary ----------
def build_initial_vocab(corpus):
    words = []
    for line in corpus:
        words.extend(line.split())  # assumes space-delimited words
    vocab = Counter()
    for word in words:
        chars = list(word) + ['</w>']  # end-of-word marker
        vocab[tuple(chars)] += 1
    return vocab

# ---------- Step 3: Get Pair Counts ----------
def get_pair_counts(vocab):
    pairs = Counter()
    for word, freq in vocab.items():
        for i in range(len(word)-1):
            pairs[(word[i], word[i+1])] += freq
    return pairs

# ---------- Step 4: Merge Most Frequent Pair ----------
def merge_vocab(pair, vocab):
    new_vocab = {}
    bigram = pair
    for word, freq in vocab.items():
        w = list(word)
        i = 0
        new_word = []
        while i < len(w):
            if i < len(w)-1 and w[i] == bigram[0] and w[i+1] == bigram[1]:
                new_word.append(w[i]+w[i+1])
                i += 2
            else:
                new_word.append(w[i])
                i += 1
        new_vocab[tuple(new_word)] = freq
    return new_vocab

# ---------- Step 5: Train WordPiece Vocabulary ----------
def train_wordpiece(corpus, num_merges=3000):
    vocab = build_initial_vocab(corpus)
    merge_history = []
    
    for i in range(num_merges):
        pairs = get_pair_counts(vocab)
        if not pairs:
            break
        most_freq = pairs.most_common(1)[0][0]
        vocab = merge_vocab(most_freq, vocab)
        merge_history.append(most_freq)
        if (i+1) % 100 == 0:
            print(f"Merges done: {i+1}")
    
    # Create final vocab: characters + merged tokens
    final_vocab = set()
    for word in vocab.keys():
        final_vocab.update(word)
    # Add special tokens
    special_tokens = ['[PAD]', '[UNK]', '[CLS]', '[SEP]']
    final_vocab.update(special_tokens)
    
    return list(final_vocab), merge_history

# ---------- Step 6: Tokenize New Words ----------
def wordpiece_tokenize(word, merge_history):
    word = list(word) + ['</w>']
    i = 0
    while i < len(word)-1:
        pair = (word[i], word[i+1])
        if pair in merge_history:
            word[i:i+2] = [''.join(pair)]
            i = max(i-1, 0)
        else:
            i += 1
    return word

# ---------- Step 7: Save Vocab & Merge History ----------
def save_vocab(vocab, merge_history, vocab_file='vocab.json', merge_file='merge_history.json'):
    with open(vocab_file, 'w', encoding='utf-8') as f:
        json.dump(vocab, f, ensure_ascii=False, indent=2)
    with open(merge_file, 'w', encoding='utf-8') as f:
        json.dump([list(pair) for pair in merge_history], f, ensure_ascii=False, indent=2)

# ---------- Example Usage ----------
if __name__ == "__main__":
    corpus = load_corpus('kannada_corpus.txt')
    vocab, merge_history = train_wordpiece(corpus, num_merges=3000)
    save_vocab(vocab, merge_history)
    
    # Test tokenization
    test_word = 'ನಮಸ್ಕಾರ'
    tokens = wordpiece_tokenize(test_word, merge_history)
    print(f"WordPiece tokens for '{test_word}': {tokens}")
