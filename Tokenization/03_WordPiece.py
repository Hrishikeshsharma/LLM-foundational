import re
from collections import Counter

def clean_text(text):
    return re.sub(r'[^a-zA-Z\s]', '', text).lower()

def wordpiece_iteration(word_list, num_iterations=3000):
    vocab = set()
    
    # Append </w> to mark word ending
    word_list = [word + ['</w>'] for word in word_list]

    for _ in range(num_iterations):
        pairs_list = []
        for word in word_list:
            for i in range(len(word) - 1):
                pairs_list.append((word[i], word[i + 1]))
        if not pairs_list:
            break
        
        pair_counts = Counter(pairs_list)
        most_freq_pair = max(pair_counts, key=pair_counts.get)
        merged_token = ''.join(most_freq_pair)
        vocab.add(merged_token)
        
        new_word_list = []
        for word in word_list:
            i = 0
            merged_word = []
            while i < len(word):
                if i < len(word) - 1 and (word[i], word[i + 1]) == most_freq_pair:
                    # Add ## if not at start of word
                    if i != 0:
                        merged_word.append('##' + merged_token)
                    else:
                        merged_word.append(merged_token)
                    i += 2
                else:
                    # Add ## if not at start of word
                    if i != 0 and word[i] != '</w>':
                        merged_word.append('##' + word[i])
                    else:
                        merged_word.append(word[i])
                    i += 1
            new_word_list.append(merged_word)
        word_list = new_word_list
    
    # Remove </w> from final words
    final_words = [[t.replace('</w>', '') for t in word] for word in word_list]
    return final_words, vocab

with open(r"D:\Projects\tokenizer\sample.txt", "r", encoding="utf-8") as f:
    text = f.read()

cleaned = clean_text(text)
words = [list(word) for word in cleaned.split()]


final_words, vocab = wordpiece_iteration(words, num_iterations=3000)

print(final_words)  
print(list(vocab))  
print(len(vocab))
