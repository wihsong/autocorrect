# Preprocess
import nltk
import re
from nltk.tokenize import word_tokenize
from collections import Counter
nltk.download('punkt')
nltk.download('punkt_tab')
from convokit import Corpus, download

# Generate uni/trigram freq
from nltk import FreqDist, ngrams
from itertools import chain

# Edit Distance and Candidate Generation
from nltk.metrics.distance import edit_distance

"""
File Paths
"""
TOKEN_FILE = "../data/preprocessed_tokens.txt"
UNIGRAM_FILE = "../data/unigram_freq.txt"
BIGRAM_FILE = "../data/bigram_freq.txt"
TRIGRAM_FILE = "../data/trigram_freq.txt"

"""
Helper Functions for Saving and Loading Text Files
"""
def save_tokens_to_txt(tokens, file_path):
    with open(file_path, "w") as f:
        f.write("\n".join(tokens))
    print(f"Tokens saved to {file_path}.")

def load_tokens_from_txt(file_path):
    with open(file_path, "r") as f:
        tokens = f.read().splitlines()
    print(f"Tokens loaded from {file_path}.")
    return tokens

def save_unigrams_to_txt(unigram_freq, file_path):
    with open(file_path, "w") as f:
        for k, v in unigram_freq.items():
            f.write(f"{k}\t{v}\n")
    print(f"Unigram frequencies saved to {file_path}.")

def load_unigrams_from_txt(file_path):
    unigram_freq = {}
    with open(file_path, "r") as f:
        for line in f:
            k, v = line.strip().split("\t")
            unigram_freq[k] = int(v)
    print(f"Unigram frequencies loaded from {file_path}.")
    return unigram_freq

def save_bigrams_to_txt(bigram_freq, file_path):
    with open(file_path, "w") as f:
        for k, v in bigram_freq.items():
            f.write(f"{' '.join(k)}\t{v}\n")
    print(f"Bigram frequencies saved to {file_path}.")

def load_bigrams_from_txt(file_path):
    bigram_freq = {}
    with open(file_path, "r") as f:
        for line in f:
            k, v = line.strip().split("\t")
            bigram_freq[tuple(k.split())] = int(v)
    print(f"Bigram frequencies loaded from {file_path}.")
    return bigram_freq

def save_trigrams_to_txt(trigram_freq, file_path):
    with open(file_path, "w") as f:
        for k, v in trigram_freq.items():
            f.write(f"{' '.join(k)}\t{v}\n")
    print(f"Trigram frequencies saved to {file_path}.")

def load_trigrams_from_txt(file_path):
    trigram_freq = {}
    with open(file_path, "r") as f:
        for line in f:
            k, v = line.strip().split("\t")
            trigram_freq[tuple(k.split())] = int(v)
    print(f"Trigram frequencies loaded from {file_path}.")
    return trigram_freq

"""
Preprocess Corpus
"""
def extract_and_clean_utterances(corpus):
    utterances = []
    for utt in corpus.iter_utterances(): 
        text = utt.text.lower()  # Convert to lowercase
        text = re.sub(r'[^a-z\s]', '', text)  # Remove special characters
        utterances.append(word_tokenize(text))  # Tokenize using NLTK
    return utterances

def generate_frequencies(utterances):
    all_tokens = list(chain.from_iterable(utterances))
    unigram_freq = FreqDist(all_tokens)
    bigrams_list = list(ngrams(all_tokens, 2))
    bigram_freq = FreqDist(bigrams_list)
    trigrams = list(ngrams(all_tokens, 3))
    trigram_freq = FreqDist(trigrams)
    return all_tokens, unigram_freq, bigram_freq, trigram_freq


"""
Edit Distance and Candidate Generation
"""
def generate_candidates(word, unigram_freq, max_distance=1, min_frequency=5):
    """
    Filter candidates by edit distance and frequency.
    max_distance=1 and min_frequency=5 as per improvements.
    """
    candidates = [
        w for w in unigram_freq 
        if unigram_freq[w] >= min_frequency and edit_distance(word, w, 1, True) <= max_distance
    ]
    return candidates

"""
Rank candidates using trigram context probabilities and edit distance.
"""
def rank_candidates(word, candidates, prev_prev_word, prev_word, unigram_freq, bigram_freq, trigram_freq, bigram_candidates, trigram_candidates): 
    #currently trigrams do not work off two word context. it seems like it's actually looking into the future which is undesirable#
    scored_candidates = []
    bigram_extra_weight = 1000
    trigram_extra_weight = 2000
    edit_distance_penalty = 500
    for candidate in trigram_candidates: #bigram candidates will be weighted more heavily 
        # Compute bigram frequency (if trigram_val = 0)
        trigram_val = trigram_freq.get((prev_prev_word, prev_word, candidate), 0) 
        #if (trigram_val > 0): print(prev_prev_word, prev_word, candidate, trigram_val)
        ngram_score = trigram_val * trigram_extra_weight
        #edit distance of 1 has score of 0
        edit_distance_score = edit_distance(word, candidate, 1, True) - 1

        # Combine scores into one tuple (edit_distance first, then n-gram)
        penalty = pow(edit_distance_penalty , edit_distance_score)
        total_score = ngram_score - penalty
        #if (trigram_val > 0): print(candidate,total_score, ngram_score, penalty)
        scored_candidates.append((candidate, total_score))

    for candidate in bigram_candidates: #bigram candidates will be weighted more heavily 
        # Compute bigram frequency (if trigram_val = 0)
        bigram_val = bigram_freq.get((prev_word, candidate), 0)
        #if (bigram_val > 0): print(prev_word, candidate, bigram_val)    
        ngram_score = bigram_val * bigram_extra_weight
        # Edit distance score: more negative = better (closer match)
        edit_distance_score = edit_distance(word, candidate, 1, True) - 1

        # Combine scores into one tuple (edit_distance first, then n-gram)
        penalty = pow(edit_distance_penalty , edit_distance_score)
        total_score = ngram_score - penalty
        #if (bigram_val > 0): print(candidate,total_score, ngram_score, penalty, edit_distance_score)
        scored_candidates.append((candidate, total_score))
        
    for candidate in candidates:
        # Compute trigram frequency
        trigram_val = trigram_freq.get((prev_prev_word, prev_word, candidate), 0) 
        #if (trigram_val > 0): print(prev_prev_word, prev_word, candidate, trigram_val)
        # Compute bigram frequency (if trigram_val = 0)e
        bigram_val = bigram_freq.get((prev_word, candidate), 0)
        #if (bigram_val > 0): print(prev_word, candidate, bigram_val)
        # Unigram frequency as last fallback
        unigram_val = unigram_freq[candidate]
        #if (unigram_val > 0): print(candidate, unigram_val)
        # Determine which n-gram frequency to use:
        # 1. If trigram_val > 0, use trigram_val
        # 2. Else if bigram_val > 0, use bigram_val
        # 3. Else use unigram_val

        #the current issue is that unigram scores blow bigram scores out of the water even though bigram scores are far better
        #we could try to address this by weighting bigram scores higher
        if trigram_val > 0:
           ngram_score = trigram_val * trigram_extra_weight
        elif bigram_val > 0:
            ngram_score = bigram_val * bigram_extra_weight
        else:
            ngram_score = unigram_val

        # Edit distance score: more negative = better (closer match)
        edit_distance_score = edit_distance(word, candidate, 1, True) - 1

        # Combine scores into one tuple (edit_distance first, then n-gram)
        penalty = pow(edit_distance_penalty , edit_distance_score)
        total_score = ngram_score - penalty
        #if (total_score > 0): print(candidate,total_score, ngram_score, penalty)
        scored_candidates.append((candidate, total_score))

    # Sort primarily by edit_distance_score, then by ngram score
    ranked = sorted(scored_candidates, key=lambda x: x[1], reverse=True)
    return ranked


def pick_best_candidate(ranked, unigram_freq):
    """
    After ranking by (edit_distance, trigram), if there's a tie,
    pick the candidate with the highest unigram frequency.
    """
    if not ranked:
        return None
    # Check top score
    top_score = ranked[0][1]
    # Filter candidates with the same score as top_score
    same_score_candidates = [c for c in ranked if c[1] == top_score]
    if len(same_score_candidates) == 1:
        # Only one candidate with top score
        return same_score_candidates[0][0]
    else:
        # Tie-break by unigram frequency
        same_score_candidates.sort(key=lambda x: unigram_freq[x[0]], reverse=True)
        return same_score_candidates[0][0]

"""
Autocorrect a sentence using unigram frequency and trigram context
with minimal edit distance filtering and tie-break by frequency.
"""
def autocorrect_sentence(sentence, unigram_freq, bigram_freq, trigram_freq, min_frequency=5):
    words = word_tokenize(sentence.lower())
    
    #print("Tokenized sentence:", words)
    corrected_sentence = []

    # Define the max allowed edit distance
    MAX_ALLOWED_EDIT_DISTANCE = 5

    for i, word in enumerate(words):
        prev_prev_word = words[i - 2] if i > 1 else "<s>"
        prev_word = corrected_sentence[i - 1] if i > 0 else "<s>"

        # If word is known and frequent, keep it
        if word in unigram_freq and unigram_freq[word] >= min_frequency:
            #print(word, "is known and frequent.")
            corrected_sentence.append(word)
            continue
        #otherwise, let's generate candidates
        # Dynamically try different edit distances
        candidates = []
        bigram_candidates = []
        trigram_candidates = []
        for dist in range(1, MAX_ALLOWED_EDIT_DISTANCE + 1):
            candidates = generate_candidates(word, unigram_freq, max_distance=dist, min_frequency=min_frequency)
            if candidates:
                # Once we find candidates at a given edit distance, stop increasing distance 
                # generate bigram candidates at a higher edit distance 
                #bigram_candidates = generate_candidates(word, unigram_freq, max_distance=dist, min_frequency=min_frequency)
                trigram_candidates = generate_candidates(word, unigram_freq, max_distance=dist+1, min_frequency=min_frequency)
                break
        #print(bigram_candidates)
        #print("Candidates:", candidates)

        if not candidates: #if list is empty
            # No candidates found even at the max allowed distance
            corrected_sentence.append(word)
        else:
            # Filter to minimal edit distance candidates
            min_dist = min(edit_distance(word, c, 1, True) for c in candidates)
            candidates = [c for c in candidates if edit_distance(word, c, 1, True) == min_dist]

            # Rank and pick best candidate 
            ranked = rank_candidates(word, candidates, prev_prev_word, prev_word, unigram_freq, bigram_freq, trigram_freq, bigram_candidates, trigram_candidates)
            #print(ranked)
            best_candidate = pick_best_candidate(ranked, unigram_freq)
            corrected_sentence.append(best_candidate if best_candidate else word)
        #print(corrected_sentence)

    return " ".join(corrected_sentence)


"""
Main Load or Process Data
"""
try:
    print("Loading preprocessed data...")
    all_tokens = load_tokens_from_txt(TOKEN_FILE)
    unigram_freq = load_unigrams_from_txt(UNIGRAM_FILE)
    bigram_freq = load_bigrams_from_txt(BIGRAM_FILE)
    trigram_freq = load_trigrams_from_txt(TRIGRAM_FILE)

except FileNotFoundError:
    print("Preprocessed data not found. Processing corpus...")
    corpus = Corpus(filename=download("movie-corpus"))
    utterances = extract_and_clean_utterances(corpus)
    print(f"Extracted {len(utterances)} cleaned utterances.")

    all_tokens, unigram_freq, bigram_freq, trigram_freq = generate_frequencies(utterances)
    print("Generated unigram, bigram and trigram frequencies.")

    save_tokens_to_txt(all_tokens, TOKEN_FILE)
    save_unigrams_to_txt(unigram_freq, UNIGRAM_FILE)
    save_bigrams_to_txt(bigram_freq, BIGRAM_FILE)
    save_trigrams_to_txt(trigram_freq, TRIGRAM_FILE)


"""
Terminal Autocorrect Tool
"""
if __name__ == "__main__":
    print("Autocorrect Tool Ready!")
    while True:
        sentence = input("Enter a sentence (or 'exit' to quit): ").strip()
        if sentence.lower() == "exit":
            break
        sentence = re.sub(r'[^\w\s]', '', sentence)
 
        corrected = autocorrect_sentence(sentence, unigram_freq, bigram_freq, trigram_freq)
        print(f"Corrected Sentence: {corrected}")
