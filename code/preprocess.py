# importing regular expression
import re
import nltk
import json
import nltk.corpus
 
nltk.download('brown')
from nltk.corpus import brown
from nltk import FreqDist
from nltk import bigrams
from nltk.lm import NgramCounter
from nltk.lm.preprocessing import pad_both_ends 

word_freq_dict = FreqDist(i.lower() for i in brown.words())
f = word_freq_dict.most_common()[:10]  
sentence_words = brown.sents()
sentence_padded = [list(pad_both_ends(sent, n = 2)) for sent in sentence_words]
#print(sentence_padded)

sent_bg = [list(bigrams(sent)) for sent in sentence_padded] 
ngram_counts = NgramCounter(sent_bg)
#print(sorted(ngram_counts[['the']].items())) #this is how to access the bigrams
#bigram_list = list(bigrams(brown.words()))
#ngram_counts = NgramCounter(bigram_list)
#ngram_counts['a']
#print(bigram_list)