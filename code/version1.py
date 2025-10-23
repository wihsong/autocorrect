import nltk
from nltk.metrics.distance import edit_distance


from preprocess import *
from preprocess import word_freq_dict
from preprocess import ngram_counts

def get_edit_distance(str1:str, str2:str):
    edit_dist = edit_distance(str1, str2, 1, True) 
    return edit_dist 

#Parameters:
max_edit_distance = 1 #accept only one change by default
 
#type a sentence and the system will offer suggestions for words that are not in the dictionary

shouldRepeat = True
while(shouldRepeat):
    sentence = input("Please type a sentence/words to be autocorrected (or type 'exit' to quit): ")
    if (sentence == "exit"):
        shouldRepeat = False
        break
    #print(sentence) 
    final_sentence = []
    misspelled_words_and_index_list = [] #contains tuples of a mispelled word and its position in a sentence
    #if word has no previous word, use it without context. if it has a previous word, use it with bigram
    word_list_from_sentence = sentence.lower().split()
    index = 0
    for word in word_list_from_sentence:
        final_sentence.append(word)
        if word not in word_freq_dict:
            misspelled_words_and_index_list.append((word, index))
        #if the word is in the corpus, we can check the likelihood of the word, or check the likelihood of the bigram against others
        index += 1
    if len(misspelled_words_and_index_list) <= 0:
        print("No words appear to be mispelled.")

    #for each word in the misspelled words list, 
    for word_index_tuple in misspelled_words_and_index_list: 
        closest_results = {}
        misspelled_word = word_index_tuple[0]
        misspelled_word_index = word_index_tuple[1]

        if (misspelled_word_index == 0): #get closest without using context
            #get closest result contextless
            for word_str in word_freq_dict: #get the levenshtein distance between it and all words in the dictionary 
                edit_dist = get_edit_distance(misspelled_word, word_str) 
                if (edit_dist <= max_edit_distance): 
                    closest_results[word_str] = word_freq_dict[word_str]    
        else: #get closest, using previous word as context
            previous_word = word_list_from_sentence[misspelled_word_index-1]
            #print(previous_word) 
            #print(sorted(ngram_counts[[previous_word]].items()))
            bigrams = sorted(ngram_counts[[previous_word]].items()) #list of tuples 
            for tuple in bigrams:
                word = tuple[0]
                freq = tuple[1] 
                edit_dist = get_edit_distance(misspelled_word, word)
                if (edit_dist <= max_edit_distance):
                    #print(word)
                    closest_results[word] = freq
            if (len(closest_results) == 0):
                #print("Misspelled word is not close enough to words in bigram with", previous_word)
                #get closest result contextless
                for word_str in word_freq_dict: #get the levenshtein distance between it and all words in the dictionary 
                    edit_dist = get_edit_distance(misspelled_word, word_str) 
                    if (edit_dist <= max_edit_distance): 
                        closest_results[word_str] = word_freq_dict[word_str]
            #get bigrams that include previous_word. get levenshtein difference of misspelled word versus next word in bigram
        #failsafe for if closest results = 0; allow edit_distance == 2
        #print(sorted(closest_results.items(), key=lambda x: x[1], reverse=True))
        #print(sorted(closest_results.items(), key=lambda x: x[1], reverse=True)[0]) 
        if (len(closest_results.items()) > 0):
            suggestions = sorted(closest_results.items(), key=lambda x: x[1], reverse=True)
            final_suggestion = suggestions[0][0]
            print(misspelled_word,"may be misspelled. Should it be:",suggestions[:3],"?")
        else: 
            final_suggestion = misspelled_word
            print(misspelled_word,"may be misspelled, but I don't have any suggestions.")
        final_sentence[misspelled_word_index] = final_suggestion

    print("I think the sentence should be:", ' '.join(word for word in final_sentence))

    #sort results by frequency so we can see which is most likely to be used
    #use previous context. get most viable results based on the previous word.

print("Program finished.")
