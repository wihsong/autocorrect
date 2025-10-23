# CSE 143 Final Project

**Names:** Aryan Bhide, Dakota Tompkins, William Song, Samuel Si

This project implements a simple autocorrect system using ngram language modeling and Levenshtein edit distance. There are three versions, with the performance generally improving in later versions. 

For this program to run correctly, you will need to install NLTK and ConvoKit. This can be done using a virtual environment:
```
python -m venv autoenv

source autoenv/bin/activate

pip install nltk

pip install convokit
```
## Usage
To run the program, determine which version you want to run and then type the associated command.

#### Run Version 1:
```
python3 version1.py
```
#### Run Version 2:
```
python3 version2.py
```
#### Run Version 3:
```
python3 version3.py
```

The data folder contains processed forms of the corpus that the program relies on. If the files are deleted, the program will regenerate them.