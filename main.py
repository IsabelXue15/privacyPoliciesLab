# CS 105 | 9/14/2025 | Isabel Xue Privacy Policies Lab

# imports
import textstat
import re
from langchain_openai.chat_models import ChatOpenAI
import json
import pandas as pd
import os

# get API key for GPT
with open("configuration.json", "r") as f:
    configuration = json.load(f)

KEY = configuration["api"]["api_key"]

# function to query GPT API and generate response from a given prompt
def genResponse(inputText):
    model = ChatOpenAI(temperature=0.7, api_key=KEY)
    return model.invoke(inputText).content

# function to get all readability info from a given policy 
def getInfo(filePath):

    # open file
    with open(filePath, "r", encoding="utf-8") as f:
        file = f.read()

    fileName = filePath.split("/")[1].split(".txt")[0]

    # get sentences and words
    sentences = re.split(r'[.?!]|\n\n+', file)
    sentences = [sentence.strip() for sentence in sentences]

    numSentences = len(sentences)

    words = re.findall(r'\b\w+\b', file)

    numWords = len(words)

    uniqueWords = []

    numCharacters = 0

    for word in words:
        if word not in uniqueWords:
            uniqueWords.append(word)
        numCharacters += len(word)

    numUniqueWords = len(uniqueWords)

    typeToToken = numUniqueWords / numWords

    # get average sentence and word lengths
    avgSentenceLength = numWords / numSentences
    avgWordLength = numCharacters / numWords

    # use textstat to calculate readability metrics
    flesch = textstat.flesch_reading_ease(file)
    fleschGrade = textstat.flesch_kincaid_grade(file)

    daleChall = textstat.dale_chall_readability_score(file)

    standardMetric = textstat.text_standard(file, float_output=False)

    # get GPT-provided responses on required reading ages
    avgGPT1 = genResponse("what is the average required reading age for the following passage and briefly why: " + file)
    avgGPT2 = genResponse("what is the average required reading age for the following passage and briefly why: " + file)
    minGPT1= genResponse("what is the minimum required reading age for the following passage and briefly why: " + file)
    minGPT2= genResponse("what is the minimum required reading age for the following passage and briefly why: " + file)

    # create a dictionary storing all the information to return
    infoDict = {
        "policy": fileName,
        "numSentences": numSentences,
        "numWords": numWords,
        "numUniqueWords": numUniqueWords,
        "avgSentenceLength": avgSentenceLength,
        "avgWordLength": avgWordLength,
        "typeToToken": typeToToken,
        "fleschScore": flesch,
        "fleschGrade": fleschGrade,
        "daleChall": daleChall,
        "textstatStandardMetric": standardMetric,
        "avgGPT1": avgGPT1,
        "avgGPT2": avgGPT2,
        "minGPT1": minGPT1,
        "minGPT2": minGPT2,
    }

    return infoDict

data = []

# iterate through policies folder and get readability info for each
for fileName in os.listdir("policies/"):
    if fileName.endswith(".txt"): 
        filePath = os.path.join("policies/", fileName)
        data.append(getInfo(filePath))

# convert data to a dataframe to export as a csv file
df = pd.DataFrame(data)
df.to_csv("output1.csv", index=False)