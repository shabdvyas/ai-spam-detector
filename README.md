# ai-spam-detector

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)

An AI spam message classifier built from scratch with the Naive Bayes algorithm in pure Python. It learns from a built-in dataset of spam and normal messages, reports its test accuracy, and classifies any new message with a confidence score.

## Features

- Naive Bayes classifier implemented from scratch (no ML libraries)
- Built-in dataset of 40 spam and 40 ham (normal) messages
- Laplace smoothing for unseen words
- Train/test split evaluation with accuracy report
- Confidence percentage for every prediction
- Interactive mode to classify your own messages

## How to run

Requires Python 3.10 or newer.

```
git clone https://github.com/shabdvyas/ai-spam-detector.git
cd ai-spam-detector
python ai_spam_detector.py --demo
python ai_spam_detector.py
```

## Author

Shabd Vyas — AI Engineer

- Website: https://shabdvyas.in
- LinkedIn: https://www.linkedin.com/in/shabdvyas
