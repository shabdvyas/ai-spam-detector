#!/usr/bin/env python3
"""
AI Spam Detector
----------------
A spam message classifier built from scratch using the Naive Bayes
algorithm in pure Python. It ships with a built-in training dataset
of spam and ham (normal) messages, evaluates itself on a held-out
test split, and can classify any new message you type.

Usage:
    python ai_spam_detector.py           # interactive classifier
    python ai_spam_detector.py --demo    # train, evaluate, show samples
"""

import math
import random
import re
import sys
from collections import Counter, defaultdict

SPAM_MESSAGES = [
    "Congratulations! You have won a free prize. Claim now!",
    "WINNER! You won 1000000 dollars. Click here to claim your reward",
    "Free entry in a weekly competition. Text WIN to 80085 now",
    "URGENT: Your account will be closed. Verify your password immediately",
    "You have been selected for a free gift card worth $1000",
    "Make money fast working from home. No experience needed!",
    "Cheap loans approved instantly. No credit check required",
    "Buy cheap watches online. Huge discount offer today only",
    "Your package is waiting. Pay a small fee to release delivery",
    "Limited offer! Buy one get one free. Order now before it ends",
    "Earn cash from your phone. Guaranteed income every week",
    "Hot singles in your area want to meet you tonight",
    "Your lottery ticket is a winner. Send your bank details to claim",
    "Get rich quick with this secret investment trick",
    "Free ringtones! Download now and win amazing prizes",
    "Act now! This exclusive deal expires in one hour",
    "You won a free iPhone. Just pay shipping charges",
    "Double your money in 30 days guaranteed returns",
    "Cheap medicines online without prescription order today",
    "Claim your cashback reward before it expires tonight",
    "Work from home and earn $5000 per month easily",
    "Your credit card has been blocked. Click the link to unblock",
    "Congratulations dear customer you won a lucky draw prize",
    "Free recharge offer only today. Hurry up and grab it",
    "Invest in crypto now and become a millionaire fast",
    "Secret formula to lose weight in 7 days without exercise",
    "You are our lucky winner. Reply YES to claim your prize",
    "Get a free loan approval in 5 minutes. Apply now",
    "Exclusive offer for you. Buy now and save 90 percent",
    "Your SIM card won a prize in our anniversary draw",
    "Make unlimited money online with zero investment",
    "Dear winner your email was selected in our monthly draw",
    "Cheap flight tickets book now limited seats available",
    "Your bank account needs verification. Share your OTP now",
    "Win a brand new car. Enter the contest free today",
    "Guaranteed weight loss pills order now special discount",
    "You have received a gift. Click here to accept it",
    "Earn money by watching videos. Start earning today",
    "Final notice: pay your pending bill now to avoid penalty",
    "Free gift for our loyal customer. Claim within 24 hours",
]

HAM_MESSAGES = [
    "Hi, are we still meeting at 5 pm today?",
    "Please send me the notes from yesterday's class",
    "Happy birthday! Hope you have a great day",
    "The meeting has been rescheduled to tomorrow morning",
    "Can you help me with the maths homework tonight?",
    "I will reach home by 8 o'clock. See you then",
    "Thanks for your help with the project yesterday",
    "Let's go for a walk in the park this evening",
    "Did you watch the cricket match last night?",
    "Please bring your notebook to school tomorrow",
    "Mom said dinner will be ready at 7 pm",
    "I finished reading the book you recommended",
    "Can we practice coding together this weekend?",
    "The exam timetable has been announced by the school",
    "Please call me when you are free to talk",
    "I am going to the library to study for the test",
    "Your presentation yesterday was really good",
    "Let's plan a trip to the mountains next month",
    "I need to buy new shoes for the sports day",
    "The teacher asked us to submit the assignment on Friday",
    "Are you coming to the birthday party on Sunday?",
    "I learned a new Python trick today. Let me show you",
    "Please water the plants while I am away",
    "The train arrives at the station at 9 in the morning",
    "Can you share the photos from the school trip?",
    "I am feeling better today. Thanks for asking",
    "Let's revise the science chapter together tomorrow",
    "Dad will pick us up from school at 4 pm",
    "I bought a new notebook for the new session",
    "Please remind me about the homework in the evening",
    "The library will remain closed on Monday",
    "We are planning a small get together at my home",
    "Did you complete the English essay for tomorrow?",
    "I will send you the timetable in the evening",
    "Let's play football after school today",
    "Grandma is coming to visit us this weekend",
    "Please check if the door is locked before leaving",
    "I found your pen on the desk in the classroom",
    "The school bus will come ten minutes late today",
    "Can you explain this science topic to me once more?",
]


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", text.lower())


class NaiveBayesSpamDetector:
    def __init__(self) -> None:
        self.class_counts: Counter = Counter()
        self.word_counts: dict[str, Counter] = defaultdict(Counter)
        self.vocab: set[str] = set()
        self.total_docs = 0

    def train(self, messages: list[str], labels: list[str]) -> None:
        for message, label in zip(messages, labels):
            self.class_counts[label] += 1
            self.total_docs += 1
            for word in tokenize(message):
                self.word_counts[label][word] += 1
                self.vocab.add(word)

    def _log_probability(self, words: list[str], label: str) -> float:
        log_prob = math.log(self.class_counts[label] / self.total_docs)
        total_words = sum(self.word_counts[label].values())
        vocab_size = len(self.vocab)
        for word in words:
            count = self.word_counts[label].get(word, 0)
            # Laplace smoothing
            log_prob += math.log((count + 1) / (total_words + vocab_size))
        return log_prob

    def predict(self, message: str) -> tuple[str, float]:
        words = tokenize(message)
        scores = {label: self._log_probability(words, label)
                  for label in self.class_counts}
        best = max(scores, key=scores.get)
        # Convert log scores to a simple confidence percentage
        exp_scores = {k: math.exp(v - max(scores.values())) for k, v in scores.items()}
        confidence = exp_scores[best] / sum(exp_scores.values()) * 100
        return best, confidence


def build_dataset() -> tuple[list[str], list[str]]:
    messages = SPAM_MESSAGES + HAM_MESSAGES
    labels = ["spam"] * len(SPAM_MESSAGES) + ["ham"] * len(HAM_MESSAGES)
    return messages, labels


def evaluate() -> NaiveBayesSpamDetector:
    messages, labels = build_dataset()
    pairs = list(zip(messages, labels))
    random.seed(42)
    random.shuffle(pairs)
    split = int(len(pairs) * 0.8)
    train_pairs, test_pairs = pairs[:split], pairs[split:]

    detector = NaiveBayesSpamDetector()
    detector.train([m for m, _ in train_pairs], [l for _, l in train_pairs])

    correct = sum(1 for m, l in test_pairs if detector.predict(m)[0] == l)
    accuracy = correct / len(test_pairs) * 100
    print(f"Trained on {len(train_pairs)} messages, tested on {len(test_pairs)}")
    print(f"Test accuracy: {accuracy:.1f}% ({correct}/{len(test_pairs)} correct)")
    return detector


def main() -> None:
    demo = "--demo" in sys.argv
    detector = evaluate()

    if demo:
        samples = [
            "You won a free prize! Claim your reward now",
            "Can we study together after school tomorrow?",
            "Cheap loans approved instantly, apply today",
            "Please send me the class notes when you are free",
        ]
        print("\nSample predictions:")
        for sample in samples:
            label, confidence = detector.predict(sample)
            print(f"  [{label.upper():4s} {confidence:5.1f}%] {sample}")
        return

    print("\nType a message to classify (or 'quit' to exit):")
    while True:
        try:
            message = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if message.lower() in {"quit", "exit"}:
            break
        if not message:
            continue
        label, confidence = detector.predict(message)
        print(f"Prediction: {label.upper()} (confidence {confidence:.1f}%)")


if __name__ == "__main__":
    main()
