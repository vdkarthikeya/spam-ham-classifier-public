# Spam/Ham Email Classifier

Binary classifier distinguishing spam from legitimate ("ham") email using engineered text features and logistic regression.

## Problem

Given a labeled set of about 8,300 emails, predict whether an unseen email is spam or ham. Built as a course project for a Data Science course at UC Berkeley, using a real-world email corpus (SpamAssassin public corpus).

## Workflow

```mermaid
flowchart TD
    A["Labeled emails<br/>about 8,300, SpamAssassin corpus"] --> B["Engineer 50+ features"]
    B --> B1["Regex counts: links,<br/>punctuation, dollar signs"]
    B --> B2["HTML and subject-line indicators"]
    B --> B3["Log-scaled length features"]
    B --> B4["Curated spam and ham words"]
    B1 --> C["Feature matrix"]
    B2 --> C
    B3 --> C
    B4 --> C
    C --> D["L1-regularized logistic regression"]
    D --> E["GridSearchCV tunes regularization strength"]
    E --> F["10-fold cross-validation"]
    F --> G["Predict on held-out test set<br/>92.1% accuracy"]
```

## Approach

- Engineered 50+ features from raw email text: regex-based counts of links, punctuation, and dollar signs; HTML and subject-line indicators; log-scaled length features; and a curated spam/ham bag-of-words.
- Trained an L1-regularized Logistic Regression model, using L1 sparsity to retain only the most informative features.
- Tuned regularization strength with GridSearchCV and validated with 10-fold cross-validation.

## Result

**92.1% accuracy** on a held-out leaderboard test set.

## Tools

Python, scikit-learn.

## Code availability

This project was completed as coursework. Per course policy, solution code is not posted publicly here. I am glad to walk through the implementation directly. Reach out at vdkarthikeya@berkeley.edu.
