# Spam/Ham Email Classifier

Binary classifier distinguishing spam from legitimate ("ham") email using
engineered text features and logistic regression.

## Problem

Given a labeled set of ~8,300 emails, predict whether an unseen email is
spam or ham. Built as a course project for a Data Science course at UC
Berkeley, using a real-world email corpus (SpamAssassin public corpus).

## Approach

- Engineered 50+ features from raw email text: regex-based counts of
  links, punctuation, and dollar signs; HTML and subject-line indicators;
  log-scaled length features; and a curated spam/ham bag-of-words.
- Trained an L1-regularized Logistic Regression model, using L1 sparsity
  to retain only the most informative features.
- Tuned regularization strength with GridSearchCV and validated with
  10-fold cross-validation.

## Result

**92.1% accuracy** on a held-out leaderboard test set.

## Code availability

This project was completed as coursework. Per course policy, solution
code isn't posted publicly here. I'm glad to walk through the
implementation directly — reach out at vdkarthikeya@berkeley.edu.
