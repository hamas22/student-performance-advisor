"""Train the score model used for a student-entered profile.

The target is average assessment score from 0 to 100. This does not train a
Pass/Fail classifier and does not overwrite trained_model.pkl or risk_model.pkl.
"""
from train_regression import train


if __name__ == "__main__":
    train()
