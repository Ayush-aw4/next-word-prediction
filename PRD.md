# Product Requirements Document (PRD) — Next-Word Prediction with RNN and LSTM

## 1. Product Summary
A learning and demonstration application that predicts likely next words from a user-entered text prefix, while comparing SimpleRNN and LSTM approaches.

## 2. Problem
Next-word prediction is a practical way to understand sequence modeling. The project demonstrates how recurrent neural networks learn from text and how model architecture affects results.

## 3. Target Users
- Students learning NLP and recurrent networks.
- Developers comparing a basic RNN with an LSTM.
- Users exploring a lightweight text-prediction demo.

## 4. User Stories
- As a user, I can enter a partial sentence.
- As a user, I can view one or more suggested next words.
- As a user, I can try different prefixes.
- As a developer, I can train both model variants.
- As a reviewer, I can compare train and validation performance.

## 5. Functional Requirements
1. Load the quote dataset.
2. Clean and tokenize text.
3. Generate next-word training examples.
4. Train SimpleRNN and 128-unit LSTM models.
5. Evaluate both using the same split and metric.
6. Save model and tokenizer artifacts.
7. Accept text input in Streamlit.
8. Display predicted next-word suggestions.
9. Handle empty input and out-of-vocabulary tokens.

## 6. Non-Functional Requirements
- Consistent preprocessing at training and inference.
- Reproducible data split and training configuration.
- Clear display of model limitations.
- Simple local setup and launch instructions.

## 7. Acceptance Criteria
- Training pipeline creates the documented sequence pairs.
- Both architectures can be trained and evaluated.
- Streamlit loads the saved model and tokenizer.
- A valid prefix returns next-word predictions.
- README reports the observed train/validation gap honestly.

## 8. Reported Results and Limitations
The experiment used 3,038 quotes and 85,271 pairs. Training accuracy was approximately 73%, while validation accuracy was approximately 7–8%, indicating overfitting or a potential data/evaluation issue. Do not present the model as a reliable predictive keyboard without further validation.

## 9. Release Checklist
- [ ] Dataset provenance and license
- [ ] Preprocessing and vocabulary description
- [ ] Split strategy and leakage checks
- [ ] Model architecture and hyperparameters
- [ ] Saved model and tokenizer instructions
- [ ] Streamlit launch instructions
- [ ] Sample inputs/outputs
- [ ] Limitations and future improvements
