# Low-Level Design (LLD) — Next-Word Prediction with RNN and LSTM

## 1. Modules
| Module | Responsibility |
|---|---|
| Data reader | Load the quote dataset |
| Text cleaner | Normalize text according to documented rules |
| Tokenizer | Build/load vocabulary and map tokens to IDs |
| Sequence builder | Generate prefix-to-next-token examples |
| Splitter | Create train/validation/test splits without quote leakage |
| Model builder | Build SimpleRNN and 128-unit LSTM variants |
| Trainer | Compile, train and record model history |
| Evaluator | Calculate accuracy and compare models |
| Predictor | Convert user text to model input and rank likely next words |
| Streamlit app | Collect text and display predictions |

## 2. Data Preparation
1. Load and validate quote records.
2. Apply deterministic cleaning.
3. Tokenize text and create vocabulary.
4. Convert each quote into prefix/next-token pairs.
5. Split by source quote before pair expansion where feasible.
6. Pad or truncate sequences to the configured length.
7. Persist tokenizer and sequence-length configuration for inference.

The resume confirms the dataset and pair counts but does not specify the exact cleaning rules, vocabulary size, sequence length or split ratio. Record those from the notebook/code.

## 3. Model Design
Two model variants are compared:
- SimpleRNN baseline.
- LSTM with 128 recurrent units.

Document the actual embedding dimension, input length, dropout, dense/output layer, activation, loss, optimizer and batch size from the implementation.

## 4. Prediction Flow
1. Receive a text prefix.
2. Apply the same cleaning/tokenization used in training.
3. Convert tokens to IDs.
4. Pad/truncate to the model's expected input length.
5. Run inference.
6. Rank output probabilities.
7. Convert selected token IDs back to words.
8. Display predictions in Streamlit.

## 5. Persistence
Save the trained model and tokenizer/vocabulary together. The tokenizer configuration must match the model vocabulary exactly. Record model version and preprocessing settings.

## 6. Tests
- Empty and whitespace-only input.
- Unknown-token handling.
- Input padding/truncation.
- Output dimension equals vocabulary size.
- Predicted token IDs decode correctly.
- Model and tokenizer reload successfully.
- Reproducible evaluation split.
- UI handles invalid input and missing model files.

## 7. Known Evaluation Issue
The reported train accuracy (~73%) versus validation accuracy (~7–8%) indicates substantial overfitting or a possible split/preprocessing mismatch. Investigate quote-level splitting, vocabulary coverage, sequence duplication, model capacity and regularization before claiming useful generalization.
