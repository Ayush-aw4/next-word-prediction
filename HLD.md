# High-Level Design (HLD) — Next-Word Prediction with RNN and LSTM

## 1. Overview
A next-word prediction experiment comparing a SimpleRNN and a 128-unit LSTM using TensorFlow/Keras. The dataset contains 3,038 quotes and 85,271 input-target pairs. A Streamlit application provides the demonstration interface.

## 2. Goals
- Prepare quote text for next-word prediction.
- Train and compare recurrent architectures under a consistent evaluation protocol.
- Demonstrate predictions through a Streamlit UI.
- Diagnose generalization and overfitting.

## 3. Architecture
```text
Quote dataset
    |
    v
Text cleaning / tokenization
    |
    v
Sequence creation (85,271 pairs)
    |
    v
Train / validation split
    |
    +--------------------+
    |                    |
    v                    v
 SimpleRNN            LSTM (128 units)
    |                    |
    v                    v
 Next-word scores     Next-word scores
    |                    |
    +---------+----------+
              |
              v
        Evaluation / comparison
              |
              v
       Streamlit prediction UI
```

## 4. Reported Experiment
- 3,038 quotes.
- 85,271 sequence pairs.
- Compared SimpleRNN and 128-unit LSTM.
- Reported overfitting: approximately 73% training accuracy versus 7–8% validation accuracy.
- Streamlit used for deployment/demo.

## 5. Key Risks
- Quote-level data may be small or repetitive.
- Random pair-level splitting can leak similar sequences across splits; split by original quote before generating pairs where possible.
- Vocabulary coverage and unknown words affect inference.
- Accuracy alone may not reflect useful top-k suggestions.
- Overfitting is a known result and should be disclosed.
