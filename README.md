# Bank Customer Churn Prediction (ANN)

An artificial neural network that predicts whether a bank customer will leave the bank, with a Streamlit web app to try it out.

## Demo

![Streamlit app](images/streamlit_app.png)

## Dataset

`Churn_Modelling.csv` has 10,000 customers, of whom about 20% exited. The target column is `Exited`.

## Approach

1. Dropped the identifier columns (`RowNumber`, `CustomerId`, `Surname`).
2. Label encoded `Gender` and one-hot encoded `Geography`.
3. Split into train and test sets, then standardised the features.
4. Trained an ANN: 64 (ReLU), 32 (ReLU), 1 (sigmoid).
5. Used the Adam optimizer, binary cross-entropy loss and early stopping (patience 10).

## Training

Loss per epoch, from TensorBoard:

![Epoch loss](images/epoch_loss.png)

## Project files

| File | Purpose |
|---|---|
| `experiments.ipynb` | Preprocessing, training and saving the model |
| `prediction.ipynb` | Prediction for a single customer |
| `app.py` | Streamlit web app |
| `model.h5` | Trained model |
| `*.pkl` | Fitted encoders and scaler |
| `requirements.txt` | Python dependencies |

## How to run

```bash
git clone https://github.com/20456Abhay/ANN-Classification-Churn.git
cd ANN-Classification-Churn
conda create -p venv python=3.14 -y
conda activate ./venv
pip install -r requirements.txt
streamlit run app.py
```

To view the training curves after running `experiments.ipynb` (the `logs` folder is not in the repository):

```bash
tensorboard --logdir logs/fit
```

## Tech stack

Python, TensorFlow/Keras, scikit-learn, pandas, TensorBoard, Streamlit