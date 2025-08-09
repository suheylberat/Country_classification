# Country_classification
This repo uses the recurrent neural network structure in pytoch to predict the country to which cities and towns belong. This project is my first train project and I got to know the rnn structure with this project. I got the codes from Patrick Loeber's video and I learnt the retraining structure using gpts such as Chatgpt and Claude. I copied the codes from the video, because it is my first project and experience, but I am also uploading the first file I wrote the codes to show how much effort I made while understanding it and to show how willing I am to understand it, called rnnexample. You can see many explanations in Turkish and English. 
I got the data from chatgpt so there may be inaccuracies. I would be grateful if you warn me.

I hope it was a good project. Thank you for reading.

## Real/Fake Text Classification (Character-level RNN)

A new module has been added to classify text authenticity (Real vs Fake) using a simple character-level RNN.

- Data location: `country classification/data/authenticity/`
  - Provide two text files with one example per line: `Real.txt` and `Fake.txt` (sample files included).
- Training/Inference script: `country classification/codes/text_auth_rnn.py`

### How to run

1. (Optional) Add more examples to `Real.txt` and `Fake.txt`.
2. Run the training and interactive predictor:

```bash
python3 "country classification/codes/text_auth_rnn.py"
```

After a brief training, you can type any text and the model will predict `Real` or `Fake` with a confidence score. Adjust `n_iters` in `fit()` inside the script for longer training.

### Alternative: scikit-learn (no PyTorch required)

You can also train a simple TF-IDF + Logistic Regression classifier:

```bash
python3 "country classification/codes/text_auth_sklearn.py"
```

This will print validation accuracy and then let you type text to classify as Real/Fake.
