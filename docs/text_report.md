# Ticket Text Classification Report

## Dataset
- Total tickets: 900
- Categories: ['app_or_account', 'food_quality', 'late_delivery', 'payment_failure', 'refund_status', 'wrong_or_missing_item']
- Training samples: 720
- Testing samples: 180

## Text preprocessing
- Lowercase conversion.
- URLs, mentions, hashtags and order references removed.
- Punctuation and numeric characters removed.
- English stopwords removed for the classical pipeline.
- Porter stemming used for the classical pipeline.
- MiniLM receives lightly cleaned text without stemming.

## Bag of Words and TF-IDF
- BoW vocabulary size: 194
- BoW matrix shape: [900, 194]
- TF-IDF vocabulary size: 852
- TF-IDF matrix shape: [900, 852]
- TF-IDF sparsity: 0.9831

## TF-IDF + Logistic Regression
- Accuracy: 0.9833
- Macro-F1: 0.9833

### Per-class metrics
- app_or_account: precision=0.9667, recall=0.9667, F1=0.9667
- food_quality: precision=1.0000, recall=1.0000, F1=1.0000
- late_delivery: precision=0.9667, recall=0.9667, F1=0.9667
- payment_failure: precision=0.9677, recall=1.0000, F1=0.9836
- refund_status: precision=1.0000, recall=1.0000, F1=1.0000
- wrong_or_missing_item: precision=1.0000, recall=0.9667, F1=0.9831

### Confusion matrix
```text
[[29, 0, 0, 1, 0, 0], [0, 30, 0, 0, 0, 0], [1, 0, 29, 0, 0, 0], [0, 0, 0, 30, 0, 0], [0, 0, 0, 0, 30, 0], [0, 0, 1, 0, 0, 29]]
```

## MiniLM + PyTorch MLP
- Embedding model: sentence-transformers/all-MiniLM-L6-v2
- Embedding dimension: 384
- Accuracy: 0.9778
- Macro-F1: 0.9779

### Per-class metrics
- app_or_account: precision=0.9355, recall=0.9667, F1=0.9508
- food_quality: precision=1.0000, recall=0.9667, F1=0.9831
- late_delivery: precision=1.0000, recall=0.9667, F1=0.9831
- payment_failure: precision=0.9677, recall=1.0000, F1=0.9836
- refund_status: precision=0.9667, recall=0.9667, F1=0.9667
- wrong_or_missing_item: precision=1.0000, recall=1.0000, F1=1.0000

### Confusion matrix
```text
[[29, 0, 0, 1, 0, 0], [0, 29, 0, 0, 1, 0], [1, 0, 29, 0, 0, 0], [0, 0, 0, 30, 0, 0], [1, 0, 0, 0, 29, 0], [0, 0, 0, 0, 0, 30]]
```

## Model comparison
- TF-IDF Logistic Regression macro-F1: 0.9833
- MiniLM MLP macro-F1: 0.9779
- Selected routing model: TF-IDF Logistic Regression

## Training configuration
- Stratified 80/20 train/test split.
- Random state: 42.
- MLP: 100 epochs, Adam optimizer, cross-entropy loss.
- Dropout regularization.

## Preprocessing examples
### Example 1
- Original: I was promised a refund but nothing has come back to my account, very disappointed!!!
- Cleaned: i was promised a refund but nothing has come back to my account very disappointed
- After stopword removal and stemming: promis refund noth come back account disappoint

### Example 2
- Original: GOT PANEER INSTEAD OF CHICKEN, WRONG ITEM DELIVERED, THIS IS URGENT
- Cleaned: got paneer instead of chicken wrong item delivered this is urgent
- After stopword removal and stemming: got paneer instead chicken wrong item deliv urgent

### Example 3
- Original: CARD WAS CHARGED AND THE APP SAYS PAYMENT PENDING, THIS IS URGENT
- Cleaned: card was charged and the app says payment pending this is urgent
- After stopword removal and stemming: card charg app say payment pend urgent

### Example 4
- Original: incomplete order delivered, the raita is absent https://help.example.com/t/6474
- Cleaned: incomplete order delivered the raita is absent
- After stopword removal and stemming: incomplet order deliv raita absent

### Example 5
- Original: order delayed by almost an hour, nobody is updating me, thanks
- Cleaned: order delayed by almost an hour nobody is updating me thanks
- After stopword removal and stemming: order delay almost hour nobodi updat thank

## Manual TF-IDF calculation
- Term frequency (TF) = number of times a term occurs in a document / total terms in that document.
- Smoothed inverse document frequency (IDF) = log((1 + N) / (1 + df)) + 1.
- TF-IDF = TF × IDF, followed by L2 normalization in scikit-learn.

### Worked example
- Corpus: Document 1 = 'late delivery late'; Document 2 = 'refund pending'.
- N = 2 documents; the term 'late' appears twice in Document 1, which has 3 terms.
- TF('late') = 2 / 3 = 0.6667.
- Document frequency df('late') = 1.
- IDF('late') = log((1 + 2) / (1 + 1)) + 1 = log(1.5) + 1 = 1.4055.
- Unnormalized TF-IDF = 0.6667 × 1.4055 = approximately 0.9370.
- The final value is adjusted by L2 normalization across the document's feature vector.

## Five most informative TF-IDF terms
- refund: maximum absolute class coefficient = 4.4157
- packag: maximum absolute class coefficient = 3.1033
- cancel: maximum absolute class coefficient = 2.9923
- minut: maximum absolute class coefficient = 2.8351
- payment: maximum absolute class coefficient = 2.7786

## Stemming versus lemmatization
1. Stemming removes word endings using rules and may produce non-dictionary roots; lemmatization returns a valid dictionary lemma.
2. Stemming is generally faster and simpler; lemmatization uses vocabulary and linguistic analysis and is usually more computationally expensive.
3. For example, stemming 'studies' may produce 'studi', while lemmatization produces 'study'.

## Misclassified examples
- Model: TF-IDF Logistic Regression; Actual: wrong_or_missing_item; Predicted: late_delivery; Text: MY COLD COFFEE WAS NOT IN THE PACKAGE AT ALL, ALSO THE DELIVERY PARTNER IS TAKING FOREVER AND THE TRACKER IS STUCK order #ORD000288 @support #worstservice
- Model: TF-IDF Logistic Regression; Actual: late_delivery; Predicted: app_or_account; Text: the delivery partner is taking forever and the tracker is stuck, also the promo code field does not load and the screen goes blank
- Model: TF-IDF Logistic Regression; Actual: app_or_account; Predicted: payment_failure; Text: unable to update my delivery address in the application, also the wallet payment did not go through yet money is gone order #ORD001761
- Model: MiniLM + PyTorch MLP; Actual: refund_status; Predicted: app_or_account; Text: cancelled my order last week and the money has not returned, also the app crashes every time I open the cart, thanks order #ORD000755 @support #worstservice
- Model: MiniLM + PyTorch MLP; Actual: food_quality; Predicted: refund_status; Text: The food was cold and tasted stale when it arrived, also i was promised a refund but nothing has come back to my account, this is urgent!!!