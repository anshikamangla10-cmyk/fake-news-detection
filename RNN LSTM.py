#!/usr/bin/env python
# coding: utf-8

# In[1]:


import pandas as pd 
import matplotlib.pyplot as plt 
import numpy as np 
import tensorflow as tf 
import re 
from tensorflow.keras.preprocessing.text import Tokenizer
import tensorflow as tf
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score
import seaborn as sns 
plt.style.use('ggplot')


# In[ ]:


fake_df = pd.read_csv('Dataset/Fake.csv')
real_df = pd.read_csv('Dataset/True.csv')


# In[ ]:


fake_df.isnull().sum()


# In[ ]:


real_df.isnull().sum()


# In[ ]:


fake_df.subject.unique()


# In[ ]:


real_df.subject.unique()


# In[ ]:


fake_df.drop(['date', 'subject'], axis=1, inplace=True)
real_df.drop(['date', 'subject'], axis=1, inplace=True)


# In[ ]:


fake_df['class'] = 0 
real_df['class'] = 1


# In[ ]:


plt.figure(figsize=(10, 5))
plt.bar('Fake News', len(fake_df), color='orange')
plt.bar('Real News', len(real_df), color='green')
plt.title('Distribution of Fake News and Real News', size=15)
plt.xlabel('News Type', size=15)
plt.ylabel('# of News Articles', size=15)


total_len = len(fake_df) + len(real_df)
plt.figure(figsize=(10, 5))
plt.bar('Fake News', len(fake_df) / total_len, color='orange')
plt.bar('Real News', len(real_df) / total_len, color='green')
plt.title('Distribution of Fake News and Real News', size=15)
plt.xlabel('News Type', size=15)
plt.ylabel('Proportion of News Articles', size=15)


# In[ ]:


print('Difference in news articles:',len(fake_df)-len(real_df))


# In[ ]:


news_df = pd.concat([fake_df, real_df], ignore_index=True, sort=False)
news_df


# In[ ]:


news_df['text'] = news_df['title'] + news_df['text']
news_df.drop('title', axis=1, inplace=True)


# In[ ]:


from sklearn.model_selection import train_test_split
features = news_df['text']
targets = news_df['class']
X_train, X_test, y_train, y_test = train_test_split(features, targets, test_size=0.20, random_state=18)


# In[ ]:


def normalize(data):
    normalized = []
    for i in data:
        i = i.lower()
        # get rid of urls
        i = re.sub(r'https?://\S+|www\.\S+', '', i)
        # get rid of non words and extra spaces
        i = re.sub(r'\W', ' ', i)
        i = re.sub(r'\s+', ' ', i)
        normalized.append(i)
    return normalized


X_train = normalize(X_train)
X_test = normalize(X_test)


# In[ ]:


max_vocab = 20000
tokenizer = Tokenizer(num_words=max_vocab)
tokenizer.fit_on_texts(X_train)


# In[ ]:


# tokenize the text into vectors 
X_train = tokenizer.texts_to_sequences(X_train)
X_test = tokenizer.texts_to_sequences(X_test)


# In[ ]:


X_train = tf.keras.preprocessing.sequence.pad_sequences(X_train, padding='post', maxlen=256)
X_test = tf.keras.preprocessing.sequence.pad_sequences(X_test, padding='post', maxlen=256)


# In[ ]:


model = tf.keras.Sequential([
    tf.keras.layers.Embedding(max_vocab, 128),
    tf.keras.layers.Bidirectional(tf.keras.layers.LSTM(64,  return_sequences=True)),
    tf.keras.layers.Bidirectional(tf.keras.layers.LSTM(16)),
    tf.keras.layers.Dense(64, activation='relu'),
    tf.keras.layers.Dropout(0.5),
    tf.keras.layers.Dense(1)
])

model.summary()


# In[ ]:


early_stop = tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=2, restore_best_weights=True)
model.compile(loss=tf.keras.losses.BinaryCrossentropy(from_logits=True),
              optimizer=tf.keras.optimizers.Adam(1e-4),
              metrics=['accuracy']) 

history = model.fit(X_train, y_train, epochs=10,validation_split=0.1, batch_size=30, shuffle=True, callbacks=[early_stop])


# In[ ]:


history_dict = history.history

acc = history_dict['accuracy']
val_acc = history_dict['val_accuracy']
loss = history_dict['loss']
val_loss = history_dict['val_loss']
epochs = history.epoch

plt.figure(figsize=(12,9))
plt.plot(epochs, loss, 'r', label='Training loss')
plt.plot(epochs, val_loss, 'b', label='Validation loss')
plt.title('Training and validation loss', size=20)
plt.xlabel('Epochs', size=20)
plt.ylabel('Loss', size=20)
plt.legend(prop={'size': 20})
plt.show()

plt.figure(figsize=(12,9))
plt.plot(epochs, acc, 'g', label='Training acc')
plt.plot(epochs, val_acc, 'b', label='Validation acc')
plt.title('Training and validation accuracy', size=20)
plt.xlabel('Epochs', size=20)
plt.ylabel('Accuracy', size=20)
plt.legend(prop={'size': 20})
plt.ylim((0.5,1))
plt.show()


# In[ ]:


model.evaluate(X_test, y_test)


# In[ ]:


pred = model.predict(X_test)

binary_predictions = []

for i in pred:
    if i >= 0.5:
        binary_predictions.append(1)
    else:
        binary_predictions.append(0) 


# In[ ]:


print('Accuracy on testing set:', accuracy_score(binary_predictions, y_test))
print('Precision on testing set:', precision_score(binary_predictions, y_test))
print('Recall on testing set:', recall_score(binary_predictions, y_test))


# In[ ]:


matrix = confusion_matrix(binary_predictions, y_test, normalize='all')
plt.figure(figsize=(16, 10))
ax= plt.subplot()
sns.heatmap(matrix, annot=True, ax = ax)

# labels, title and ticks
ax.set_xlabel('Predicted Labels', size=20)
ax.set_ylabel('True Labels', size=20)
ax.set_title('Confusion Matrix', size=20) 
ax.xaxis.set_ticklabels([0,1], size=15)
ax.yaxis.set_ticklabels([0,1], size=15)


# In[ ]:


e = model.layers[0]
weights = e.get_weights()[0]
print(weights.shape) # shape: (vocab_size, embedding_dim)


# In[2]:


import tensorflow as tf
import pickle
import re

# --- Load model & tokenizer ---
model = tf.keras.models.load_model("rnn_lstm_model.keras", compile=False)
with open("tokenizer.pkl", "rb") as f:
    tokenizer = pickle.load(f)

# --- Set sequence length same as training ---
maxlen = 256

# --- Preprocessing ---
def normalize(text):
    text = text.lower()
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    text = re.sub(r'\W', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    return text

# --- Prediction function ---
def predict_news(news_text):
    cleaned_text = normalize(news_text)
    seq = tokenizer.texts_to_sequences([cleaned_text])
    padded = tf.keras.preprocessing.sequence.pad_sequences(seq, padding='post', maxlen=maxlen)
    prob = tf.sigmoid(model.predict(padded))[0][0].numpy()
    label = "Real News ✅" if prob >= 0.5 else "Fake News 🚨"
    print(f"Text: {news_text}\nPrediction: {label} (Confidence: {prob:.2f})\n")

# Example test samples
test_news = [
    "Breaking News:\"The Reserve Bank of India has announced that it will keep the repo rate unchanged at 6.5% in its latest monetary policy review, citing stable inflation and steady economic growth.\""
    "NASA confirms aliens have landed in California as per anonymous sources."
]

# Preprocess and convert to sequences
cleaned = [normalize(t) for t in test_news]
seq = tokenizer.texts_to_sequences(cleaned)
padded = tf.keras.preprocessing.sequence.pad_sequences(seq, padding='post', maxlen=maxlen)

# Get predictions (apply sigmoid to logits)
probs = tf.sigmoid(model.predict(padded)).numpy().flatten()

# Display results
for text, prob in zip(test_news, probs):
    label = "Real News ✅" if prob >= 0.5 else "Fake News 🚨"
    print(f"Text: {text}\nPrediction: {label} (Confidence: {prob:.2f})\n")


# In[ ]:


import string
new_text = [string]
import re

def normalize(data):
    normalized = []
    for i in data:
        i = i.lower()
        i = re.sub(r'https?://\S+|www\.\S+', '', i)
        i = re.sub(r'\W', ' ', i)
        normalized.append(i)
    return normalized

# Example input
new_text = ["Hello World!", "Visit https://example.com"]
new_text_norm = normalize(new_text)
new_text_norm = normalize(new_text)

# Normalize and tokenize input
new_seq = tokenizer.texts_to_sequences(new_text_norm)
new_seq_pad = tf.keras.preprocessing.sequence.pad_sequences(new_seq, padding='post', maxlen=256)

# ✅ Predict using your model
pred_prob = model.predict(new_seq_pad)

# Extract score and classify
pred_score = pred_prob[0][0]
pred_class = 1 if pred_score >= 0.5 else 0

# Print results
print("Predicted probability:", pred_score)
print("Prediction:", "Real News" if pred_class == 1 else "Fake News")


# In[ ]:





# In[ ]:





# In[ ]:




