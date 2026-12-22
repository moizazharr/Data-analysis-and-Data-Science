

import os
import re
from google.colab import files
import matplotlib.pyplot as plt
import nltk
from nltk.stem import PorterStemmer
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from textblob import TextBlob
from wordcloud import WordCloud

# 0. Upload CSV from Google Colab (or reuse if already present)
dataset_name = '3) Sentiment dataset.csv'
if not os.path.exists(dataset_name):
    uploaded = files.upload()
    if dataset_name not in uploaded and uploaded:
        dataset_name = next(iter(uploaded))

# Safe stopwords loader (uses NLTK if available, falls back to scikit-learn)
try:
    nltk.download('stopwords', quiet=True)
    from nltk.corpus import stopwords

    stop_words = set(stopwords.words('english'))
except Exception:
    stop_words = set(ENGLISH_STOP_WORDS)

stemmer = PorterStemmer()

# 1. Load dataset
df = pd.read_csv(dataset_name)
df['Text_Clean_Raw'] = df['Text'].astype(str).str.strip()


# 2. Preprocess text (clean, tokenize, remove stopwords, stem)
def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'http\S+|www\S+|@\w+|#\w+', '', text)
    text = re.sub(r'[^a-z\s]', '', text)
    tokens = [
        stemmer.stem(t)
        for t in text.split()
        if t not in stop_words and len(t) > 2
    ]
    return ' '.join(tokens)


df['Cleaned_Text'] = df['Text_Clean_Raw'].apply(preprocess_text)


# 3. Sentiment classification via TextBlob
def classify_sentiment(text):
    pol = TextBlob(text).sentiment.polarity
    if pol > 0.05:
        return pd.Series([pol, 'Positive'])
    elif pol < -0.05:
        return pd.Series([pol, 'Negative'])
    return pd.Series([pol, 'Neutral'])


df[['Polarity', 'Predicted_Sentiment']] = df['Text_Clean_Raw'].apply(
    classify_sentiment
)

# 4. Visualize Sentiment Distribution & Word Clouds
order = ['Positive', 'Neutral', 'Negative']
colors = ['#2ecc71', '#95a5a6', '#e74c3c']
counts = df['Predicted_Sentiment'].value_counts().reindex(order, fill_value=0)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].bar(order, counts.values, color=colors)
axes[0].set_title('Sentiment Distribution')
axes[0].set_xlabel('Sentiment')
axes[0].set_ylabel('Count')

corpus = ' '.join(df['Cleaned_Text'])
wc = WordCloud(width=600, height=400, background_color='white').generate(
    corpus
)
axes[1].imshow(wc, interpolation='bilinear')
axes[1].axis('off')
axes[1].set_title('Preprocessed Text Word Cloud')

plt.tight_layout()
output_img = 'level3_task3_sentiment_analysis.png'
plt.savefig(output_img, dpi=300)
plt.show()

# Optional: download the saved chart back to your computer
# files.download(output_img)
