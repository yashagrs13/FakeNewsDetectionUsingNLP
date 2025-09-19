import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import PassiveAggressiveClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import joblib
import nltk
from nltk.corpus import stopwords
import string
import os
import matplotlib.pyplot as plt
import seaborn as sns

# Only downloads if not already available
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')


# Load dataset
df = pd.read_csv('data/fake_or_real_news.csv')
print("\n✅ Dataset loaded successfully!")
print("📊 Number of records:", df.shape[0])
print("🔍 Label distribution:\n", df['label'].value_counts())
print("📝 Sample data:\n", df[['title', 'text', 'label']].head())

# Map labels and Drop null/empty
df = df[['text', 'label']].dropna()
df['text'] = df['text'].astype(str).apply(lambda x: x.strip())
df = df[df['text'] != '']
print("\n✅ Rows after dropping null/empty:", len(df))

# Remove duplicates
df = df.drop_duplicates(subset='text')
print(f"\n❌ Duplicates removed. Remaining records: {len(df)}")

# Remove very short texts
df = df[df['text'].apply(lambda x: len(x) > 30)]
print(f"\n✅ Removed short/noisy texts. Remaining records: {len(df)}")

# Preprocessing
print("\n✅ Preprocessing text...")
stop_words = set(stopwords.words('english'))

def clean_text(text):
    text = text.lower()
    text = ''.join([char for char in text if char not in string.punctuation])
    tokens = text.split()
    tokens = [word for word in tokens if word not in stop_words]
    return ' '.join(tokens)

# Apply preprocessing/cleaning
df['text'] = df['text'].apply(clean_text)
df = df[df['text'].str.strip() != '']
print("\n✅ Rows after cleaning:", len(df))

# Final check
if df.empty:
    raise ValueError("❌ Cleaned dataset is empty! Check preprocessing steps or input data.")

# Sample cleaned text
print("\n📝 Sample cleaned text:\n", df['text'].head())

# Split
print("\n🔀 Splitting dataset into train and test...")
X_train, X_test, y_train, y_test = train_test_split(df['text'], df['label'], test_size=0.2, random_state=7)
print(f"📚 Number of training samples: {len(X_train)}")
print(f"🧪 Number of test samples: {len(X_test)}")

# Vectorization
print("\n📐 Vectorizing text using TF-IDF...")
vectorizer = TfidfVectorizer(max_df=0.8, min_df=5, ngram_range=(1,2))
tfidf_train = vectorizer.fit_transform(X_train)
tfidf_test = vectorizer.transform(X_test)

# Model
print("\n🤖 Training model with PassiveAggressiveClassifier...")
model = PassiveAggressiveClassifier(max_iter=50)
model.fit(tfidf_train, y_train)

# Evaluate
print("\n📊 Evaluating model...")
y_pred = model.predict(tfidf_test)
score = accuracy_score(y_test, y_pred)
print(f"Accuracy: {round(score*100, 2)}%")
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("📋 Classification Report:\n", classification_report(y_test, y_pred))

# Save
print("\n💾 Saving model and vectorizer...")
os.makedirs('model', exist_ok= True)
joblib.dump(model, 'model/model.pkl')
joblib.dump(vectorizer, 'model/vectorizer.pkl')
print("✅ Model saved in 'model/' directory.")



# ---------------------------
# 📊 1. Confusion Matrix Heatmap
# ---------------------------
plt.figure(figsize=(6,5))
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Predicted Fake', 'Predicted Real'], yticklabels=['Actual Fake', 'Actual Real'])
plt.title('Confusion Matrix')
plt.xlabel('Prediction')
plt.ylabel('Actual')
plt.tight_layout()
plt.savefig('model/confusion_matrix.png')
plt.close()
print("✅ Saved: Confusion Matrix Heatmap")

# ---------------------------
# 📊 2. Label Distribution
# ---------------------------
plt.figure(figsize=(5,4))
sns.countplot(data=df, x='label', palette='Set2')
plt.title('Label Distribution')
plt.xlabel('Label (0: Fake, 1: Real)')
plt.ylabel('Count')
plt.tight_layout()
plt.savefig('model/label_distribution.png')
plt.close()
print("✅ Saved: Label Distribution Plot")

# ---------------------------
# 📊 3. Top TF-IDF Features (Fake vs Real)
# ---------------------------
def plot_top_tfidf_words(class_label, label_name, n=20):
    class_index = np.where(y_train == class_label)[0]
    class_tfidf = tfidf_train[class_index].mean(axis=0).A1
    top_indices = np.argsort(class_tfidf)[-n:]
    top_features = [vectorizer.get_feature_names_out()[i] for i in top_indices]
    top_values = class_tfidf[top_indices]

    plt.figure(figsize=(8,4))
    sns.barplot(x=top_values, y=top_features, palette='viridis')
    plt.title(f'Top {n} TF-IDF Features for {label_name}')
    plt.xlabel('Average TF-IDF Score')
    plt.tight_layout()
    plt.savefig(f'model/top_words_{label_name.lower()}.png')
    plt.close()
    print(f"✅ Saved: Top TF-IDF Words for {label_name}")

plot_top_tfidf_words(0, 'Fake')
plot_top_tfidf_words(1, 'Real')
