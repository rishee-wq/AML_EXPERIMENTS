import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Expanded sample data for better visualizations
data = {
    'text': [
        'Free entry in 2 a wkly comp to win FA Cup final tkts 21st May 2005.',
        'Nah I don\'t think he goes to usf, he lives around here though',
        'Even my brother is not like to speak with me. They treat me like aids patent.',
        'As per your request \'Melle Melle\' has been set as your callertune.',
        'WINNER!! As a valued network customer you have been selected to receive a £900 prize reward!',
        'Had your mobile 11 months or more? U R entitled to Update to the latest colour mobiles with camera for Free!',
        'I\'m gonna be home soon and i don\'t want to talk about this stuff anymore tonight, k?',
        'SIX chances to win CASH! From 100 to 20,000 pounds txt> CSH11 and send to 87575.',
        'URGENT! You have won a 1 week FREE membership in our £100,000 Prize Jackpot!',
        'I\'ve been searching for the right words to thank you for this breather.',
        'I HAVE A DATE ON SUNDAY WITH WILL!!',
        'XXXMobileMovieClub: To use your credit, click the WAP link in the next txt message.',
        'Oh k...i\'m watching here:)',
        'Eh u remember how 2 spell his name... Yes i did.',
        'Fine if that’s the way u feel. That’s the way its gota b',
        'England v Macedonia - dont miss the goals/team news. Txt ur national team to 87077.',
        'Is that seriously how you spell his name?',
        'I‘m going to try for 2 months ha ha only joking',
        'So ü pay first lar... Then when is da stock comin...',
        'Aft i finish my lunch then i go str down lor. Ard 3 smth lor.',
        'URGENT! Your mobile No 07808726822 was awarded a £2,000 Bonus Caller Prize.',
        'Congratulations! You have won a 1000 cash prize. Call 09066364311 to claim.',
        'Get a free ringtone for your phone. Send FREE to 8007.',
        'Call me back when you are free. I need to talk about the project.',
        'Hey, are we still meeting for dinner tonight?',
        'I will be late for the meeting, please start without me.',
    ],
    'label': [
        'spam', 'ham', 'ham', 'ham', 'spam', 'spam', 'ham', 'spam', 'spam', 'ham',
        'ham', 'spam', 'ham', 'ham', 'ham', 'spam', 'ham', 'ham', 'ham', 'ham',
        'spam', 'spam', 'spam', 'ham', 'ham', 'ham'
    ]
}

df = pd.DataFrame(data)

# 1. Class Distribution
plt.figure(figsize=(6,4))
sns.countplot(x='label', data=df, palette='viridis')
plt.title('Class Distribution (Ham vs Spam)')
plt.savefig('class_distribution.png')

# 2. Message Length Distribution
df['length'] = df['text'].apply(len)
plt.figure(figsize=(8,5))
sns.histplot(data=df, x='length', hue='label', kde=True, element="step")
plt.title('Message Length Distribution')
plt.savefig('length_distribution.png')

# 3. Word Clouds
spam_words = ' '.join(list(df[df['label'] == 'spam']['text']))
ham_words = ' '.join(list(df[df['label'] == 'ham']['text']))

plt.figure(figsize=(10, 5))
plt.subplot(1, 2, 1)
wordcloud_spam = WordCloud(width=500, height=500, background_color='black').generate(spam_words)
plt.imshow(wordcloud_spam)
plt.title('Spam Word Cloud')
plt.axis('off')

plt.subplot(1, 2, 2)
wordcloud_ham = WordCloud(width=500, height=500, background_color='white').generate(ham_words)
plt.imshow(wordcloud_ham)
plt.title('Ham Word Cloud')
plt.axis('off')
plt.savefig('wordclouds.png')

# --- Machine Learning Part ---
df['label_num'] = df['label'].map({'ham': 0, 'spam': 1})
X = df['text']
y = df['label_num']

cv = CountVectorizer()
X = cv.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

model = MultinomialNB()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

# 4. Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6,4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Ham', 'Spam'], yticklabels=['Ham', 'Spam'])
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix')
plt.savefig('confusion_matrix.png')

print("--- Model Evaluation ---")
print(f"Accuracy: {accuracy_score(y_test, y_pred)}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))
print("\nAll visualizations saved: 'class_distribution.png', 'length_distribution.png', 'wordclouds.png', 'confusion_matrix.png'")
