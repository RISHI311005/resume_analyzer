import pandas as pd
import os
import re
import string
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder

print("🚀 Starting training...")

# Load dataset
df = pd.read_csv(r"C:\Users\RISHI\Documents\Resume dataset.csv")
print("✅ Dataset loaded:", df.shape)

# Clean resume text
def clean_resume(text):
    text = re.sub(r'http\S+\s*', ' ', text)
    text = re.sub(r'RT|cc', ' ', text)
    text = re.sub(r'#\S+', '', text)
    text = re.sub(r'@\S+', ' ', text)
    text = re.sub('[%s]' % re.escape(string.punctuation), ' ', text)
    text = re.sub(r'[^\x00-\x7f]', r' ', text)
    text = re.sub(r'\s+', ' ', text)
    return text

df['cleaned_resume'] = df['Resume'].apply(clean_resume)

# Create simple score mapping
score_map = {
    'Data Science': 2,
    'HR': 1,
    'Advocate': 1,
    'Arts': 0,
    'Web Designing': 2,
    'Mechanical Engineer': 1,
    'Sales': 1,
    'Health and fitness': 2,
    'Civil Engineer': 0,
    'Java Developer': 2,
    'Business Analyst': 2,
    'Blockchain': 2,
    'Testing': 1,
    'DotNet Developer': 1,
    'Network Security Engineer': 2,
    'Operations Manager': 1,
    'Python Developer': 2,
    'Electrical Engineering': 0,
    'PMO': 1,
    'Database': 2
}

# Map scores and clean NaNs
df['score'] = df['Category'].map(score_map)
df = df.dropna(subset=['score'])
print("🧹 Cleaned rows with missing score mapping. Remaining:", df.shape)

# Encode roles
label_encoder = LabelEncoder()
df['encoded_role'] = label_encoder.fit_transform(df['Category'])

# TF-IDF vectorizer
tfidf = TfidfVectorizer(stop_words='english', max_features=1500)
X = tfidf.fit_transform(df['cleaned_resume'])

# Define target variables
y_role = df['encoded_role']
y_score = df['score']

# Train-test split
X_train, X_test, y_role_train, y_role_test, y_score_train, y_score_test = train_test_split(
    X, y_role, y_score, test_size=0.2, random_state=42
)

# Train role prediction model
role_model = LogisticRegression(max_iter=1000)
role_model.fit(X_train, y_role_train)

# Train score prediction model
score_model = LogisticRegression(max_iter=1000)
score_model.fit(X_train, y_score_train)

# Save models
model_dir = 'model'
os.makedirs(model_dir, exist_ok=True)
joblib.dump(
    {
        'role_model': role_model,
        'score_model': score_model,
        'vectorizer': tfidf,
        'label_encoder': label_encoder
    },
    os.path.join(model_dir, 'resume_model.pkl')
)

print("✅ Model training and scoring complete!")
print("💾 Models saved to /model/resume_model.pkl")
