from django.shortcuts import render
import joblib
import os

# Load model and vectorizer
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
model_path = os.path.join(BASE_DIR, 'model', 'resume_model.pkl')
vectorizer_path = os.path.join(BASE_DIR, 'model', 'tfidf_vectorizer.pkl')

model = joblib.load(model_path)
vectorizer = joblib.load(vectorizer_path)

def get_strength(score):
    if score >= 80:
        return "Strong"
    elif score >= 50:
        return "Average"
    else:
        return "Weak"

def analyze_resume(request):
    result = None
    if request.method == 'POST':
        resume_text = request.POST.get('resume_text', '')
        if resume_text:
            X = vectorizer.transform([resume_text])
            prediction = model.predict(X)[0]
            score = model.predict_proba(X).max() * 100  # Resume strength %
            strength = get_strength(score)
            result = {
                'role': prediction,
                'percentage': round(score, 2),
                'strength': strength
            }
    return render(request, 'analyzer.html', {'result': result})
