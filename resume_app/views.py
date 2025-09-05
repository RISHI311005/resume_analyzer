from django.shortcuts import render
from .forms import ResumeForm
import joblib
from PyPDF2 import PdfReader
import docx

# 🧠 Manual mapping of encoded roles
role_map = {
    0: 'Data Analyst',
    1: 'Software Engineer',
    2: 'Web Developer',
    3: 'Machine Learning Engineer',
    4: 'Project Manager',
    5: 'DevOps Engineer',
    # Add more if your model uses other roles
}

# 🧠 Map scores to labels and percentages
label_map = {0: 'Weak', 1: 'Average', 2: 'Strong'}
percent_map = {0: '45%', 1: '65%', 2: '85%'}

def extract_text_from_resume(file):
    try:
        if file.name.endswith('.pdf'):
            reader = PdfReader(file)
            return ' '.join(page.extract_text() or '' for page in reader.pages)
        elif file.name.endswith('.docx'):
            doc = docx.Document(file)
            return ' '.join(p.text for p in doc.paragraphs)
    except Exception as e:
        print(f"❌ Error reading file: {e}")
    return ''

def analyze_resume(request):
    result = None
    if request.method == 'POST':
        form = ResumeForm(request.POST, request.FILES)
        if form.is_valid():
            resume_file = request.FILES['resume']
            resume_text = extract_text_from_resume(resume_file)

            # 🔍 Load the model
            model_data = joblib.load('model/resume_model.pkl')
            vectorizer = model_data['vectorizer']
            role_model = model_data['role_model']
            score_model = model_data['score_model']

            # ✨ Predict role and score
            features = vectorizer.transform([resume_text])
            role_encoded = role_model.predict(features)[0]
            role_pred = role_map.get(role_encoded, 'Unknown')

            score_pred = score_model.predict(features)[0]

            result = {
                'role': role_pred,
                'score': label_map.get(score_pred, 'Unknown'),
                'percent': percent_map.get(score_pred, '0%')
            }
    else:
        form = ResumeForm()

    return render(request, 'analyzer.html', {'form': form, 'result': result})
