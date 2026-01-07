from flask import Flask, request, jsonify, render_template
import os
import re
import pdfplumber
from googlesearch import search
import openai
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)
UPLOAD_FOLDER = 'uploads'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

openai.api_key = ""

def extract_text_from_pdf(pdf_path):
    text = ""
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            if page.extract_text():
                text += page.extract_text()
    return text

#Funcție pentru căutarea pe Google
def search_google(query, num_results=5):
    results = []
    for result in search(query, stop=num_results):
        results.append(result)
    return results

def ask_gpt(question, context=""):
    context = context[:3000]
    prompt = f"Context:\n{context}\nÎntrebare: {question}\nRăspuns:"

    response = openai.ChatCompletion.create(
        model="gpt-4",  
        messages=[
            {"role": "system", "content": "Ești un asistent virtual care răspunde clar și concis."},
            {"role": "user", "content": prompt}
        ],
        max_tokens=200, 
    )
    return response['choices'][0]['message']['content'].strip()

#Funcție pentru a calcula acuratețea răspunsului
def calculate_accuracy(question, answer, context):
    vectorizer = TfidfVectorizer().fit_transform([question, answer, context])
    vectors = vectorizer.toarray()
    similarity = cosine_similarity([vectors[0]], vectors[1:])
    return similarity[0][0] * 100 

#Funcție pentru a combina textul din toate PDF-urile stocate
def get_all_pdf_text():
    all_text = ""
    pdf_sources = []
    for file_name in os.listdir(UPLOAD_FOLDER):
        if file_name.endswith('.pdf'):
            file_path = os.path.join(UPLOAD_FOLDER, file_name)
            pdf_text = extract_text_from_pdf(file_path)
            print(f"Conținut extras din {file_name}: {pdf_text[:500]}") 
            if pdf_text.strip():
                print(f"Fișierul {file_name} nu conține text valid. Este posibil să fie scanat sau gol.")
                continue  #Verificăm dacă PDF-ul nu este gol
                all_text += pdf_text + "\n"
                pdf_sources.append(file_name)
    return all_text, pdf_sources


def highlight_relevant_sentences(question, pdf_text, threshold=0.3):
    #Împărțim textul în propoziții
    sentences = re.split(r'(?<!\w\.\w.)(?<![A-Z][a-z]\.)(?<=\.|\?)\s', pdf_text)
    vectorizer = TfidfVectorizer().fit_transform([question] + sentences)
    vectors = vectorizer.toarray()

    #Calculăm similaritatea întrebării cu fiecare propoziție
    similarities = cosine_similarity([vectors[0]], vectors[1:])[0]

    #Selectăm propozițiile cu o similaritate peste pragul dat
    highlighted_sentences = [
        sentence for sentence, similarity in zip(sentences, similarities) if similarity > threshold
    ]

    return highlighted_sentences

@app.route('/')
def index():
    return render_template('index.html')


@app.route('/ask', methods=['POST'])
def ask_question():
    question = request.form.get('question')
    pdf_file = request.files.get('pdf')

    
    context = ""
    pdf_sources = []
    highlights = {}

    # Dacă utilizatorul a încărcat un PDF, îl procesăm
    if pdf_file:
        pdf_path = os.path.join(app.config['UPLOAD_FOLDER'], pdf_file.filename)
        pdf_file.save(pdf_path)
        try:
            pdf_text = extract_text_from_pdf(pdf_path)
            context += pdf_text
            pdf_sources.append(pdf_file.filename)
            highlights[pdf_file.filename] = highlight_relevant_sentences(question, pdf_text) 
        except Exception as e:
            return jsonify({'error': f"Eroare la citirea PDF-ului: {str(e)}"})

    
    all_pdf_texts = {}
    for file_name in os.listdir(UPLOAD_FOLDER):
        if file_name.endswith('.pdf'):
            file_path = os.path.join(UPLOAD_FOLDER, file_name)
            pdf_text = extract_text_from_pdf(file_path)
            all_pdf_texts[file_name] = pdf_text
            highlights[file_name] = highlight_relevant_sentences(question, pdf_text)

    #Construim contextul general din toate PDF-urile
    context += "\n".join(all_pdf_texts.values())

    if not context.strip():
        context += " "

    #Adaugăm linkuri de la Google
    google_results = search_google(question)
    for url in google_results[:3]:
        context += f"\nInformație găsită pe: {url}"

    answer = ask_gpt(question, context)

    #Identificăm PDF-urile relevante pe baza similarității cosinus
    relevant_pdfs = []
    for pdf_name, pdf_text in all_pdf_texts.items():
        vectorizer = TfidfVectorizer().fit_transform([question, pdf_text])
        vectors = vectorizer.toarray()
        similarity = cosine_similarity([vectors[0]], vectors[1:])[0][0]
        print(f"Similaritate între întrebare și {pdf_name}: {similarity}")

        if similarity > 0.1:
            relevant_pdfs.append(pdf_name)

    accuracy = calculate_accuracy(question, answer, context)

    return jsonify({
        'question': question,
        'answer': answer,
        'accuracy': f"{accuracy:.2f}%",
        'google_links': google_results,
        'pdf_sources': relevant_pdfs if relevant_pdfs else "Nu au fost găsite PDF-uri relevante.",
        'highlights': highlights  
    })

if __name__ == '__main__':
    app.run(debug=True)
