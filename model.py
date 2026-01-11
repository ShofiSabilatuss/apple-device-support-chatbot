import pandas as pd
import nltk
import string
import os

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from nltk.corpus import stopwords
from googletrans import Translator

translator = Translator()

# ===== LOAD DATASET =====
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "dataset", "apple_support.csv")

data = pd.read_csv(DATA_PATH)

# ===== STOPWORDS =====
try:
    stop_words = stopwords.words("english")
except LookupError:
    nltk.download("stopwords")
    stop_words = stopwords.words("english")

# ===== PREPROCESSING FUNCTION =====
def preprocess(text):
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = " ".join([w for w in text.split() if w not in stop_words])
    return text

# ===== BUAT KOLOM clean_question (INI YANG HILANG) =====
data["clean_question"] = data["Question"].apply(preprocess)

# ===== TF-IDF =====
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(data["clean_question"])

# ===== TRANSLATION =====
def detect_language(text):
    return translator.detect(text).lang

def translate_to_english(text):
    lang = detect_language(text)
    if lang != "en":
        return translator.translate(text, src=lang, dest="en").text
    return text

def translate_from_english(text, target_lang):
    if target_lang != "en":
        return translator.translate(text, src="en", dest=target_lang).text
    return text

# ===== GREETING LIST =====
greetings = [
    "hi", "hello", "halo", "hai",
    "selamat pagi", "selamat siang",
    "selamat sore", "selamat malam"
]

def chatbot_response(user_input):
    user_lang = detect_language(user_input)
    text_lower = user_input.lower()

    # ===== RULE-BASED GREETING =====
    for greet in greetings:
        if greet in text_lower:
            if user_lang == "id":
                return (
                    "Halo 👋 Saya adalah chatbot dukungan perangkat Apple. "
                    "Silakan ajukan pertanyaan terkait iPhone, iPad, atau perangkat Apple lainnya."
                )
            else:
                return (
                    "Hello 👋 I am an Apple device support chatbot. "
                    "Please ask a question related to Apple devices."
                )

    # ===== MACHINE LEARNING =====
    translated_input = translate_to_english(user_input)
    processed_input = preprocess(translated_input)

    user_vector = vectorizer.transform([processed_input])
    similarity_scores = cosine_similarity(user_vector, X)[0]

    max_similarity = similarity_scores.max()
    best_index = similarity_scores.argmax()

    THRESHOLD = 0.45

    if max_similarity >= THRESHOLD:
        answer_en = data["Answer"].iloc[best_index]
        return translate_from_english(answer_en, user_lang)
    else:
        if user_lang == "id":
            return (
                "Maaf, saya tidak mengerti maksud anda. "
                "Silakan ajukan pertanyaan sesuai dengan dukungan perangkat Apple."
            )
        else:
            return (
                "Sorry, I don't understand what you mean. "
                "Please ask a question related to Apple device support."
            )
