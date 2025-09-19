from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
import joblib
import string
import nltk
from nltk.corpus import stopwords

# Ensure stopwords are available
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

# Load stopwords and model/vectorizer
stop_words = set(stopwords.words('english'))
model = joblib.load('model/model.pkl')
vectorizer = joblib.load('model/vectorizer.pkl')

# FastAPI app initialization
app = FastAPI()
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

# Pydantic model for input
class NewsInput(BaseModel):
    text: str

# Preprocessing function
def clean_text(text: str) -> str:
    text = text.lower()
    text = ''.join([char for char in text if char not in string.punctuation])
    tokens = text.split()
    tokens = [word for word in tokens if word not in stop_words]
    return ' '.join(tokens)

# Root endpoint
@app.get("/", response_class=HTMLResponse)
def get_home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

# Prediction endpoint
@app.post("/predict")
def predict_news(news: NewsInput):
    cleaned = clean_text(news.text)
    transformed = vectorizer.transform([cleaned])
    prediction = model.predict(transformed)[0]
    result = "📰 Real News" if prediction == 1 else "🚨 Fake News"
    return {
        "prediction": result
    }

