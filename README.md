# FakeNewsDetectionUsingNLP

📌 Project Overview
Fake news has become a major challenge in the digital era, where misinformation spreads rapidly on social media and online platforms. This project implements a **Fake News Detection System** using **Natural Language Processing (NLP)** and **Machine Learning (ML)** techniques to classify news articles as **Real** or **Fake**.  

The model is trained on labeled datasets of news articles, and the system provides a **FastAPI-based backend** with an **HTML/CSS frontend** for user interaction.  

---

🚀 Features
- ✅ Data preprocessing with stopword removal, tokenization, and text cleaning  
- ✅ Feature extraction using **TF-IDF vectorization**  
- ✅ Classification using **PassiveAggressiveClassifier**  
- ✅ Evaluation with accuracy, confusion matrix, and classification report  
- ✅ Web interface with FastAPI backend and HTML/CSS frontend  
- ✅ Extendable – can be retrained on new datasets  

---

 🏗 Project Structure
```
fake-news-detection/
│── data/                      # Dataset folder (merged CSV file stored here)
│── model/                     # Saved trained model and vectorizer
│── static/                    # CSS files for frontend
│── templates/                 # HTML frontend files
│── merge_datasets.py          # Script to merge multiple CSV datasets
│── train_model.py             # Model training and evaluation
│── fake_news_detector.py      # FastAPI backend server
│── requirements.txt           # Dependencies
│── README.md                  # Project documentation
```

---

⚙️ Installation & Setup

1️⃣ Clone the Repository
```bash
git clone https://github.com/your-username/fake-news-detection.git
cd fake-news-detection
```

2️⃣ Create Virtual Environment
```bash
python3 -m venv venv
source venv/bin/activate  # Mac/Linux
venv\Scripts\activate     # Windows
```

3️⃣ Install Dependencies
```bash
pip install -r requirements.txt
```

4️⃣ Train the Model
```bash
python3 train_model.py
```

This will:
- Preprocess the dataset  
- Train the PassiveAggressiveClassifier  
- Save the model and vectorizer in the `model/` directory  

5️⃣ Run the FastAPI Server
```bash
uvicorn fake_news_detector:app --reload
```

Then open your browser and visit:
```
http://127.0.0.1:8000/
```

---

📊 Example Output
- Input: *"NASA confirms the discovery of water on Mars."*  
- Output: **📰 Real News**  

- Input: *"Celebrity found alive on Mars running a secret colony."*  
- Output: **🚨 Fake News**  

---

📈 Results
- **Accuracy Achieved:** ~95% (after cleaning & preprocessing)  
- **Model Used:** PassiveAggressiveClassifier  
- **Features Used:** TF-IDF (unigrams & bigrams)  

Confusion Matrix and Classification Reports are generated during training.  

---

🔮 Future Scope
- Improve model using **transformers (BERT, RoBERTa)**  
- Deploy on cloud (Heroku, AWS, or GCP) for public use  
- Build a Chrome extension to verify fake news in real time  
- Add support for multilingual datasets  

---

📚 References
- [Scikit-learn Documentation](https://scikit-learn.org/stable/)  
- [FastAPI Documentation](https://fastapi.tiangolo.com/)  
- [NLTK Documentation](https://www.nltk.org/)  
- Kaggle Datasets: Fake and Real News Dataset  

---

👨‍💻 Author
**Yash Agarwal**

