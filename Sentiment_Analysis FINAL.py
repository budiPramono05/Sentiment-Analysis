import re
import string
import numpy as np
import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from nltk.sentiment import SentimentIntensityAnalyzer
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report
import warnings
warnings.filterwarnings('ignore')

class SentimentAnalyzer:
    def __init__(self):
        try:
            nltk.download('punkt', quiet=True)
            nltk.download('stopwords', quiet=True)
            nltk.download('wordnet', quiet=True)
            nltk.download('vader_lexicon', quiet=True)
        except Exception as e:
            print(f"Error downloading NLTK resources: {str(e)}")
        
        self.lemmatizer = WordNetLemmatizer()
        self.sia = SentimentIntensityAnalyzer()
        self.stop_words = set(stopwords.words('english'))
        self.model = None
        self.vectorizer = None

    def load_data(self, filepath):
        """Load and parse data from text file"""
        try:
            data = []
            with open(filepath, 'r', encoding='utf-8') as file:
                for line in file:
                    # Skip empty lines
                    if line.strip():
                        # Split line into text and sentiment
                        # Expected format: text|||sentiment
                        parts = line.strip().split('|||')
                        if len(parts) == 2:
                            text, sentiment = parts
                            data.append((text.strip(), sentiment.strip()))
                        else:
                            print(f"Skipping invalid line: {line.strip()}")
            
            print(f"Loaded {len(data)} examples from {filepath}")
            return data
        except Exception as e:
            print(f"Error loading data: {str(e)}")
            return []
    
    def preprocess_text(self, text):
        """Basic text preprocessing"""
        try:
            text = text.lower()
            text = text.translate(str.maketrans('', '', string.punctuation))
            tokens = word_tokenize(text)
            tokens = [self.lemmatizer.lemmatize(word) 
                     for word in tokens 
                     if word not in self.stop_words and len(word) > 2]
            return ' '.join(tokens)
        except Exception as e:
            print(f"Error in preprocessing: {str(e)}")
            return text
    
    def train(self, data):
        """Train the sentiment analysis model"""
        try:
            print("Starting training process...")
            
            if not data:
                raise ValueError("No training data available")
            
            texts, labels = zip(*data)
            print(f"Dataset size: {len(texts)} samples")
            
            print("Preprocessing texts...")
            processed_texts = [self.preprocess_text(text) for text in texts]
            
            print("Creating TF-IDF features...")
            self.vectorizer = TfidfVectorizer(
                max_features=1000,
                ngram_range=(1, 2),
                min_df=1
            )
            X = self.vectorizer.fit_transform(processed_texts)
            
            print("Training Naive Bayes model...")
            self.model = MultinomialNB()
            self.model.fit(X, labels)
            
            y_pred = self.model.predict(X)
            accuracy = accuracy_score(labels, y_pred)
            print(f"\nTraining accuracy: {accuracy:.4f}")
            print("\nClassification Report:")
            print(classification_report(labels, y_pred))
            
            print("\nModel training completed successfully!")
            return True
            
        except Exception as e:
            print(f"Error in training: {str(e)}")
            return False
    
    def predict(self, text):
        """Predict sentiment for new text"""
        try:
            if self.model is None or self.vectorizer is None:
                raise ValueError("Model not trained. Please train the model first.")
            
            processed_text = self.preprocess_text(text)
            features = self.vectorizer.transform([processed_text])
            
            prediction = self.model.predict(features)[0]
            probabilities = self.model.predict_proba(features)[0]
            confidence = max(probabilities)
            
            vader_sentiment = self.sia.polarity_scores(text)
            
            return {
                'prediction': prediction,
                'confidence': confidence,
                'vader_scores': vader_sentiment
            }
            
        except Exception as e:
            print(f"Error in prediction: {str(e)}")
            return None

def main():
    # Initialize analyzer
    print("Initializing Sentiment Analyzer...")
    analyzer = SentimentAnalyzer()
    
    # Load and train
    print("\nLoading training data...")
    data = analyzer.load_data('data.txt')
    
    if data:
        success = analyzer.train(data)
        
        if success:
            # Interactive prediction
            while True:
                text = input("\nEnter text to analyze sentiment (or 'quit' to exit): ")
                if text.lower() == 'quit':
                    break
                    
                result = analyzer.predict(text)
                if result:
                    print(f"\nPredicted Sentiment: {result['prediction']}")
        else:
            print("Failed to train the model. Please check the errors above.")
    else:
        print("No data loaded. Please check your data.txt file.")

if __name__ == "__main__":
    main()