# text_preprocessing.py
import re
import nltk
import pandas as pd
import numpy as np
from typing import List, Dict, Union, Optional
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.preprocessing import LabelEncoder, MultiLabelBinarizer
import joblib

class TextPreprocessor:
    """Класс для предобработки текстовых данных и извлечения признаков"""
    
    def __init__(self):
        self.vectorizers = {}
        self.encoders = {}
        self.fitted = False
        
    def clean_text(self, text: str) -> str:
        """Очистка текста от HTML-тегов, URL, специальных символов"""
        if not isinstance(text, str):
            return ""
        
        # Удаление HTML-тегов
        text = re.sub(r'<[^>]+>', '', text)
        
        # Удаление URL
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        
        # Удаление специальных символов, кроме букв и основных знаков препинания
        text = re.sub(r'[^a-zA-Zа-яА-Я0-9\s.,!?;:]', '', text)
        
        # Удаление лишних пробелов
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text.lower()
    
    def tokenize_text(self, text: str) -> List[str]:
        """Токенизация текста"""
        return text.split()
    
    def extract_meta_features(self, texts: List[str]) -> pd.DataFrame:
        """Извлечение мета-признаков из текстов"""
        features = []
        
        for text in texts:
            if not isinstance(text, str):
                text = ""
                
            words = self.tokenize_text(text)
            chars = list(text)
            
            feature_dict = {
                'text_length': len(text),
                'word_count': len(words),
                'char_count': len(chars),
                'avg_word_length': np.mean([len(word) for word in words]) if words else 0,
                'unique_words': len(set(words)),
                'lexical_diversity': len(set(words)) / len(words) if words else 0,
                'uppercase_ratio': sum(1 for c in chars if c.isupper()) / len(chars) if chars else 0,
                'digit_ratio': sum(1 for c in chars if c.isdigit()) / len(chars) if chars else 0,
                'punctuation_ratio': sum(1 for c in chars if c in '.,!?;:') / len(chars) if chars else 0,
            }
            features.append(feature_dict)
        
        return pd.DataFrame(features)
    
    def create_vectorizers(self, method: str = 'tfidf', **kwargs):
        """Создание векторизаторов для текста"""
        if method == 'tfidf':
            self.vectorizers['tfidf'] = TfidfVectorizer(**kwargs)
        elif method == 'count':
            self.vectorizers['count'] = CountVectorizer(**kwargs)
        else:
            raise ValueError("Метод должен быть 'tfidf' или 'count'")
    
    def fit_vectorizers(self, texts: List[str]):
        """Обучение векторизаторов на текстах"""
        for name, vectorizer in self.vectorizers.items():
            vectorizer.fit(texts)
        self.fitted = True
    
    def transform_texts(self, texts: List[str], method: str = 'tfidf') -> np.ndarray:
        """Преобразование текстов в векторное представление"""
        if not self.fitted:
            raise ValueError("Векторизаторы не обучены. Сначала вызовите fit_vectorizers")
        
        if method not in self.vectorizers:
            raise ValueError(f"Векторизатор {method} не создан")
        
        return self.vectorizers[method].transform(texts).toarray()
    
    def prepare_labels(self, labels, problem_type: str = 'multiclass'):
        """Подготовка меток в зависимости от типа задачи"""
        if problem_type == 'multiclass':
            self.encoders['label'] = LabelEncoder()
            return self.encoders['label'].fit_transform(labels)
        elif problem_type == 'binary':
            return np.array([1 if label == 'positive' else 0 for label in labels])
        elif problem_type == 'multilabel':
            self.encoders['multilabel'] = MultiLabelBinarizer()
            return self.encoders['multilabel'].fit_transform(labels)
        else:
            raise ValueError("Неизвестный тип задачи")
    
    def save_preprocessor(self, path: str):
        """Сохранение предобработчика"""
        joblib.dump({
            'vectorizers': self.vectorizers,
            'encoders': self.encoders,
            'fitted': self.fitted
        }, path)
    
    def load_preprocessor(self, path: str):
        """Загрузка предобработчика"""
        data = joblib.load(path)
        self.vectorizers = data['vectorizers']
        self.encoders = data['encoders']
        self.fitted = data['fitted']

class FeatureEngineer:
    """Класс для инженерии признаков"""
    
    def __init__(self):
        self.feature_names = []
    
    def create_advanced_features(self, texts: List[str]) -> pd.DataFrame:
        """Создание расширенных признаков"""
        basic_features = TextPreprocessor().extract_meta_features(texts)
        
        advanced_features = []
        for text in texts:
            words = text.split()
            sentences = text.split('.')
            
            advanced_feature = {
                'sentence_count': len([s for s in sentences if s.strip()]),
                'avg_sentence_length': np.mean([len(s.split()) for s in sentences if s.strip()]) if sentences else 0,
                'long_word_ratio': sum(1 for word in words if len(word) > 6) / len(words) if words else 0,
                'short_word_ratio': sum(1 for word in words if len(word) < 4) / len(words) if words else 0,
                'question_marks': text.count('?'),
                'exclamation_marks': text.count('!'),
            }
            advanced_features.append(advanced_feature)
        
        advanced_df = pd.DataFrame(advanced_features)
        return pd.concat([basic_features, advanced_df], axis=1)