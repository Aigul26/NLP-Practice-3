# neural_models.py
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers, callbacks, regularizers
from tensorflow.keras.preprocessing.sequence import pad_sequences
import numpy as np
import pandas as pd
from typing import List, Dict, Optional
import warnings
warnings.filterwarnings('ignore')

class NeuralNetworkModels:
    """Класс для нейросетевых моделей классификации"""
    
    def __init__(self, max_sequence_length: int = 128, vocab_size: int = 10000):
        self.max_sequence_length = max_sequence_length
        self.vocab_size = vocab_size
        self.models = {}
        self.histories = {}
        
    def create_cnn_model(self, embedding_dim: int = 100, num_filters: int = 128,
                        filter_sizes: List[int] = [3, 4, 5], dropout_rate: float = 0.5,
                        num_classes: int = 3, name: str = "cnn_model"):
        """Создание CNN модели для текста"""
        
        input_layer = layers.Input(shape=(self.max_sequence_length,))
        
        # Embedding layer
        embedding = layers.Embedding(
            input_dim=self.vocab_size + 1,
            output_dim=embedding_dim,
            input_length=self.max_sequence_length,
            name="embedding"
        )(input_layer)
        
        # Multi-size convolutional blocks
        conv_blocks = []
        for filter_size in filter_sizes:
            conv = layers.Conv1D(
                filters=num_filters,
                kernel_size=filter_size,
                activation='relu',
                padding='valid',
                name=f"conv_{filter_size}"
            )(embedding)
            pool = layers.GlobalMaxPooling1D(name=f"pool_{filter_size}")(conv)
            conv_blocks.append(pool)
        
        # Concatenate all conv blocks
        if len(conv_blocks) > 1:
            concatenated = layers.Concatenate(name="concat")(conv_blocks)
        else:
            concatenated = conv_blocks[0]
        
        # Classification layers
        dense = layers.Dense(128, activation='relu', name="dense_1")(concatenated)
        dense = layers.BatchNormalization(name="bn_1")(dense)
        dense = layers.Dropout(dropout_rate, name="dropout_1")(dense)
        
        dense = layers.Dense(64, activation='relu', name="dense_2")(dense)
        dense = layers.BatchNormalization(name="bn_2")(dense)
        dense = layers.Dropout(dropout_rate, name="dropout_2")(dense)
        
        # Output layer
        if num_classes == 2:
            output_layer = layers.Dense(1, activation='sigmoid', name="output")(dense)
            loss = 'binary_crossentropy'
            metrics = ['accuracy']
        else:
            output_layer = layers.Dense(num_classes, activation='softmax', name="output")(dense)
            loss = 'sparse_categorical_crossentropy'
            metrics = ['accuracy']
        
        # Create model
        model = models.Model(inputs=input_layer, outputs=output_layer, name=name)
        
        # Compile
        model.compile(
            optimizer=optimizers.Adam(learning_rate=1e-3),
            loss=loss,
            metrics=metrics
        )
        
        self.models[name] = model
        return model
    
    def create_lstm_model(self, embedding_dim: int = 100, lstm_units: int = 128,
                         bidirectional: bool = True, dropout_rate: float = 0.3,
                         num_classes: int = 3, name: str = "lstm_model"):
        """Создание LSTM модели"""
        
        input_layer = layers.Input(shape=(self.max_sequence_length,))
        
        # Embedding layer with masking
        embedding = layers.Embedding(
            input_dim=self.vocab_size + 1,
            output_dim=embedding_dim,
            input_length=self.max_sequence_length,
            mask_zero=True,
            name="embedding"
        )(input_layer)
        
        # LSTM layers
        if bidirectional:
            rnn_output = layers.Bidirectional(
                layers.LSTM(lstm_units, dropout=dropout_rate, return_sequences=False),
                name="bilstm"
            )(embedding)
        else:
            rnn_output = layers.LSTM(
                lstm_units, dropout=dropout_rate, return_sequences=False,
                name="lstm"
            )(embedding)
        
        # Classification layers
        dense = layers.Dense(64, activation='relu', name="dense_1")(rnn_output)
        dense = layers.BatchNormalization(name="bn_1")(dense)
        dense = layers.Dropout(dropout_rate, name="dropout_1")(dense)
        
        # Output layer
        if num_classes == 2:
            output_layer = layers.Dense(1, activation='sigmoid', name="output")(dense)
            loss = 'binary_crossentropy'
        else:
            output_layer = layers.Dense(num_classes, activation='softmax', name="output")(dense)
            loss = 'sparse_categorical_crossentropy'
        
        model = models.Model(inputs=input_layer, outputs=output_layer, name=name)
        
        model.compile(
            optimizer=optimizers.Adam(learning_rate=1e-3),
            loss=loss,
            metrics=['accuracy']
        )
        
        self.models[name] = model
        return model
    
    def create_attention_model(self, embedding_dim: int = 100, lstm_units: int = 128,
                             attention_units: int = 64, num_classes: int = 3,
                             name: str = "attention_model"):
        """Создание модели с механизмом внимания"""
        
        class AttentionLayer(layers.Layer):
            def __init__(self, units):
                super(AttentionLayer, self).__init__()
                self.units = units
                self.W = None
                self.V = None
            
            def build(self, input_shape):
                self.W = self.add_weight(
                    name="att_weights",
                    shape=(input_shape[-1], self.units),
                    initializer="glorot_uniform",
                    trainable=True
                )
                self.V = self.add_weight(
                    name="att_v",
                    shape=(self.units, 1),
                    initializer="glorot_uniform",
                    trainable=True
                )
                super(AttentionLayer, self).build(input_shape)
            
            def call(self, inputs):
                score = tf.nn.tanh(tf.tensordot(inputs, self.W, axes=1))
                attention_weights = tf.nn.softmax(tf.tensordot(score, self.V, axes=1), axis=1)
                context_vector = attention_weights * inputs
                context_vector = tf.reduce_sum(context_vector, axis=1)
                return context_vector, attention_weights
        
        input_layer = layers.Input(shape=(self.max_sequence_length,))
        embedding = layers.Embedding(
            self.vocab_size + 1, embedding_dim,
            input_length=self.max_sequence_length,
            mask_zero=True
        )(input_layer)
        
        # Bidirectional LSTM
        lstm_out = layers.Bidirectional(
            layers.LSTM(lstm_units, return_sequences=True, dropout=0.3)
        )(embedding)
        
        # Attention mechanism
        context_vector, attention_weights = AttentionLayer(attention_units)(lstm_out)
        
        # Classification
        dense = layers.Dense(64, activation='relu')(context_vector)
        dense = layers.BatchNormalization()(dense)
        dense = layers.Dropout(0.3)(dense)
        
        if num_classes == 2:
            output_layer = layers.Dense(1, activation='sigmoid')(dense)
            loss = 'binary_crossentropy'
        else:
            output_layer = layers.Dense(num_classes, activation='softmax')(dense)
            loss = 'sparse_categorical_crossentropy'
        
        model = models.Model(inputs=input_layer, outputs=output_layer, name=name)
        
        model.compile(
            optimizer=optimizers.Adam(learning_rate=1e-3),
            loss=loss,
            metrics=['accuracy']
        )
        
        self.models[name] = model
        return model
    
    def train_model(self, model_name: str, X_train, y_train, 
                   X_val=None, y_val=None, epochs: int = 10, 
                   batch_size: int = 32, callbacks_list: list = None):
        """Обучение нейросетевой модели"""
        
        if model_name not in self.models:
            raise ValueError(f"Модель {model_name} не найдена")
        
        model = self.models[model_name]
        
        # Default callbacks
        if callbacks_list is None:
            callbacks_list = [
                callbacks.EarlyStopping(
                    monitor='val_loss' if X_val is not None else 'loss',
                    patience=3,
                    restore_best_weights=True,
                    verbose=1
                ),
                callbacks.ReduceLROnPlateau(
                    monitor='val_loss' if X_val is not None else 'loss',
                    patience=2,
                    factor=0.5,
                    verbose=1
                )
            ]
        
        # Training
        validation_data = (X_val, y_val) if X_val is not None else None
        
        print(f"🎯 Обучение модели {model_name}...")
        history = model.fit(
            X_train, y_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_data=validation_data,
            callbacks=callbacks_list,
            verbose=1
        )
        
        self.histories[model_name] = history.history
        return history
    
    def predict(self, model_name: str, X):
        """Предсказание с использованием модели"""
        if model_name not in self.models:
            raise ValueError(f"Модель {model_name} не найдена")
        
        return self.models[model_name].predict(X)
    
    def save_model(self, model_name: str, path: str):
        """Сохранение модели"""
        if model_name not in self.models:
            raise ValueError(f"Модель {model_name} не найдена")
        
        self.models[model_name].save(path)
        print(f"💾 Модель {model_name} сохранена в {path}")
    
    def load_model(self, model_name: str, path: str):
        """Загрузка модели"""
        self.models[model_name] = models.load_model(path)
        print(f"📥 Модель {model_name} загружена из {path}")

class TransformerModels:
    """Класс для трансформерных моделей (заглушка для демонстрации)"""
    
    def __init__(self):
        self.models = {}
        self.tokenizers = {}
        
    def create_bert_model(self, model_name: str = "bert-base-multilingual-cased",
                         num_classes: int = 3, name: str = "bert_model"):
        """Создание BERT модели (заглушка)"""
        print(f"🔧 Создание BERT модели {model_name}...")
        
        # В реальной реализации здесь была бы загрузка Hugging Face transformers
        self.models[name] = {
            'type': 'transformer',
            'name': model_name,
            'num_classes': num_classes,
            'status': 'initialized'
        }
        
        return self.models[name]
    
    def predict(self, model_name: str, texts: List[str]):
        """Предсказание с использованием трансформерной модели (заглушка)"""
        if model_name not in self.models:
            raise ValueError(f"Модель {model_name} не найдена")
        
        # Демонстрационное предсказание
        results = []
        for text in texts:
            # Простая эвристика для демонстрации
            words = text.lower().split()
            pos_words = ['рост', 'прибыль', 'успех', 'развитие']
            neg_words = ['кризис', 'проблема', 'убыток', 'сокращение']
            
            pos_score = sum(1 for word in words if word in pos_words)
            neg_score = sum(1 for word in words if word in neg_words)
            
            if pos_score > neg_score:
                prediction = 'positive'
                confidence = 0.8
            elif neg_score > pos_score:
                prediction = 'negative'
                confidence = 0.7
            else:
                prediction = 'neutral'
                confidence = 0.6
            
            results.append({
                'prediction': prediction,
                'confidence': confidence,
                'probabilities': [0.1, 0.3, 0.6] if prediction == 'neutral' else 
                               [0.7, 0.2, 0.1] if prediction == 'positive' else 
                               [0.1, 0.2, 0.7]
            })
        
        return results