# web_interface.py
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from sklearn.metrics import roc_curve, auc, precision_recall_curve, confusion_matrix
import joblib
import time
import json
import os
from datetime import datetime
import sys
import warnings
warnings.filterwarnings('ignore')

# Добавляем пути к модулям
sys.path.append('.')

# Импортируем наши модули
from text_preprocessing import TextPreprocessor, FeatureEngineer
from classical_models import ClassicalMLModels, MultilabelClassifier
from neural_models import NeuralNetworkModels, TransformerModels

class SentimentAnalysisApp:
    """Основной класс веб-приложения для анализа тональности"""
    
    def __init__(self):
        self.preprocessor = TextPreprocessor()
        self.classical_models = ClassicalMLModels()
        self.neural_models = NeuralNetworkModels()
        self.transformer_models = TransformerModels()
        self.multilabel_classifier = MultilabelClassifier()
        
        self.models_loaded = False
        self.demo_data_loaded = False
        
    def load_demo_models(self):
        """Загрузка демонстрационных моделей и данных"""
        if self.models_loaded:
            return True
            
        try:
            st.info("🔄 Загружаем демонстрационную систему...")
            
            # Инициализация моделей
            self.classical_models.initialize_models(problem_type='multiclass')
            self.multilabel_classifier.initialize_multilabel_models(subtype='emotion')
            
            # Создание демонстрационных нейросетевых моделей
            self.neural_models.create_cnn_model(
                name="demo_cnn",
                num_classes=3
            )
            self.neural_models.create_lstm_model(
                name="demo_lstm", 
                num_classes=3
            )
            
            # Создание трансформерных моделей
            self.transformer_models.create_bert_model(name="demo_bert")
            
            self.models_loaded = True
            st.success("✅ Демонстрационные модели загружены!")
            return True
            
        except Exception as e:
            st.error(f"❌ Ошибка загрузки демо-моделей: {e}")
            return False
    
    def create_sidebar(self):
        """Создание боковой панели управления"""
        with st.sidebar:
            st.title("🎯 Анализатор тональности")
            st.markdown("---")
            
            st.markdown("---")
            
            # Выбор типа задачи
            st.subheader("📋 Тип классификации")
            task_type = st.selectbox(
                "Выберите тип задачи:",
                ["multiclass", "binary", "multilabel"],
                index=0,
                format_func=lambda x: {
                    "multiclass": "Многоклассовая",
                    "binary": "Бинарная", 
                    "multilabel": "Multilabel"
                }[x]
            )
            
            # Дополнительные настройки для multilabel
            multilabel_subtype = None
            if task_type == 'multilabel':
                multilabel_subtype = st.selectbox(
                    "Тип multilabel:",
                    ["emotion", "topic"],
                    index=0,
                    format_func=lambda x: {
                        "emotion": "Эмоции",
                        "topic": "Тематики"
                    }[x]
                )
            
            # Выбор категорий моделей
            st.subheader("🤖 Категории моделей")
            categories = st.multiselect(
                "Выберите категории:",
                ["classical_ml", "neural_network", "transformer", "multilabel", "automl"],
                default=["classical_ml", "neural_network", "transformer"],
                format_func=lambda x: {
                    "classical_ml": "Классические ML",
                    "neural_network": "Нейросети", 
                    "transformer": "Трансформеры",
                    "multilabel": "Multilabel",
                    "automl": "AutoML"
                }[x]
            )

            
            return {
                'task_type': task_type,
                'multilabel_subtype': multilabel_subtype,
                'categories': categories,
            }
    
    def create_main_interface(self):
        """Создание основного интерфейса"""
        st.title("🎯 Комплексная система анализа тональности")
        st.markdown("""
        *Многоуровневая система с классическими ML, нейросетями, трансформерами, AutoML и multilabel классификацией*
        """)
        st.markdown("---")
        
        # Вкладки для разных типов анализа
        tab_names = ["📝 Классификация текста", "📊 Сравнение моделей"]
        tabs = st.tabs(tab_names)
        
        return tabs
    
    def run_text_classification(self, tab, options):
        """Запуск классификации текста"""
        with tab:
            st.header("📝 Классификация текста")
            
            # Инициализация session state
            if 'current_text' not in st.session_state:
                st.session_state.current_text = ""
            
            col1, col2 = st.columns([2, 1])
            
            with col1:
                # Ввод текста
                text_input = st.text_area(
                    "Введите текст для анализа:",
                    height=150,
                    placeholder="Вставьте сюда текст на русском языке...",
                    value=st.session_state.current_text,
                    key="text_input_area"
                )
                
                # Кнопки управления
                col_btn1, col_btn2 = st.columns(2)
                with col_btn1:
                    if st.button("🚀 Запустить классификацию", type="primary", use_container_width=True):
                        if text_input.strip():
                            self.analyze_text(text_input, options)
                        else:
                            st.warning("⚠️ Введите текст для анализа")
                
                with col_btn2:
                    if st.button("🧹 Очистить текст", use_container_width=True):
                        st.session_state.current_text = ""
                        st.rerun()
    
    def _get_standard_examples(self):
        """Получение стандартных примеров текстов"""
        return {
            "😊 Позитивный": "Компания показала рекордный рост прибыли благодаря успешным инвестициям и стратегическому развитию. Акции выросли на 15%.",
            "😞 Негативный": "В результате кризиса и проблем с поставками компания понесла значительные убытки. Будет проведено сокращение штата.",
            "😐 Нейтральный": "На заседании совета директоров обсудили текущие результаты и планы на следующий квартал. По данным отчета, показатели стабильны."
        }
    
    def _get_multilabel_examples(self, subtype):
        """Получение multilabel примеров"""
        if subtype == 'topic':
            return {
                "🏛️ Политика": "Правительство приняло новый закон о выборах, который изменит политический ландшафт страны.",
                "🔬 Наука": "Ученые совершили прорыв в квантовой физике, открыв новую частицу.",
                "📈 Экономика": "Центробанк повысил ключевую ставку для борьбы с инфляцией."
            }
        else:  # emotion
            return {
                "😊 Уверенность": "Компания уверенно смотрит в будущее благодаря сильной команде и инновациям.",
                "😞 Гнев": "Ужасное обслуживание и постоянные задержки вызывают возмущение клиентов.",
                "🤔 Вопрос": "Какие перспективы у рынка в условиях текущей экономической неопределенности?"
            }
    
    def analyze_text(self, text, options):
        """Анализ текста с использованием различных моделей"""
        st.subheader("🎯 Результаты классификации")
        
        with st.spinner("🔍 Анализируем текст..."):
            # Создаем демонстрационные результаты
            results = self._create_demo_predictions(text, options)
            
            # Отображаем результаты
            self._display_results(text, results, options)
    
    def _create_demo_predictions(self, text, options):
        """Создание демонстрационных предсказаний"""
        results = {}
        
        # Модели в зависимости от выбранных категорий
        models_config = {
            'classical_ml': [
                ('logistic_regression', 'Логистическая регрессия'),
                ('random_forest', 'Случайный лес'),
                ('svm', 'SVM')
            ],
            'neural_network': [
                ('demo_cnn', 'CNN нейросеть'),
                ('demo_lstm', 'LSTM нейросеть')
            ],
            'transformer': [
                ('demo_bert', 'BERT трансформер')
            ],
            'multilabel': [
                ('logistic_multilabel', 'Логистическая регрессия (multilabel)')
            ]
        }
        
        for category in options['categories']:
            if category in models_config:
                for model_id, model_name in models_config[category]:
                    # Демонстрационное предсказание
                    if options['task_type'] == 'multilabel':
                        result = self._predict_multilabel_demo(text, options.get('multilabel_subtype'))
                    else:
                        result = self._predict_standard_demo(text, model_id)
                    
                    result['inference_time'] = np.random.uniform(10, 150)
                    results[model_id] = result
        
        return results
    
    def _predict_standard_demo(self, text, model_id):
        """Демонстрационное предсказание для стандартной классификации"""
        words = text.lower().split()
        
        # Простая эвристика для демонстрации
        pos_words = ['рост', 'прибыль', 'успех', 'развитие', 'инновации', 'рекордный']
        neg_words = ['кризис', 'проблема', 'убыток', 'сокращение', 'конфликт', 'потери']
        
        pos_score = sum(1 for word in words if word in pos_words)
        neg_score = sum(1 for word in words if word in neg_words)
        
        # Добавляем "особенности" разных моделей
        if 'cnn' in model_id:
            pos_score *= 1.1
        elif 'lstm' in model_id:
            neg_score *= 1.1
        elif 'bert' in model_id:
            pos_score *= 1.2
            neg_score *= 1.2
        
        total = pos_score + neg_score + 1  # +1 для нейтрального класса
        
        probabilities = [
            neg_score / total,
            1 / total,  # neutral
            pos_score / total
        ]
        
        predicted_class = np.argmax(probabilities)
        class_names = ['negative', 'neutral', 'positive']
        
        confidence = probabilities[predicted_class] * np.random.uniform(0.7, 0.95)
        
        return {
            'sentiment': class_names[predicted_class],
            'confidence': confidence,
            'probabilities': probabilities,
            'class_names': class_names
        }
    
    def _predict_multilabel_demo(self, text, subtype):
        """Демонстрационное предсказание для multilabel классификации"""
        words = text.lower().split()
        
        if subtype == 'emotion':
            classes = ['позитив', 'негатив', 'нейтральность', 'вопрос', 'уверенность', 'гнев']
            keyword_weights = {
                'позитив': ['рост', 'прибыль', 'успех', 'развитие'],
                'негатив': ['кризис', 'проблема', 'убыток', 'сокращение'],
                'нейтральность': ['отчет', 'заседание', 'совет', 'директор'],
                'вопрос': ['почему', 'как', 'когда', 'возможно'],
                'уверенность': ['уверен', 'гарантия', 'стабильность', 'надежный'],
                'гнев': ['ужасный', 'катастрофа', 'провал', 'разочарование']
            }
        else:  # topic
            classes = ['политика', 'экономика', 'наука', 'технологии', 'спорт', 'культура']
            keyword_weights = {
                'политика': ['правительство', 'закон', 'выборы', 'президент'],
                'экономика': ['экономика', 'рынок', 'компания', 'прибыль'],
                'наука': ['ученые', 'исследование', 'открытие', 'наука'],
                'технологии': ['технология', 'инновации', 'искусственный', 'интеллект'],
                'спорт': ['спорт', 'чемпионат', 'игра', 'команда'],
                'культура': ['культура', 'искусство', 'музей', 'театр']
            }
        
        # Вычисляем scores
        scores = {}
        for label, keywords in keyword_weights.items():
            score = sum(1 for word in words if word in keywords)
            score += np.random.uniform(0, 0.3)  # Случайный шум
            scores[label] = score
        
        # Нормализуем
        max_score = max(scores.values()) if scores else 1
        probabilities = [scores.get(label, 0) / max_score for label in classes]
        
        # Активные метки
        threshold = 0.3 if subtype == 'emotion' else 0.25
        active_labels = [classes[i] for i, prob in enumerate(probabilities) if prob > threshold]
        
        # Средняя уверенность
        avg_confidence = sum(probabilities[classes.index(label)] for label in active_labels) / len(active_labels) if active_labels else 0.5
        
        return {
            'sentiment': active_labels,
            'confidence': avg_confidence,
            'probabilities': probabilities,
            'class_names': classes,
            'multilabel': True,
            'subtype': subtype
        }
    
    def _display_results(self, text, results, options):
        """Отображение результатов классификации"""
        # Сравнительная таблица
        comparison_data = []
        for model_id, result in results.items():
            model_name = self._get_model_name(model_id)
            
            if result.get('multilabel', False):
                sentiment_str = ", ".join(result['sentiment']) if result['sentiment'] else "нет меток"
            else:
                sentiment_str = result['sentiment']
                
            comparison_data.append({
                'Модель': model_name,
                'Результат': sentiment_str,
                'Уверенность': f"{result['confidence']:.1%}",
                'Время (мс)': f"{result['inference_time']:.1f}",
                'Категория': self._get_model_category(model_id)
            })
        
        df_comparison = pd.DataFrame(comparison_data)
        st.dataframe(df_comparison, use_container_width=True)
        
        # Визуализация уверенности
        self._plot_confidence_comparison(results)
        
        # Визуализация вероятностей для первой модели
        if results:
            first_model_id = list(results.keys())[0]
            first_result = results[first_model_id]
            
            if first_result.get('multilabel', False):
                self._plot_multilabel_probabilities(first_result)
            else:
                self._plot_standard_probabilities(first_result)
    
    def _get_model_name(self, model_id):
        """Получение читаемого имени модели"""
        name_mapping = {
            'logistic_regression': 'Логистическая регрессия',
            'random_forest': 'Случайный лес',
            'svm': 'SVM',
            'demo_cnn': 'CNN нейросеть',
            'demo_lstm': 'LSTM нейросеть',
            'demo_bert': 'BERT трансформер',
            'logistic_multilabel': 'Логистическая регрессия (multilabel)'
        }
        return name_mapping.get(model_id, model_id)
    
    def _get_model_category(self, model_id):
        """Получение категории модели"""
        category_mapping = {
            'logistic_regression': 'classical_ml',
            'random_forest': 'classical_ml',
            'svm': 'classical_ml',
            'demo_cnn': 'neural_network',
            'demo_lstm': 'neural_network',
            'demo_bert': 'transformer',
            'logistic_multilabel': 'multilabel'
        }
        return category_mapping.get(model_id, 'unknown')
    
    def _plot_confidence_comparison(self, results):
        """Построение графика сравнения уверенности"""
        st.subheader("📊 Сравнение уверенности моделей")
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        model_names = [self._get_model_name(model_id) for model_id in results.keys()]
        confidences = [results[model_id]['confidence'] for model_id in results.keys()]
        
        # Цвета по категориям
        category_colors = {
            'classical_ml': '#339af0',
            'neural_network': '#51cf66',
            'transformer': '#ff6b6b',
            'multilabel': '#cc5de8'
        }
        
        colors = [category_colors.get(self._get_model_category(model_id), '#ffd93d') 
                 for model_id in results.keys()]
        
        bars = ax.bar(model_names, confidences, color=colors, alpha=0.7, edgecolor='black')
        ax.set_ylabel('Уверенность')
        ax.set_ylim(0, 1)
        ax.set_title('Сравнение уверенности моделей по категориям')
        
        # Добавляем значения на столбцы
        for bar, confidence in zip(bars, confidences):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.02,
                   f'{confidence:.1%}', ha='center', va='bottom', fontweight='bold')
        
        # Легенда
        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor='#339af0', label='Классические ML'),
            Patch(facecolor='#51cf66', label='Нейросети'),
            Patch(facecolor='#ff6b6b', label='Трансформеры'),
            Patch(facecolor='#cc5de8', label='Multilabel')
        ]
        ax.legend(handles=legend_elements, loc='upper right')
        
        plt.xticks(rotation=45)
        plt.tight_layout()
        st.pyplot(fig)
    
    def _plot_standard_probabilities(self, result):
        """Построение графика вероятностей для стандартной классификации"""
        st.subheader("📈 Распределение вероятностей")
        
        fig, ax = plt.subplots(figsize=(10, 4))
        classes = result['class_names']
        probabilities = result['probabilities']
        colors = ['#ff6b6b', '#ffd93d', '#51cf66'][:len(classes)]
        
        bars = ax.bar(classes, probabilities, color=colors, alpha=0.7, edgecolor='black')
        ax.set_ylabel('Вероятность')
        ax.set_ylim(0, 1)
        ax.set_title('Распределение вероятностей по классам')
        
        for bar, prob in zip(bars, probabilities):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                   f'{prob:.1%}', ha='center', va='bottom', fontweight='bold')
        
        plt.tight_layout()
        st.pyplot(fig)
    
    def _plot_multilabel_probabilities(self, result):
        """Построение графика для multilabel классификации"""
        st.subheader("🏷️ Multilabel вероятности")
        
        fig, ax = plt.subplots(figsize=(12, 6))
        classes = result['class_names']
        probabilities = result['probabilities']
        
        threshold = 0.3 if result.get('subtype') == 'emotion' else 0.25
        colors = ['#ff6b6b' if prob > threshold else '#adb5bd' for prob in probabilities]
        
        bars = ax.bar(classes, probabilities, color=colors, alpha=0.7, edgecolor='black')
        ax.set_ylabel('Вероятность')
        ax.set_ylim(0, 1)
        
        if result.get('subtype') == 'topic':
            ax.set_title('Вероятности тематических категорий (порог > 0.25)')
        else:
            ax.set_title('Вероятности эмоциональных категорий (порог > 0.3)')
        
        # Линия порога
        ax.axhline(y=threshold, color='red', linestyle='--', alpha=0.7, 
                  label=f'Порог активации ({threshold})')
        
        for bar, prob in zip(bars, probabilities):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                   f'{prob:.1%}', ha='center', va='bottom', fontweight='bold')
        
        ax.legend()
        plt.xticks(rotation=45)
        plt.tight_layout()
        st.pyplot(fig)
        
        # Активные метки
        active_labels = result['sentiment']
        if active_labels:
            if result.get('subtype') == 'topic':
                st.write(f"**Определенные тематики:** {', '.join(active_labels)}")
            else:
                st.write(f"**Определенные эмоции:** {', '.join(active_labels)}")
    
    def run_model_comparison(self, tab, options):
        """Запуск сравнения моделей"""
        with tab:
            st.header("📊 Сравнение моделей")
            
            # Демонстрационные метрики
            metrics_data = self._create_demo_metrics()
            
            # Сводная таблица
            st.subheader("📋 Сводная таблица метрик")
            
            metrics_df = pd.DataFrame(metrics_data).T
            metrics_df = metrics_df.round(3)
            
            # Стилизация таблицы
            def highlight_max(s):
                is_max = s == s.max()
                return ['background-color: lightgreen' if v else '' for v in is_max]
            
            def highlight_min(s):
                is_min = s == s.min()
                return ['background-color: lightcoral' if v else '' for v in is_min]
            
            styled_df = metrics_df.style
            for metric in ['accuracy', 'f1_macro', 'precision_macro', 'recall_macro', 'roc_auc']:
                styled_df = styled_df.apply(highlight_max, subset=[metric])
            for metric in ['inference_time', 'training_time']:
                styled_df = styled_df.apply(highlight_min, subset=[metric])
            
            st.dataframe(styled_df, use_container_width=True)
            
            # Визуализации
            self._plot_metrics_comparison(metrics_data)
    
    def _create_demo_metrics(self):
        """Создание демонстрационных метрик"""
        return {
            'logistic_regression': {
                'accuracy': 0.82, 'f1_macro': 0.81, 'precision_macro': 0.82, 'recall_macro': 0.81,
                'roc_auc': 0.89, 'pr_auc': 0.86, 'inference_time': 15.2, 'training_time': 45.1,
                'model_size': 2.1
            },
            'random_forest': {
                'accuracy': 0.79, 'f1_macro': 0.78, 'precision_macro': 0.79, 'recall_macro': 0.78,
                'roc_auc': 0.87, 'pr_auc': 0.84, 'inference_time': 8.7, 'training_time': 120.3,
                'model_size': 15.8
            },
            'demo_cnn': {
                'accuracy': 0.84, 'f1_macro': 0.83, 'precision_macro': 0.84, 'recall_macro': 0.83,
                'roc_auc': 0.91, 'pr_auc': 0.88, 'inference_time': 45.2, 'training_time': 356.1,
                'model_size': 25.4
            },
            'demo_lstm': {
                'accuracy': 0.85, 'f1_macro': 0.84, 'precision_macro': 0.85, 'recall_macro': 0.84,
                'roc_auc': 0.92, 'pr_auc': 0.89, 'inference_time': 52.1, 'training_time': 412.3,
                'model_size': 28.7
            },
            'demo_bert': {
                'accuracy': 0.87, 'f1_macro': 0.86, 'precision_macro': 0.87, 'recall_macro': 0.86,
                'roc_auc': 0.94, 'pr_auc': 0.91, 'inference_time': 125.3, 'training_time': 1250.8,
                'model_size': 142.7
            }
        }
    
    def _plot_metrics_comparison(self, metrics_data):
        """Построение графиков сравнения метрик"""
        st.subheader("📈 Визуализация сравнения")
        
        col1, col2 = st.columns(2)
        
        with col1:
            # График точности и F1
            fig1, ax1 = plt.subplots(figsize=(10, 6))
            
            models = list(metrics_data.keys())
            model_names = [self._get_model_name(model) for model in models]
            
            accuracy = [metrics_data[model]['accuracy'] for model in models]
            f1_scores = [metrics_data[model]['f1_macro'] for model in models]
            
            x = range(len(models))
            width = 0.35
            
            bars1 = ax1.bar([i - width/2 for i in x], accuracy, width, label='Accuracy', alpha=0.7)
            bars2 = ax1.bar([i + width/2 for i in x], f1_scores, width, label='F1-score', alpha=0.7)
            
            ax1.set_ylabel('Score')
            ax1.set_title('Сравнение Accuracy и F1-score')
            ax1.set_xticks(x)
            ax1.set_xticklabels(model_names, rotation=45)
            ax1.legend()
            ax1.set_ylim(0, 1)
            ax1.grid(True, alpha=0.3)
            
            plt.tight_layout()
            st.pyplot(fig1)
        
        with col2:
            # График времени выполнения
            fig2, ax2 = plt.subplots(figsize=(10, 6))
            
            inference_times = [metrics_data[model]['inference_time'] for model in models]
            
            bars = ax2.bar(model_names, inference_times, alpha=0.7)
            ax2.set_ylabel('Время предсказания (мс)')
            ax2.set_title('Время предсказания моделей')
            ax2.set_xticklabels(model_names, rotation=45)
            ax2.grid(True, alpha=0.3)
            
            for bar, time_val in zip(bars, inference_times):
                height = bar.get_height()
                ax2.text(bar.get_x() + bar.get_width()/2., height + 0.1,
                       f'{time_val:.1f} мс', ha='center', va='bottom', fontsize=8)
            
            plt.tight_layout()
            st.pyplot(fig2)
    
    def run_metrics_analysis(self, tab, options):
        """Анализ метрик качества"""
        with tab:
            st.header("📈 Метрики качества")
            
            # Демонстрационные данные для анализа ресурсов
            st.subheader("⚡ Зависимость качества от ресурсов")
            
            metrics_data = self._create_demo_metrics()
            
            fig, ax = plt.subplots(figsize=(12, 8))
            
            models = list(metrics_data.keys())
            model_names = [self._get_model_name(model) for model in models]
            
            accuracy = [metrics_data[model]['accuracy'] for model in models]
            inference_times = [metrics_data[model]['inference_time'] for model in models]
            model_sizes = [metrics_data[model]['model_size'] for model in models]
            
            # Цвета по типам моделей
            colors = []
            for model in models:
                if 'logistic' in model or 'random_forest' in model:
                    colors.append('#339af0')  # classical ML - blue
                elif 'cnn' in model or 'lstm' in model:
                    colors.append('#51cf66')  # neural networks - green
                else:
                    colors.append('#ff6b6b')  # transformers - red
            
            scatter = ax.scatter(inference_times, accuracy, c=colors, s=[size*10 for size in model_sizes], 
                               alpha=0.7, edgecolors='black')
            ax.set_xlabel('Время предсказания (мс)')
            ax.set_ylabel('Accuracy')
            ax.set_title('Качество vs Время предсказания (размер точек = размер модели)')
            ax.grid(True, alpha=0.3)
            
            # Добавляем подписи
            for i, name in enumerate(model_names):
                ax.annotate(name, (inference_times[i], accuracy[i]), 
                           xytext=(5, 5), textcoords='offset points', fontsize=8)
            
            # Легенда
            from matplotlib.lines import Line2D
            legend_elements = [
                Line2D([0], [0], marker='o', color='w', markerfacecolor='#339af0', 
                      markersize=10, label='Classical ML'),
                Line2D([0], [0], marker='o', color='w', markerfacecolor='#51cf66', 
                      markersize=10, label='Neural Networks'),
                Line2D([0], [0], marker='o', color='w', markerfacecolor='#ff6b6b', 
                      markersize=10, label='Transformers')
            ]
            ax.legend(handles=legend_elements, loc='lower right')
            
            plt.tight_layout()
            st.pyplot(fig)
    
    def run(self):
        """Основной метод запуска приложения"""
        # Загрузка демонстрационных моделей
        if not self.load_demo_models():
            st.error("❌ Не удалось загрузить демонстрационную систему")
            return
        
        # Получение настроек из боковой панели
        options = self.create_sidebar()
        
        # Создание основного интерфейса
        tabs = self.create_main_interface()
        
        # Запуск различных анализов
        self.run_text_classification(tabs[0], options)
        self.run_model_comparison(tabs[1], options)
        
        # Футер
        st.markdown("---")
        st.markdown("""
        <div style='text-align: center; color: gray;'>
        <i>Комплексная система анализа тональности | Классические ML + Нейросети + Трансформеры + AutoML + Multilabel</i>
        </div>
        """, unsafe_allow_html=True)

def main():
    app = SentimentAnalysisApp()
    app.run()

if __name__ == "__main__":
    main()