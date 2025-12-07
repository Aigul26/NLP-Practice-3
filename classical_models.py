# classical_models.py
import pandas as pd
import numpy as np
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import cross_val_score, GridSearchCV
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.ensemble import VotingClassifier, BaggingClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
import warnings
warnings.filterwarnings('ignore')

class ClassicalMLModels:
    """Класс для работы с классическими ML моделями"""
    
    def __init__(self):
        self.models = {}
        self.model_metrics = {}
        self.best_models = {}
        
    def initialize_models(self, problem_type: str = 'multiclass'):
        """Инициализация моделей в зависимости от типа задачи"""
        
        if problem_type == 'binary':
            # Параметры для бинарной классификации
            self.models = {
                'logistic_regression': LogisticRegression(
                    random_state=42, max_iter=1000, class_weight='balanced'
                ),
                'svm': SVC(
                    probability=True, random_state=42, class_weight='balanced'
                ),
                'random_forest': RandomForestClassifier(
                    n_estimators=100, random_state=42, class_weight='balanced'
                ),
                'naive_bayes': MultinomialNB(),
                'gradient_boosting': GradientBoostingClassifier(
                    n_estimators=100, random_state=42
                ),
                'xgboost': XGBClassifier(
                    random_state=42, eval_metric='logloss'
                ),
                'lightgbm': LGBMClassifier(
                    random_state=42, verbose=-1
                ),
                'catboost': CatBoostClassifier(
                    random_state=42, verbose=False
                )
            }
        else:
            # Параметры для многоклассовой классификации
            self.models = {
                'logistic_regression': LogisticRegression(
                    random_state=42, max_iter=1000, multi_class='multinomial'
                ),
                'svm': SVC(
                    probability=True, random_state=42, decision_function_shape='ovo'
                ),
                'random_forest': RandomForestClassifier(
                    n_estimators=100, random_state=42
                ),
                'naive_bayes': MultinomialNB(),
                'gradient_boosting': GradientBoostingClassifier(
                    n_estimators=100, random_state=42
                ),
                'xgboost': XGBClassifier(
                    random_state=42, eval_metric='mlogloss'
                ),
                'lightgbm': LGBMClassifier(
                    random_state=42, verbose=-1
                ),
                'catboost': CatBoostClassifier(
                    random_state=42, verbose=False
                )
            }
    
    def create_ensembles(self):
        """Создание ансамблевых моделей"""
        if not self.models:
            raise ValueError("Сначала инициализируйте базовые модели")
        
        # Создаем ансамбли только если есть обученные модели
        trained_models = [(name, model) for name, model in self.models.items() 
                         if hasattr(model, 'classes_')]
        
        if len(trained_models) >= 2:
            # Voting Classifier
            self.models['voting_hard'] = VotingClassifier(
                estimators=trained_models,
                voting='hard'
            )
            self.models['voting_soft'] = VotingClassifier(
                estimators=trained_models,
                voting='soft'
            )
            
            # Bagging Classifier на основе лучшей модели
            if trained_models:
                best_model_name, best_model = trained_models[0]
                self.models['bagging'] = BaggingClassifier(
                    estimator=best_model,
                    n_estimators=10,
                    random_state=42
                )
    
    def train_models(self, X_train, y_train, cv_folds: int = 5):
        """Обучение всех моделей с кросс-валидацией"""
        self.model_metrics = {}
        
        for name, model in self.models.items():
            try:
                print(f"Обучение {name}...")
                
                # Обучение модели
                model.fit(X_train, y_train)
                
                # Кросс-валидация
                cv_scores = cross_val_score(model, X_train, y_train, cv=cv_folds, scoring='f1_macro')
                
                self.model_metrics[name] = {
                    'cv_mean': cv_scores.mean(),
                    'cv_std': cv_scores.std(),
                    'cv_scores': cv_scores,
                    'trained': True
                }
                
                print(f"✅ {name} обучена (CV F1: {cv_scores.mean():.3f} ± {cv_scores.std():.3f})")
                
            except Exception as e:
                print(f"❌ Ошибка обучения {name}: {e}")
                self.model_metrics[name] = {'trained': False, 'error': str(e)}
    
    def hyperparameter_tuning(self, X_train, y_train, model_name: str, param_grid: dict):
        """Настройка гиперпараметров для конкретной модели"""
        if model_name not in self.models:
            raise ValueError(f"Модель {model_name} не найдена")
        
        print(f"🔧 Настройка гиперпараметров для {model_name}...")
        
        grid_search = GridSearchCV(
            self.models[model_name],
            param_grid,
            cv=5,
            scoring='f1_macro',
            n_jobs=-1,
            verbose=1
        )
        
        grid_search.fit(X_train, y_train)
        
        # Сохраняем лучшую модель
        self.best_models[model_name] = grid_search.best_estimator_
        
        print(f"✅ Лучшие параметры для {model_name}: {grid_search.best_params_}")
        print(f"✅ Лучший score: {grid_search.best_score_:.3f}")
        
        return grid_search.best_estimator_, grid_search.best_params_
    
    def predict(self, model_name: str, X_test):
        """Предсказание с использованием конкретной модели"""
        if model_name not in self.models:
            raise ValueError(f"Модель {model_name} не найдена")
        
        if not hasattr(self.models[model_name], 'predict'):
            raise ValueError(f"Модель {model_name} не обучена")
        
        return self.models[model_name].predict(X_test)
    
    def predict_proba(self, model_name: str, X_test):
        """Предсказание вероятностей с использованием конкретной модели"""
        if model_name not in self.models:
            raise ValueError(f"Модель {model_name} не найдена")
        
        if not hasattr(self.models[model_name], 'predict_proba'):
            raise ValueError(f"Модель {model_name} не поддерживает predict_proba")
        
        return self.models[model_name].predict_proba(X_test)
    
    def evaluate_model(self, model_name: str, X_test, y_test):
        """Оценка модели на тестовых данных"""
        if model_name not in self.models:
            raise ValueError(f"Модель {model_name} не найдена")
        
        y_pred = self.predict(model_name, X_test)
        y_proba = self.predict_proba(model_name, X_test) if hasattr(self.models[model_name], 'predict_proba') else None
        
        accuracy = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average='weighted')
        
        metrics = {
            'accuracy': accuracy,
            'f1_score': f1,
            'predictions': y_pred,
            'probabilities': y_proba
        }
        
        print(f"\n📊 Результаты {model_name}:")
        print(f"Accuracy: {accuracy:.3f}")
        print(f"F1-Score: {f1:.3f}")
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred))
        
        return metrics
    
    def compare_models(self, X_test, y_test):
        """Сравнение всех обученных моделей"""
        comparison_results = {}
        
        for name in self.models:
            if self.model_metrics.get(name, {}).get('trained', False):
                try:
                    metrics = self.evaluate_model(name, X_test, y_test)
                    comparison_results[name] = {
                        'accuracy': metrics['accuracy'],
                        'f1_score': metrics['f1_score'],
                        'cv_mean': self.model_metrics[name]['cv_mean'],
                        'cv_std': self.model_metrics[name]['cv_std']
                    }
                except Exception as e:
                    print(f"❌ Ошибка оценки {name}: {e}")
        
        # Сортировка по F1-score
        sorted_results = sorted(comparison_results.items(), 
                              key=lambda x: x[1]['f1_score'], 
                              reverse=True)
        
        print("\n🏆 Сравнение моделей (по F1-score):")
        for name, metrics in sorted_results:
            print(f"{name:20} | Test F1: {metrics['f1_score']:.3f} | CV F1: {metrics['cv_mean']:.3f} ± {metrics['cv_std']:.3f}")
        
        return sorted_results
    
    def save_model(self, model_name: str, path: str):
        """Сохранение модели"""
        if model_name not in self.models:
            raise ValueError(f"Модель {model_name} не найдена")
        
        joblib.dump(self.models[model_name], path)
        print(f"💾 Модель {model_name} сохранена в {path}")
    
    def load_model(self, model_name: str, path: str):
        """Загрузка модели"""
        self.models[model_name] = joblib.load(path)
        print(f"📥 Модель {model_name} загружена из {path}")

class MultilabelClassifier:
    """Класс для multilabel классификации"""
    
    def __init__(self):
        self.models = {}
        self.problem_types = {}
        
    def initialize_multilabel_models(self, subtype: str = 'emotion'):
        """Инициализация multilabel моделей"""
        
        if subtype == 'emotion':
            self.models = {
                'logistic_multilabel': LogisticRegression(
                    random_state=42, max_iter=1000
                ),
                'random_forest_multilabel': RandomForestClassifier(
                    n_estimators=100, random_state=42
                ),
                'svm_multilabel': SVC(
                    probability=True, random_state=42
                )
            }
        elif subtype == 'topic':
            self.models = {
                'logistic_topic': LogisticRegression(
                    random_state=42, max_iter=1000
                ),
                'random_forest_topic': RandomForestClassifier(
                    n_estimators=100, random_state=42
                ),
                'naive_bayes_topic': MultinomialNB()
            }
        
        for name in self.models:
            self.problem_types[name] = subtype