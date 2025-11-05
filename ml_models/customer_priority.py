#1

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.cluster import KMeans
import joblib
from sqlalchemy import create_engine, text
import warnings
import os
from datetime import datetime
warnings.filterwarnings('ignore')

class CustomerPriorityML:
    """ML модель для классификации приоритетности клиентов"""
    
    def __init__(self, db_url='postgresql://postgres:62gerofa@localhost:5432/retail_db'):
        self.engine = create_engine(db_url)
        self.model = None
        self.scaler = StandardScaler()
        self.feature_names = None
        self.accuracy = None
        self.is_fitted = False
        
    def calculate_logistics_cost(self, from_city, to_city, product_weight, product_volume, is_fragile=False):
        """Расчет стоимости логистики на основе данных из таблицы logistics"""
        try:
            query = text(f"""
            SELECT * FROM logistics 
            WHERE from_city = :from_city AND to_city = :to_city
            """)
            
            with self.engine.connect() as conn:
                logistics_info = pd.read_sql(query, conn, params={'from_city': from_city, 'to_city': to_city})
            
            if logistics_info.empty:
                # Значения по умолчанию если данных нет
                base_cost_per_km = 1.5
                distance = 500
                weight_factor = 1.0 + (product_weight / 100)
                volume_factor = 1.0 + (product_volume / 10)
                fragility_factor = 1.5 if is_fragile else 1.0
                season_factor = 1.0
            else:
                logistics_info = logistics_info.iloc[0]
                base_cost_per_km = logistics_info['base_cost_per_km']
                distance = logistics_info['distance_km']
                weight_factor = logistics_info['weight_factor'] + (product_weight / 100)
                volume_factor = logistics_info['volume_factor'] + (product_volume / 10)
                fragility_factor = logistics_info['fragility_factor'] if is_fragile else 1.0
                season_factor = logistics_info['season_factor']
            
            logistics_cost = (
                base_cost_per_km * distance * 
                weight_factor * volume_factor * 
                fragility_factor * season_factor
            )
            
            return max(round(logistics_cost, 2), 10)
            
        except Exception as e:
            print(f"⚠️ Ошибка расчета логистики: {e}, используем значение по умолчанию")
            return 100.0
    
    def load_and_prepare_data(self):
        """Загрузка и подготовка данных из новой структуры БД"""
        print("📊 Загрузка и подготовка данных...")
        
        try:
            # Используем данные из таблиц customers, sales, products
            query = """
            SELECT 
                c.customer_id,
                c.customer_name,
                c.customer_type,
                c.industry,
                c.country,
                c.region,
                c.city,
                c.total_orders,
                c.total_spent,
                c.avg_order_value,
                c.customer_segment,
                COUNT(s.sale_id) as actual_orders,
                SUM(s.total_amount) as actual_total_spent,
                AVG(s.total_amount) as actual_avg_order_value,
                AVG(s.profit_margin) as avg_profit_margin,
                COUNT(DISTINCT s.product_id) as unique_products
            FROM customers c
            LEFT JOIN sales s ON c.customer_id = s.customer_id
            GROUP BY 
                c.customer_id, c.customer_name, c.customer_type, c.industry,
                c.country, c.region, c.city, c.total_orders, c.total_spent,
                c.avg_order_value, c.customer_segment
            """
            
            df = pd.read_sql(query, self.engine)
            
            if df.empty:
                print("❌ Нет данных для обучения")
                return None
            
            # Расчет дополнительных метрик
            df['order_frequency'] = df['actual_orders'] / (df['total_orders'] + 1)
            df['revenue_per_order'] = df['actual_total_spent'] / (df['actual_orders'] + 1)
            df['customer_lifetime_value'] = df['actual_total_spent'] * df['avg_profit_margin']
            
            # Расчет стоимости логистики (упрощенный)
            df['avg_logistics_cost'] = df['actual_total_spent'] * 0.1  # 10% от суммы заказа
            
            # Создание целевой переменной через кластеризацию
            print("🎯 Кластеризация клиентов...")
            cluster_features = df[['customer_lifetime_value', 'revenue_per_order', 'actual_total_spent', 'avg_profit_margin']].fillna(0)
            
            cluster_scaler = StandardScaler()
            features_scaled = cluster_scaler.fit_transform(cluster_features)
            
            kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
            df['cluster'] = kmeans.fit_predict(features_scaled)
            
            # Определяем приоритетность на основе кластеров
            cluster_stats = df.groupby('cluster')[['customer_lifetime_value', 'revenue_per_order']].mean()
            priority_cluster = cluster_stats['customer_lifetime_value'].idxmax()
            df['priority'] = (df['cluster'] == priority_cluster).astype(int)
            
            print(f"✅ Данные подготовлены: {len(df)} клиентов")
            print(f"   Высокий приоритет: {df['priority'].sum()} ({df['priority'].mean():.1%})")
            
            return df
            
        except Exception as e:
            print(f"❌ Ошибка загрузки данных: {e}")
            return None
    
    def prepare_features(self, df):
        """Подготовка признаков для ML"""
        print("🔧 Подготовка признаков...")
        
        # Кодирование категориальных переменных
        categorical_columns = ['customer_type', 'industry', 'country', 'region', 'customer_segment']
        df_encoded = pd.get_dummies(df, columns=categorical_columns, prefix=categorical_columns)
        
        # Выбор признаков
        base_features = [
            'total_orders', 'total_spent', 'avg_order_value',
            'actual_orders', 'actual_total_spent', 'actual_avg_order_value',
            'avg_profit_margin', 'unique_products', 'order_frequency',
            'revenue_per_order', 'customer_lifetime_value', 'avg_logistics_cost'
        ]
        
        # Добавляем dummy переменные
        dummy_features = [col for col in df_encoded.columns if any(col.startswith(prefix) for prefix in categorical_columns)]
        feature_columns = base_features + dummy_features
        
        X = df_encoded[feature_columns]
        y = df_encoded['priority']
        
        # Заполняем пропуски
        X = X.fillna(X.mean())
        
        # Сохраняем названия признаков
        self.feature_names = feature_columns
        
        print(f"✅ Признаки подготовлены: {len(feature_columns)} features")
        print(f"   Баланс классов: {y.mean():.2%} высокоприоритетных")
        
        return X, y
    
    def train(self):
        """Обучение ML модели"""
        print("🎯 Обучение ML модели приоритетности клиентов...")
        
        # Загрузка и подготовка данных
        df = self.load_and_prepare_data()
        if df is None:
            print("❌ Не удалось загрузить данные для обучения")
            return None
        
        X, y = self.prepare_features(df)
        
        # Разделение на тренировочную и тестовую выборки
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.3, random_state=42, stratify=y
        )
        
        # Масштабирование признаков
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Кросс-валидация
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        
        # Создание и обучение модели
        self.model = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            min_samples_split=5,
            min_samples_leaf=3,
            random_state=42,
            n_jobs=-1,
            class_weight='balanced'
        )
        
        # Кросс-валидация
        cv_scores = cross_val_score(self.model, X_train_scaled, y_train, cv=cv, scoring='f1_macro')
        print(f"✅ Кросс-валидация F1: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
        
        # Обучение модели
        self.model.fit(X_train_scaled, y_train)
        self.is_fitted = True
        
        # Оценка качества
        y_train_pred = self.model.predict(X_train_scaled)
        y_test_pred = self.model.predict(X_test_scaled)
        
        train_accuracy = accuracy_score(y_train, y_train_pred)
        test_accuracy = accuracy_score(y_test, y_test_pred)
        self.accuracy = test_accuracy
        
        print(f"✅ Train Accuracy: {train_accuracy:.4f}")
        print(f"✅ Test Accuracy: {test_accuracy:.4f}")
        
        # Детальная отчетность
        print("\n📊 Classification Report (Test):")
        print(classification_report(y_test, y_test_pred, target_names=['Низкий приоритет', 'Высокий приоритет']))
        
        # Анализ важности признаков
        self.analyze_feature_importance()
        
        return test_accuracy
    
    def analyze_feature_importance(self, top_n=15):
        """Анализ важности признаков"""
        if self.model is None:
            print("❌ Модель не обучена")
            return
        
        try:
            feature_importance = pd.DataFrame({
                'feature': self.feature_names,
                'importance': self.model.feature_importances_
            }).sort_values('importance', ascending=False)
            
            print(f"\n🔍 ТОП-{top_n} ВАЖНЫХ ПРИЗНАКОВ:")
            print("=" * 50)
            
            for i, (_, row) in enumerate(feature_importance.head(top_n).iterrows(), 1):
                print(f"{i:2}. {row['feature']:30} - {row['importance']:.4f}")
            
            return feature_importance
            
        except Exception as e:
            print(f"❌ Ошибка анализа важности признаков: {e}")
            return None
    
    def predict(self, customer_data):
        """Предсказание для новых данных"""
        if not self.is_fitted:
            raise ValueError("Модель не обучена! Сначала вызовите train()")
        
        try:
            # Подготовка признаков
            customer_df = pd.DataFrame([customer_data])
            
            # Кодирование категориальных переменных
            categorical_columns = ['customer_type', 'industry', 'country', 'region', 'customer_segment']
            customer_encoded = pd.get_dummies(customer_df, columns=categorical_columns, prefix=categorical_columns)
            
            # Выравнивание признаков с тренировочными данными
            for feature in self.feature_names:
                if feature not in customer_encoded.columns:
                    customer_encoded[feature] = 0
            
            # Убедимся, что порядок признаков совпадает
            customer_encoded = customer_encoded[self.feature_names]
            
            # Масштабирование
            customer_scaled = self.scaler.transform(customer_encoded)
            
            # Предсказание
            prediction = self.model.predict(customer_scaled)[0]
            probability = self.model.predict_proba(customer_scaled)[0][1]
            
            return prediction, probability
            
        except Exception as e:
            print(f"❌ Ошибка предсказания: {e}")
            return None, None
    
    def save_model(self, filepath='customer_priority_model.pkl'):
        """Сохранение модели и всех компонентов"""
        if not self.is_fitted:
            raise ValueError("Модель не обучена! Сначала вызовите train()")
        
        try:
            model_data = {
                'model': self.model,
                'scaler': self.scaler,
                'feature_names': self.feature_names,
                'is_fitted': self.is_fitted,
                'metadata': {
                    'model_type': 'RandomForestClassifier',
                    'version': '1.0',
                    'training_date': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                    'accuracy': self.accuracy
                }
            }
            
            os.makedirs(os.path.dirname(filepath) if os.path.dirname(filepath) else '.', exist_ok=True)
            joblib.dump(model_data, filepath)
            print(f"💾 Модель приоритетности клиентов сохранена в: {filepath}")
            return filepath
            
        except Exception as e:
            print(f"❌ Ошибка сохранения модели: {e}")
            return False
    
    def load_model(self, filepath='customer_priority_model.pkl'):
        """Загрузка модели из файла"""
        try:
            if not os.path.exists(filepath):
                print(f"❌ Файл {filepath} не найден")
                return False
            
            model_data = joblib.load(filepath)
            
            self.model = model_data['model']
            self.scaler = model_data['scaler']
            self.feature_names = model_data['feature_names']
            self.is_fitted = model_data['is_fitted']
            self.accuracy = model_data['metadata']['accuracy']
            
            print(f"💾 Модель приоритетности клиентов загружена из: {filepath}")
            print(f"📅 Дата обучения: {model_data['metadata']['training_date']}")
            print(f"📊 Accuracy: {model_data['metadata']['accuracy']:.4f}")
            
            return True
            
        except Exception as e:
            print(f"❌ Ошибка при загрузке модели: {e}")
            return False

# Главная функция для обучения и сохранения модели
def train_and_save_model():
    """Функция для обучения и сохранения модели"""
    print("🚀 ЗАПУСК ОБУЧЕНИЯ МОДЕЛИ ПРИОРИТЕТНОСТИ КЛИЕНТОВ")
    print("=" * 60)
    
    ml_model = CustomerPriorityML()
    accuracy = ml_model.train()
    
    if accuracy is not None:
        model_path = ml_model.save_model('customer_priority_model.pkl')
        
        if model_path:
            print(f"✅ Модель успешно обучена и сохранена с accuracy: {accuracy:.4f}")
            
            # Тестирование предсказания
            print("\n🧪 Тестирование предсказания...")
            example_customer = {
                'total_orders': 25,
                'total_spent': 150000,
                'avg_order_value': 6000,
                'actual_orders': 20,
                'actual_total_spent': 120000,
                'actual_avg_order_value': 6000,
                'avg_profit_margin': 0.25,
                'unique_products': 8,
                'order_frequency': 0.8,
                'revenue_per_order': 6000,
                'customer_lifetime_value': 30000,
                'avg_logistics_cost': 12000,
                'customer_type': 'Корпоративный',
                'industry': 'IT',
                'country': 'Россия',
                'region': 'Москва',
                'customer_segment': 'VIP'
            }
            
            prediction, probability = ml_model.predict(example_customer)
            
            if prediction is not None:
                print(f"📊 ТЕСТОВОЕ ПРЕДСКАЗАНИЕ:")
                print(f"   🎯 Приоритет: {'🔥 ВЫСОКИЙ' if prediction == 1 else '⚪ НИЗКИЙ'}")
                print(f"   📈 Вероятность: {probability:.3f}")
        
        else:
            print("❌ Ошибка сохранения модели")
    else:
        print("❌ Обучение модели не удалось")
    
    return ml_model

if __name__ == "__main__":
    model = train_and_save_model()
    print("\n✅ ML модель приоритетности клиентов готова к использованию!")