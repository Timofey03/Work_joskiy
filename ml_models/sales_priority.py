#3

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
import joblib
from sqlalchemy import create_engine
import warnings
from datetime import datetime
import os
warnings.filterwarnings('ignore')

class SalesPriorityModel:
    """ML модель для определения приоритетности продаж"""
    
    def __init__(self, db_url='postgresql://postgres:62gerofa@localhost:5432/retail_db'):
        self.engine = create_engine(db_url)
        self.model = None
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.feature_names = []
        self.accuracy = None
        self.is_fitted = False
    
    def load_data(self):
        """Загрузка данных о продажах для анализа приоритетности"""
        print("📥 Загрузка данных о продажах...")
        
        try:
            # Исправленный запрос под новую структуру БД
            query = """
            SELECT 
                s.sale_id,
                s.sale_date,
                s.product_id,
                p.product_name,
                p.category,
                p.purchase_price,
                p.recommended_price,
                s.quantity,
                s.unit_price,
                s.total_amount,
                s.profit_margin,
                c.customer_id,
                c.country as customer_country,
                c.region as customer_region,
                c.city as customer_city,
                EXTRACT(MONTH FROM s.sale_date) as sale_month,
                EXTRACT(QUARTER FROM s.sale_date) as sale_quarter,
                CASE 
                    WHEN EXTRACT(MONTH FROM s.sale_date) IN (12, 1, 2) THEN 'Winter'
                    WHEN EXTRACT(MONTH FROM s.sale_date) IN (3, 4, 5) THEN 'Spring'
                    WHEN EXTRACT(MONTH FROM s.sale_date) IN (6, 7, 8) THEN 'Summer'
                    ELSE 'Autumn'
                END as season
            FROM sales s
            JOIN products p ON s.product_id = p.product_id
            JOIN customers c ON s.customer_id = c.customer_id
            WHERE s.sale_date >= '2023-01-01'
            ORDER BY s.sale_date
            """
            
            df = pd.read_sql(query, self.engine)
            print(f"✅ Данные о продажах загружены: {df.shape}")
            return df
            
        except Exception as e:
            print(f"❌ Ошибка загрузки данных: {e}")
            return None
    
    def calculate_priority_features(self, df):
        """Расчет признаков для определения приоритетности"""
        print("🔧 Расчет признаков приоритетности...")
        
        # Агрегация по продуктам для создания признаков
        product_stats = df.groupby('product_id').agg({
            'total_amount': ['sum', 'mean', 'std'],
            'quantity': ['sum', 'mean', 'std'],
            'sale_id': 'count',
            'profit_margin': 'mean'
        }).round(2)
        
        product_stats.columns = [
            'total_sales', 'avg_sale_amount', 'std_sale_amount',
            'total_quantity', 'avg_quantity', 'std_quantity', 
            'sales_count', 'avg_profit_margin'
        ]
        product_stats = product_stats.reset_index()
        
        # Агрегация по категориям
        category_stats = df.groupby('category').agg({
            'total_amount': 'sum',
            'quantity': 'sum',
            'sale_id': 'count',
            'profit_margin': 'mean'
        }).round(2)
        
        category_stats.columns = [
            'category_total_sales', 'category_total_quantity', 
            'category_sales_count', 'category_avg_profit_margin'
        ]
        category_stats = category_stats.reset_index()
        
        # Агрегация по регионам клиентов
        region_stats = df.groupby('customer_region').agg({
            'total_amount': 'sum',
            'sale_id': 'count'
        }).round(2)
        
        region_stats.columns = ['region_total_sales', 'region_sales_count']
        region_stats = region_stats.reset_index()
        
        # Объединение с основными данными
        df = df.merge(product_stats, on='product_id', how='left')
        df = df.merge(category_stats, on='category', how='left')
        df = df.merge(region_stats, on='customer_region', how='left')
        
        # Расчет дополнительных признаков
        df['price_to_recommended_ratio'] = (df['unit_price'] / df['recommended_price']).fillna(1)
        df['quantity_to_avg_ratio'] = (df['quantity'] / (df['avg_quantity'] + 1e-10)).fillna(1)
        df['sales_velocity'] = (df['sales_count'] / (df['total_sales'] + 1e-10)).fillna(0)
        df['profitability_score'] = df['profit_margin'] * df['total_amount']
        
        # Заполнение пропусков
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].mean())
        
        # Определение целевой переменной - приоритетность продажи
        # Используем более сбалансированный подход
        df['is_high_priority'] = (
            (df['total_amount'] > df['total_amount'].quantile(0.7)) |  # Крупные заказы (верхние 30%)
            (df['profit_margin'] > df['profit_margin'].quantile(0.7)) |  # Высокая маржа
            (df['quantity'] > df['quantity'].quantile(0.8))  # Большие объемы (верхние 20%)
        ).astype(int)
        
        print(f"✅ Признаки рассчитаны: {df.shape}")
        print(f"   Высокоприоритетных продаж: {df['is_high_priority'].sum()} ({df['is_high_priority'].mean():.1%})")
        print(f"   Стандартных продаж: {len(df) - df['is_high_priority'].sum()} ({(1 - df['is_high_priority'].mean()):.1%})")
        
        return df
    
    def prepare_features(self, df):
        """Подготовка признаков для ML модели"""
        print("🎯 Подготовка признаков для ML...")
        
        # Кодирование категориальных переменных
        categorical_columns = ['category', 'customer_country', 'customer_region', 'season']
        
        df_encoded = df.copy()
        
        for col in categorical_columns:
            if col in df_encoded.columns:
                le = LabelEncoder()
                df_encoded[f'{col}_encoded'] = le.fit_transform(df_encoded[col].astype(str))
                self.label_encoders[col] = le
        
        # Выбор числовых признаков
        numeric_features = [
            'purchase_price', 'recommended_price', 'quantity', 'unit_price', 
            'total_amount', 'profit_margin',
            'total_sales', 'avg_sale_amount', 'std_sale_amount',
            'total_quantity', 'avg_quantity', 'std_quantity', 'sales_count',
            'avg_profit_margin', 'category_total_sales', 'category_total_quantity', 
            'category_sales_count', 'category_avg_profit_margin',
            'region_total_sales', 'region_sales_count',
            'price_to_recommended_ratio', 'quantity_to_avg_ratio', 
            'sales_velocity', 'profitability_score',
            'sale_month', 'sale_quarter'
        ]
        
        # Добавляем закодированные категориальные признаки
        encoded_features = [f'{col}_encoded' for col in categorical_columns if f'{col}_encoded' in df_encoded.columns]
        
        feature_columns = numeric_features + encoded_features
        
        # Убираем признаки с пропусками
        feature_columns = [col for col in feature_columns if col in df_encoded.columns and not df_encoded[col].isnull().all()]
        
        X = df_encoded[feature_columns]
        y = df_encoded['is_high_priority']
        
        # Заполняем пропуски
        X = X.fillna(X.mean())
        
        # Сохраняем названия признаков
        self.feature_names = feature_columns
        
        print(f"✅ Признаки подготовлены: {len(feature_columns)} features")
        print(f"✅ Размерность: X {X.shape}, y {y.shape}")
        
        return X, y
    
    def train(self):
        """Обучение ML модели"""
        print("🎯 Обучение модели приоритетности продаж...")
        
        # Загрузка и подготовка данных
        df = self.load_data()
        if df is None:
            return None
        
        df = self.calculate_priority_features(df)
        X, y = self.prepare_features(df)
        
        # Разделение на тренировочную и тестовую выборки
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.3, random_state=42, stratify=y
        )
        
        # Обучение scaler на тренировочных данных
        self.scaler.fit(X_train)
        X_train_scaled = self.scaler.transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Кросс-валидация
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        
        # Создание и обучение модели с улучшенными параметрами
        self.model = RandomForestClassifier(
            n_estimators=100,  # Увеличили для лучшего качества
            max_depth=15,
            min_samples_split=10,
            min_samples_leaf=5,
            random_state=42,
            n_jobs=-1,
            class_weight='balanced'
        )
        
        # Кросс-валидация
        cv_scores = cross_val_score(self.model, X_train_scaled, y_train, cv=cv, scoring='f1')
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
        print(classification_report(y_test, y_test_pred, target_names=['Стандартный', 'Высокий приоритет']))
        
        # Матрица ошибок
        cm = confusion_matrix(y_test, y_test_pred)
        print("📊 Confusion Matrix:")
        print(cm)
        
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
    
    def predict_priority(self, sale_features):
        """Предсказание приоритетности для новой продажи"""
        if not self.is_fitted:
            raise ValueError("Модель не обучена! Сначала вызовите train()")
        
        try:
            # Подготовка признаков
            sale_df = pd.DataFrame([sale_features])
            
            # Кодирование категориальных переменных
            for col, encoder in self.label_encoders.items():
                if col in sale_df.columns:
                    try:
                        # Пробуем преобразовать существующие значения
                        sale_df[f'{col}_encoded'] = encoder.transform(sale_df[col].astype(str))
                    except ValueError:
                        # Если новое значение, используем наиболее частый класс
                        sale_df[f'{col}_encoded'] = 0
            
            # Выравнивание признаков с тренировочными данными
            for feature in self.feature_names:
                if feature not in sale_df.columns:
                    sale_df[feature] = 0  # Заполняем нулями отсутствующие признаки
            
            # Убедимся, что порядок признаков совпадает
            sale_df = sale_df[self.feature_names]
            
            # Масштабирование
            sale_scaled = self.scaler.transform(sale_df)
            
            # Предсказание
            prediction = self.model.predict(sale_scaled)[0]
            probability = self.model.predict_proba(sale_scaled)[0][1]
            
            return prediction, probability
            
        except Exception as e:
            print(f"❌ Ошибка предсказания: {e}")
            return None, None
    
    def analyze_sales_patterns(self):
        """Анализ паттернов продаж"""
        print("\n📈 АНАЛИЗ ПАТТЕРНОВ ПРОДАЖ")
        print("=" * 35)
        
        df = self.load_data()
        if df is None:
            return
        
        df = self.calculate_priority_features(df)
        
        # Анализ по категориям
        category_analysis = df.groupby('category').agg({
            'total_amount': 'sum',
            'quantity': 'sum',
            'is_high_priority': 'mean',
            'sale_id': 'count',
            'profit_margin': 'mean'
        }).round(3)
        
        category_analysis = category_analysis.rename(columns={
            'total_amount': 'Общая выручка',
            'quantity': 'Общее количество',
            'is_high_priority': 'Доля высокоприоритетных',
            'sale_id': 'Количество продаж',
            'profit_margin': 'Средняя маржа'
        }).sort_values('Доля высокоприоритетных', ascending=False)
        
        print("\n🏷️ АНАЛИЗ ПО КАТЕГОРИЯМ:")
        print(category_analysis.to_string())
        
        # Анализ по сезонам
        season_analysis = df.groupby('season').agg({
            'total_amount': 'sum',
            'is_high_priority': 'mean',
            'sale_id': 'count'
        }).round(3)
        
        season_analysis = season_analysis.rename(columns={
            'total_amount': 'Общая выручка',
            'is_high_priority': 'Доля высокоприоритетных',
            'sale_id': 'Количество продаж'
        }).sort_values('Доля высокоприоритетных', ascending=False)
        
        print("\n🌤️ АНАЛИЗ ПО СЕЗОНАМ:")
        print(season_analysis.to_string())
        
        # Анализ по регионам
        region_analysis = df.groupby('customer_region').agg({
            'total_amount': 'sum',
            'is_high_priority': 'mean',
            'sale_id': 'count'
        }).round(3)
        
        region_analysis = region_analysis.rename(columns={
            'total_amount': 'Общая выручка',
            'is_high_priority': 'Доля высокоприоритетных',
            'sale_id': 'Количество продаж'
        }).sort_values('Доля высокоприоритетных', ascending=False)
        
        print("\n🌍 АНАЛИЗ ПО РЕГИОНАМ:")
        print(region_analysis.to_string())
        
        return {
            'category_analysis': category_analysis,
            'season_analysis': season_analysis,
            'region_analysis': region_analysis
        }
    
    def save_model(self, filepath='sales_priority_model.pkl'):
        """Сохранение модели и всех компонентов"""
        if not self.is_fitted:
            raise ValueError("Модель не обучена! Сначала вызовите train()")
        
        try:
            model_data = {
                'model': self.model,
                'scaler': self.scaler,
                'label_encoders': self.label_encoders,
                'feature_names': self.feature_names,
                'is_fitted': self.is_fitted,
                'metadata': {
                    'model_type': 'RandomForestClassifier',
                    'version': '1.0',
                    'training_date': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                    'accuracy': self.accuracy
                }
            }
            
            # Создаем директорию если нужно
            os.makedirs(os.path.dirname(filepath) if os.path.dirname(filepath) else '.', exist_ok=True)
            
            joblib.dump(model_data, filepath)
            print(f"💾 Модель приоритетности продаж сохранена в: {filepath}")
            return filepath
            
        except Exception as e:
            print(f"❌ Ошибка сохранения модели: {e}")
            return False
    
    def load_model(self, filepath='sales_priority_model.pkl'):
        """Загрузка модели из файла"""
        try:
            if not os.path.exists(filepath):
                print(f"❌ Файл {filepath} не найден")
                return False
            
            model_data = joblib.load(filepath)
            
            self.model = model_data['model']
            self.scaler = model_data['scaler']
            self.label_encoders = model_data['label_encoders']
            self.feature_names = model_data['feature_names']
            self.is_fitted = model_data['is_fitted']
            self.accuracy = model_data['metadata']['accuracy']
            
            print(f"💾 Модель приоритетности продаж загружена из: {filepath}")
            print(f"📅 Дата обучения: {model_data['metadata']['training_date']}")
            print(f"📊 Accuracy: {model_data['metadata']['accuracy']:.4f}")
            
            return True
            
        except Exception as e:
            print(f"❌ Ошибка при загрузке модели: {e}")
            return False

# Главная функция для обучения и сохранения модели
def train_and_save_model():
    """Функция для обучения и сохранения модели"""
    print("🚀 ЗАПУСК ОБУЧЕНИЯ МОДЕЛИ ПРИОРИТЕТНОСТИ ПРОДАЖ")
    print("=" * 60)
    
    # Создание и обучение модели
    ml_model = SalesPriorityModel()
    
    # Обучение
    accuracy = ml_model.train()
    
    if accuracy is not None:
        # Анализ паттернов
        ml_model.analyze_sales_patterns()
        
        # Сохранение модели
        model_path = ml_model.save_model('sales_priority_model.pkl')
        
        if model_path:
            print(f"✅ Модель успешно обучена и сохранена с accuracy: {accuracy:.4f}")
            
            # Тестирование предсказания
            print("\n🧪 Тестирование предсказания...")
            example_sale = {
                'category': 'Электроника',
                'purchase_price': 1200.0,
                'recommended_price': 1800.0,
                'quantity': 3,
                'unit_price': 1700.0,
                'total_amount': 5100.0,
                'profit_margin': 0.28,
                'customer_country': 'Россия',
                'customer_region': 'Москва',
                'season': 'Winter',
                'sale_month': 12,
                'sale_quarter': 4
            }
            
            prediction, probability = ml_model.predict_priority(example_sale)
            
            if prediction is not None:
                print(f"📊 ТЕСТОВОЕ ПРЕДСКАЗАНИЕ:")
                print(f"   🎯 Приоритет: {'🔥 ВЫСОКИЙ' if prediction == 1 else '⚪ СТАНДАРТНЫЙ'}")
                print(f"   📈 Вероятность: {probability:.3f}")
        
        else:
            print("❌ Ошибка сохранения модели")
    else:
        print("❌ Обучение модели не удалось")
    
    return ml_model

# Пример использования модели
def example_usage():
    """Пример использования обученной модели"""
    print("\n🎯 ПРИМЕР ИСПОЛЬЗОВАНИЯ МОДЕЛИ ПРИОРИТЕТНОСТИ ПРОДАЖ")
    print("=" * 65)
    
    # Загрузка модели
    ml_model = SalesPriorityModel()
    if ml_model.load_model('sales_priority_model.pkl'):
        
        # Пример данных для предсказания
        example_sale = {
            'category': 'Электроника',
            'purchase_price': 1200.0,
            'recommended_price': 1800.0,
            'quantity': 3,
            'unit_price': 1700.0,
            'total_amount': 5100.0,
            'profit_margin': 0.28,
            'customer_country': 'Россия',
            'customer_region': 'Москва',
            'season': 'Winter',
            'sale_month': 12,
            'sale_quarter': 4
        }
        
        # Предсказание
        prediction, probability = ml_model.predict_priority(example_sale)
        
        if prediction is not None:
            print(f"📊 РЕЗУЛЬТАТ ПРЕДСКАЗАНИЯ:")
            print(f"   🎯 Приоритет: {'🔥 ВЫСОКИЙ' if prediction == 1 else '⚪ СТАНДАРТНЫЙ'}")
            print(f"   📈 Вероятность: {probability:.3f}")
            print(f"   💡 Score: {probability:.1%}")
            
            # Рекомендации
            if prediction == 1:
                print(f"\n💎 РЕКОМЕНДАЦИИ ДЛЯ ВЫСОКОПРИОРИТЕТНОЙ ПРОДАЖИ:")
                print("   • Приоритетная обработка заказа")
                print("   • Ускоренная доставка")
                print("   • Персональное сопровождение")
                print("   • Специальные условия оплаты")
                print("   • Мониторинг выполнения")
            else:
                print(f"\n📋 СТАНДАРТНЫЕ РЕКОМЕНДАЦИИ:")
                print("   • Стандартная обработка")
                print("   • Регулярная доставка")
                print("   • Базовое сопровождение")

if __name__ == "__main__":
    # Обучение и сохранение модели
    model = train_and_save_model()
    
    # Пример использования
    example_usage()
    
    print("\n✅ ML модель приоритетности продаж готова к использованию!")