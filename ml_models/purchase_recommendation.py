#5

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error
import joblib
from sqlalchemy import create_engine
import warnings
from datetime import datetime
import os
warnings.filterwarnings('ignore')

class PurchaseRecommendationModel:
    """Модель рекомендаций по закупкам для новой структуры БД"""
    
    def __init__(self, db_url='postgresql://postgres:62gerofa@localhost:5432/retail_db'):
        self.engine = create_engine(db_url)
        self.model = None
        self.feature_names = []
        self.recommendations = None
    
    def load_data(self):
        """Загрузка данных для рекомендаций по закупкам из новой БД"""
        print("📥 Загрузка данных для рекомендаций по закупкам...")
        
        try:
            # Исправленный запрос для новой структуры БД
            query = """
            SELECT 
                p.product_id,
                p.product_name,
                p.category,
                p.purchase_price,
                p.recommended_price,
                p.min_stock_level,
                p.max_stock_level,
                COALESCE(SUM(s.quantity), 0) as total_sold,
                COALESCE(AVG(s.quantity), 0) as avg_weekly_sales,
                COALESCE(sl.quantity, 0) as current_stock,
                COALESCE(po.avg_delivery_days, 14) as delivery_days,
                COALESCE(po.avg_unit_cost, p.purchase_price) as unit_cost,
                COALESCE(po.total_ordered, 0) as total_ordered
            FROM products p
            LEFT JOIN sales s ON p.product_id = s.product_id
            LEFT JOIN stock_levels sl ON p.product_id = sl.product_id
            LEFT JOIN (
                SELECT 
                    product_id, 
                    AVG(delivery_days) as avg_delivery_days,
                    AVG(unit_cost) as avg_unit_cost,
                    SUM(quantity) as total_ordered
                FROM purchases 
                GROUP BY product_id
            ) po ON p.product_id = po.product_id
            GROUP BY 
                p.product_id, p.product_name, p.category, p.purchase_price, 
                p.recommended_price, p.min_stock_level, p.max_stock_level,
                sl.quantity, po.avg_delivery_days, po.avg_unit_cost, po.total_ordered
            """
            
            df = pd.read_sql(query, self.engine)
            print(f"✅ Данные загружены: {df.shape}")
            return df
            
        except Exception as e:
            print(f"❌ Ошибка загрузки данных: {e}")
            return None
    
    def calculate_recommendations(self, df):
        """Расчет рекомендаций по закупкам с улучшенной логикой"""
        print("🔧 Расчет рекомендаций...")
        
        # Расчет недельного спроса на основе исторических данных
        df['weekly_demand'] = np.where(
            df['avg_weekly_sales'] > 0,
            df['avg_weekly_sales'],
            np.where(
                df['total_sold'] > 0,
                df['total_sold'] / 52,  # Предполагаем годовые данные
                1  # Минимальный спрос для новых товаров
            )
        )
        
        # Учитываем сезонность и тренды (упрощенная версия)
        df['seasonal_factor'] = 1.0
        # Можно добавить более сложную логику сезонности
        
        # Расчет безопасности запаса с учетом времени доставки и изменчивости спроса
        df['safety_stock'] = np.maximum(
            df['weekly_demand'] * (df['delivery_days'] / 7) * 1.5,
            df['min_stock_level'] * 0.5  # Минимальный страховой запас
        )
        
        # Расчет рекомендуемого уровня запаса
        df['recommended_stock'] = np.maximum(
            (df['weekly_demand'] * 2) + df['safety_stock'],
            df['min_stock_level']
        )
        
        # Ограничение максимальным уровнем запаса
        df['recommended_stock'] = np.minimum(df['recommended_stock'], df['max_stock_level'])
        
        # Расчет необходимости закупки
        df['need_purchase'] = (
            (df['current_stock'] < (df['weekly_demand'] + df['safety_stock'])) |
            (df['current_stock'] < df['min_stock_level'])
        )
        
        # Расчет рекомендуемого количества для закупки
        df['purchase_quantity'] = np.where(
            df['need_purchase'],
            np.maximum(df['recommended_stock'] - df['current_stock'], 0),
            0
        )
        
        # Округляем до целых чисел
        df['purchase_quantity'] = df['purchase_quantity'].round().astype(int)
        
        # Расчет стоимости закупки
        df['purchase_cost'] = df['purchase_quantity'] * df['unit_cost']
        
        # Приоритет закупки (улучшенная логика)
        df['stock_coverage_days'] = (df['current_stock'] / (df['weekly_demand'] + 0.1)) * 7
        df['sales_velocity'] = df['weekly_demand'] / (df['current_stock'] + 1)
        
        # Определение приоритета на основе покрытия запаса и скорости продаж
        conditions = [
            (df['current_stock'] == 0) | (df['stock_coverage_days'] < 3),
            (df['stock_coverage_days'] < 7),
            (df['stock_coverage_days'] < 14),
            (df['stock_coverage_days'] >= 14)
        ]
        choices = [1, 2, 3, 4]  # 1 - критический, 4 - нормальный
        
        df['purchase_priority'] = np.select(conditions, choices, default=4)
        
        # Учитываем стоимость товара в приоритете (дорогие товары получают более высокий приоритет)
        price_priority = pd.cut(df['unit_cost'], 
                               bins=[0, 1000, 5000, 20000, float('inf')], 
                               labels=[1, 2, 3, 4])
        df['purchase_priority'] = np.maximum(df['purchase_priority'], price_priority.astype(int))
        
        # Ограничиваем приоритет значениями от 1 до 4
        df['purchase_priority'] = df['purchase_priority'].clip(1, 4)
        
        return df
    
    def train_demand_model(self, df):
        """Обучение модели прогнозирования спроса для рекомендаций"""
        print("🎯 Обучение модели прогнозирования спроса...")
        
        try:
            # Подготовка признаков для модели спроса
            feature_cols = [
                'purchase_price', 'recommended_price', 'current_stock', 
                'min_stock_level', 'max_stock_level', 'total_sold'
            ]
            
            # Используем только товары с историей продаж
            df_with_sales = df[df['total_sold'] > 0].copy()
            
            if len(df_with_sales) < 10:
                print("⚠️  Недостаточно данных для обучения модели спроса")
                return False
            
            X = df_with_sales[feature_cols]
            y = df_with_sales['weekly_demand']
            
            # Заполнение пропусков
            X = X.fillna(X.mean())
            y = y.fillna(y.mean())
            
            # Разделение данных
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42
            )
            
            # Обучение модели с улучшенными параметрами
            self.model = RandomForestRegressor(
                n_estimators=100,
                max_depth=10,
                min_samples_split=5,
                random_state=42
            )
            self.model.fit(X_train, y_train)
            
            # Оценка модели
            y_pred = self.model.predict(X_test)
            mae = mean_absolute_error(y_test, y_pred)
            rmse = np.sqrt(mean_squared_error(y_test, y_pred))
            
            print(f"✅ Модель спроса обучена: MAE={mae:.2f}, RMSE={rmse:.2f}")
            self.feature_names = feature_cols
            
            # Прогнозирование спроса для всех товаров
            X_all = df[feature_cols].fillna(df[feature_cols].mean())
            predicted_demand = self.model.predict(X_all)
            df['predicted_weekly_demand'] = np.maximum(predicted_demand, 0.1)
            
            return True
            
        except Exception as e:
            print(f"❌ Ошибка обучения модели спроса: {e}")
            return False
    
    def generate_recommendations(self, top_n=20):
        """Генерация рекомендаций по закупкам"""
        print(f"\n📋 ГЕНЕРАЦИЯ РЕКОМЕНДАЦИЙ ПО ЗАКУПКАМ")
        print("=" * 50)
        
        df = self.load_data()
        if df is None:
            return None
        
        # Расчет рекомендаций
        df = self.calculate_recommendations(df)
        
        # Обучение модели прогнозирования спроса
        model_trained = self.train_demand_model(df)
        
        # Если модель обучена, используем прогнозируемый спрос
        if model_trained:
            print("🔄 Обновление рекомендаций с учетом прогнозируемого спроса...")
            df = self.calculate_recommendations(df)
        
        # Фильтрация товаров, требующих закупки
        purchase_recommendations = df[df['need_purchase']].copy()
        
        if len(purchase_recommendations) == 0:
            print("✅ Все товары в достаточном количестве. Закупки не требуются.")
            self.recommendations = []
            return []

        # Сортировка по приоритету, скорости продаж и стоимости
        purchase_recommendations = purchase_recommendations.sort_values(
            ['purchase_priority', 'sales_velocity', 'purchase_cost'], 
            ascending=[True, False, False]
        ).head(top_n)
        
        # Форматирование вывода
        recommendations = []
        total_cost = 0
        total_quantity = 0
        
        print(f"\n🎯 ТОП-{len(purchase_recommendations)} РЕКОМЕНДАЦИЙ ПО ЗАКУПКАМ:")
        print("=" * 90)
        
        for i, (_, product) in enumerate(purchase_recommendations.iterrows(), 1):
            priority_text = {
                1: "🔴 КРИТИЧЕСКИЙ",
                2: "🟡 ВЫСОКИЙ", 
                3: "🟢 СРЕДНИЙ",
                4: "🔵 НИЗКИЙ"
            }.get(product['purchase_priority'], "⚪ НОРМАЛЬНЫЙ")
            
            # Расчет покрытия запаса в днях
            coverage_days = product['stock_coverage_days']
            
            print(f"\n{i:2}. {product['product_name']} (ID: {product['product_id']})")
            print(f"    📊 Категория: {product['category']}")
            print(f"    📦 Текущий запас: {product['current_stock']} ед. (покрытие: {coverage_days:.1f} дн.)")
            print(f"    📈 Спрос: {product['weekly_demand']:.1f} ед./нед.")
            print(f"    🔮 Рекомендуемая закупка: {product['purchase_quantity']} ед.")
            print(f"    💰 Стоимость закупки: {product['purchase_cost']:,.0f} руб.")
            print(f"    🎯 Приоритет: {priority_text}")
            print(f"    📈 Скорость продаж: {product['sales_velocity']:.2f}")
            print(f"    ⏱️  Время доставки: {product['delivery_days']} дн.")
            print(f"    💵 Цена закупки: {product['unit_cost']:,.0f} руб./ед.")
            
            total_cost += product['purchase_cost']
            total_quantity += product['purchase_quantity']
            
            recommendations.append({
                'product_id': product['product_id'],
                'product_name': product['product_name'],
                'category': product['category'],
                'current_stock': int(product['current_stock']),
                'weekly_demand': round(product['weekly_demand'], 1),
                'stock_coverage_days': round(coverage_days, 1),
                'purchase_quantity': int(product['purchase_quantity']),
                'purchase_cost': round(product['purchase_cost'], 2),
                'unit_cost': round(product['unit_cost'], 2),
                'priority': int(product['purchase_priority']),
                'priority_text': priority_text,
                'sales_velocity': round(product['sales_velocity'], 2),
                'delivery_days': int(product['delivery_days'])
            })
        
        # Статистика по приоритетам
        priority_stats = purchase_recommendations['purchase_priority'].value_counts().sort_index()
        print(f"\n📊 СТАТИСТИКА ПО ПРИОРИТЕТАМ:")
        for priority, count in priority_stats.items():
            priority_name = {
                1: "Критический", 2: "Высокий", 
                3: "Средний", 4: "Низкий"
            }.get(priority, "Неизвестный")
            print(f"   {priority_name}: {count} товаров")
        
        print(f"\n💰 ОБЩАЯ СТОИМОСТЬ ЗАКУПОК: {total_cost:,.0f} руб.")
        print(f"📦 ОБЩЕЕ КОЛИЧЕСТВО: {total_quantity} ед.")
        print(f"📋 ВСЕГО ТОВАРОВ ДЛЯ ЗАКУПКИ: {len(recommendations)}")
        
        self.recommendations = recommendations
        return recommendations

    def save_model(self, filepath='purchase_recommendation_model.pkl'):
        """Сохранение модели и рекомендаций"""
        try:
            model_data = {
                'model': self.model,
                'feature_names': self.feature_names,
                'recommendations': self.recommendations,
                'metadata': {
                    'model_type': 'purchase_recommendation',
                    'version': '2.0',
                    'training_date': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                    'total_recommendations': len(self.recommendations) if self.recommendations else 0,
                    'total_cost': sum([r['purchase_cost'] for r in self.recommendations]) if self.recommendations else 0,
                    'total_quantity': sum([r['purchase_quantity'] for r in self.recommendations]) if self.recommendations else 0
                }
            }
            
            # Создаем директорию если нужно
            os.makedirs(os.path.dirname(filepath) if os.path.dirname(filepath) else '.', exist_ok=True)
            
            joblib.dump(model_data, filepath)
            print(f"💾 Модель и рекомендации по закупкам сохранены в: {filepath}")
            return filepath
            
        except Exception as e:
            print(f"❌ Ошибка сохранения модели: {e}")
            return False

    def load_model(self, filepath='purchase_recommendation_model.pkl'):
        """Загрузка модели из файла"""
        try:
            if not os.path.exists(filepath):
                print(f"❌ Файл {filepath} не найден")
                return False
            
            model_data = joblib.load(filepath)
            
            self.model = model_data['model']
            self.feature_names = model_data['feature_names']
            self.recommendations = model_data['recommendations']
            
            print(f"💾 Модель загружена из: {filepath}")
            print(f"📅 Дата обучения: {model_data['metadata']['training_date']}")
            print(f"📋 Рекомендаций: {len(self.recommendations) if self.recommendations else 0}")
            print(f"💰 Общая стоимость: {model_data['metadata']['total_cost']:,.0f} руб.")
            
            return True
            
        except Exception as e:
            print(f"❌ Ошибка при загрузке модели: {e}")
            return False

    def get_recommendation_summary(self):
        """Получение сводки по рекомендациям"""
        if not self.recommendations:
            print("❌ Нет доступных рекомендаций")
            return None
        
        summary = {
            'total_products': len(self.recommendations),
            'total_cost': sum([r['purchase_cost'] for r in self.recommendations]),
            'total_quantity': sum([r['purchase_quantity'] for r in self.recommendations]),
            'priority_distribution': {},
            'category_distribution': {}
        }
        
        # Распределение по приоритетам
        for rec in self.recommendations:
            priority = rec['priority_text']
            summary['priority_distribution'][priority] = summary['priority_distribution'].get(priority, 0) + 1
            
            category = rec['category']
            summary['category_distribution'][category] = summary['category_distribution'].get(category, 0) + 1
        
        return summary

def main():
    """Главная функция"""
    print("🛒 СИСТЕМА РЕКОМЕНДАЦИЙ ПО ЗАКУПКАМ")
    print("=" * 45)
    
    model = PurchaseRecommendationModel()
    recommendations = model.generate_recommendations(top_n=15)
    
    if recommendations:
        # Получение сводки
        summary = model.get_recommendation_summary()
        if summary:
            print(f"\n📈 СВОДКА ПО РЕКОМЕНДАЦИЯМ:")
            print(f"   Всего товаров: {summary['total_products']}")
            print(f"   Общая стоимость: {summary['total_cost']:,.0f} руб.")
            print(f"   Общее количество: {summary['total_quantity']} ед.")
    
    # Сохраняем все в файл
    if model.save_model('purchase_recommendation_model.pkl'):
        print("\n✅ Система рекомендаций по закупкам завершена!")
    else:
        print("\n⚠️  Модель не была сохранена")

if __name__ == "__main__":
    main()