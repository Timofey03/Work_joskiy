#2

import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import joblib
from sqlalchemy import create_engine
import warnings
from datetime import datetime
warnings.filterwarnings('ignore')

class SupplierAnalysis:
    """Анализ и оценка поставщиков"""
    
    def __init__(self, db_url='postgresql://postgres:62gerofa@localhost:5432/retail_db'):
        self.engine = create_engine(db_url)
    
    def load_supplier_data(self):
        """Загрузка данных о поставщиках из новой структуры БД"""
        print("📥 Загрузка данных о поставщиках...")
        
        try:
            query = """
            SELECT 
                s.supplier_id,
                s.supplier_name,
                s.country,
                s.city,
                s.reliability_score,
                s.avg_delivery_days,
                s.quality_rating,
                s.payment_terms,
                COUNT(p.purchase_id) as total_orders,
                AVG(p.unit_cost) as avg_unit_cost,
                AVG(p.delivery_days) as actual_avg_delivery,
                COUNT(CASE WHEN p.status = 'delivered' THEN 1 END) as delivered_orders,
                COUNT(CASE WHEN p.status != 'delivered' THEN 1 END) as problematic_orders,
                SUM(p.total_cost) as total_purchase_amount
            FROM suppliers s
            LEFT JOIN purchases p ON s.supplier_id = p.supplier_id
            GROUP BY s.supplier_id, s.supplier_name, s.country, s.city,
                     s.reliability_score, s.avg_delivery_days, s.quality_rating, s.payment_terms
            """
            
            df = pd.read_sql(query, self.engine)
            
            # Расчет дополнительных метрик
            df['delivery_reliability'] = df['delivered_orders'] / (df['total_orders'] + 1)
            df['problem_rate'] = df['problematic_orders'] / (df['total_orders'] + 1)
            df['delivery_accuracy'] = np.where(
                df['actual_avg_delivery'].isna(), 1,
                df['avg_delivery_days'] / df['actual_avg_delivery']
            ).clip(0.5, 1.5)
            
            print(f"✅ Данные о поставщиках загружены: {df.shape}")
            return df
            
        except Exception as e:
            print(f"❌ Ошибка загрузки данных: {e}")
            return None
    
    def analyze_suppliers(self):
        """Анализ и кластеризация поставщиков"""
        print("\n🔍 АНАЛИЗ ПОСТАВЩИКОВ")
        print("=" * 30)
        
        df = self.load_supplier_data()
        if df is None:
            return None
        
        # Признаки для кластеризации
        features = ['reliability_score', 'quality_rating', 'delivery_reliability', 'avg_unit_cost', 'delivery_accuracy']
        X = df[features].fillna(df[features].mean())
        
        # Масштабирование
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # Кластеризация K-means
        kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
        df['cluster'] = kmeans.fit_predict(X_scaled)
        
        # Описание кластеров
        cluster_descriptions = {
            0: "💰 ЭКОНОМ-ПОСТАВЩИКИ: Низкая цена, среднее качество",
            1: "⭐ ПРЕМИУМ-ПОСТАВЩИКИ: Высокое качество и надежность", 
            2: "⚡ БЫСТРЫЕ ПОСТАВЩИКИ: Хорошая доставка, средняя цена",
            3: "🔄 СТАНДАРТНЫЕ ПОСТАВЩИКИ: Сбалансированные показатели"
        }
        
        df['cluster_description'] = df['cluster'].map(cluster_descriptions)
        
        # Расчет общего скора поставщика
        weights = {
            'reliability_score': 0.25,
            'quality_rating': 0.25, 
            'delivery_reliability': 0.20,
            'delivery_accuracy': 0.15,
            'avg_unit_cost': 0.15  # Отрицательный вес
        }
        
        df['supplier_score'] = (
            df['reliability_score'] * weights['reliability_score'] +
            df['quality_rating'] * weights['quality_rating'] +
            df['delivery_reliability'] * weights['delivery_reliability'] +
            df['delivery_accuracy'] * weights['delivery_accuracy'] +
            (1 - df['avg_unit_cost'] / df['avg_unit_cost'].max()) * weights['avg_unit_cost']
        )
        
        # Нормализация скора до 0-100
        df['supplier_score'] = (df['supplier_score'] - df['supplier_score'].min()) / \
                              (df['supplier_score'].max() - df['supplier_score'].min()) * 100
        
        return df
    
    def generate_supplier_report(self, top_n=10):
        """Генерация отчета по поставщикам"""
        print(f"\n📊 ОТЧЕТ ПО ПОСТАВЩИКАМ")
        print("=" * 35)
        
        df = self.analyze_suppliers()
        if df is None:
            return None
        
        # Сортировка по score
        df_sorted = df.sort_values('supplier_score', ascending=False)
        
        print(f"\n🏆 ТОП-{top_n} ПОСТАВЩИКОВ:")
        print("=" * 70)
        
        for i, (_, supplier) in enumerate(df_sorted.head(top_n).iterrows(), 1):
            print(f"\n{i:2}. {supplier['supplier_name']} ({supplier['supplier_id']})")
            print(f"    🌍 Локация: {supplier['city']}, {supplier['country']}")
            print(f"    📊 Score: {supplier['supplier_score']:.1f}/100")
            print(f"    🏷️  Категория: {supplier['cluster_description']}")
            print(f"    ⭐ Надежность: {supplier['reliability_score']:.2f}")
            print(f"    🎯 Качество: {supplier['quality_rating']:.2f}")
            print(f"    📦 Доставка: {supplier['delivery_reliability']:.1%}")
            print(f"    💰 Средняя цена: {supplier['avg_unit_cost']:.2f} руб.")
            print(f"    📈 Заказов: {supplier['total_orders']}")
        
        # Статистика по кластерам
        print(f"\n📈 СТАТИСТИКА ПО КАТЕГОРИЯМ:")
        cluster_stats = df.groupby('cluster_description').agg({
            'supplier_id': 'count',
            'supplier_score': 'mean',
            'avg_unit_cost': 'mean',
            'reliability_score': 'mean'
        }).round(2)
        
        cluster_stats = cluster_stats.rename(columns={
            'supplier_id': 'Кол-во',
            'supplier_score': 'Средний Score',
            'avg_unit_cost': 'Средняя цена',
            'reliability_score': 'Надежность'
        })
        
        print(cluster_stats.to_string())
        
        return df_sorted

    def save_model(self, df_analyzed):
        """Сохранение результатов анализа"""
        if df_analyzed is not None:
            try:
                analysis_data = {
                    'suppliers_data': df_analyzed.to_dict('records'),
                    'analysis_date': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                    'total_suppliers': len(df_analyzed),
                    'model_type': 'supplier_analysis'
                }
                
                joblib.dump(analysis_data, 'supplier_analysis_model.pkl')
                print(f"💾 Анализ поставщиков сохранен в: supplier_analysis_model.pkl")
                return True
                
            except Exception as e:
                print(f"❌ Ошибка сохранения: {e}")
                return False
        else:
            print("❌ Нет данных для сохранения")
            return False

def main():
    """Главная функция"""
    print("🏭 АНАЛИЗ ПОСТАВЩИКОВ")
    print("=" * 25)
    
    analyzer = SupplierAnalysis()
    report = analyzer.generate_supplier_report(top_n=15)
    
    if report is not None:
        analyzer.save_model(report)
        print("\n✅ Анализ поставщиков завершен и сохранен!")
    else:
        print("❌ Анализ поставщиков не удался")

if __name__ == "__main__":
    main()