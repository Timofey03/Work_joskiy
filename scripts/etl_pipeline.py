# etl_pipeline.py

import pandas as pd
import numpy as np
from sqlalchemy import create_engine, text
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

class ETLPipeline:
    """Оптимизированный класс для ETL-процесса"""
    
    def __init__(self, db_url='postgresql://postgres:62gerofa@localhost:5432/retail_db'):
        self.engine = create_engine(db_url)
        self.processed_data = None
    
    def extract_data(self):
        """Оптимизированное извлечение данных из БД"""
        
        print("📥 Извлечение данных из БД...")
        
        # Исправленный SQL-запрос с правильным извлечением недели
        query = """
        SELECT 
            s.product_id,
            p.product_name,
            p.category,
            p.brand,
            p.purchase_price,
            DATE_TRUNC('week', s.sale_date) as week_start,
            EXTRACT(WEEK FROM s.sale_date)::INTEGER as week_number,
            EXTRACT(YEAR FROM s.sale_date)::INTEGER as year,
            SUM(s.quantity) as weekly_quantity,
            AVG(s.unit_price) as avg_price,
            SUM(s.total_amount) as total_revenue,
            AVG(COALESCE(s.profit_margin, 0.2)) as avg_profit_margin,
            COUNT(s.sale_id) as transaction_count
        FROM sales s
        JOIN products p ON s.product_id = p.product_id
        WHERE s.sale_date >= '2023-01-01'
        GROUP BY 
            s.product_id, p.product_name, p.category, p.brand, p.purchase_price,
            DATE_TRUNC('week', s.sale_date), EXTRACT(WEEK FROM s.sale_date), EXTRACT(YEAR FROM s.sale_date)
        ORDER BY s.product_id, week_start
        """
        
        try:
            # Загрузка данных
            df = pd.read_sql(query, self.engine)
            
            if df.empty:
                print("❌ Нет данных для обработки")
                return pd.DataFrame()
            
            print(f"✅ Загружено {len(df)} недельных агрегатов продаж")
            print(f"📊 Диапазон дат: {df['week_start'].min()} - {df['week_start'].max()}")
            print(f"✅ Уникальных товаров: {df['product_id'].nunique()}")
            
            return df
            
        except Exception as e:
            print(f"❌ Ошибка при извлечении данных: {e}")
            return pd.DataFrame()
    
    def safe_int_conversion(self, series):
        """Безопасное преобразование в целые числа"""
        try:
            return pd.to_numeric(series, errors='coerce').fillna(0).astype(int)
        except:
            return series.astype(str).str.extract('(\d+)', expand=False).fillna(0).astype(int)
    
    def optimize_data_types(self, df):
        """Оптимизация типов данных для экономии памяти"""
        
        # Оптимизация числовых колонок
        int_columns = ['product_id', 'week_number', 'year', 'transaction_count']
        for col in int_columns:
            if col in df.columns:
                df[col] = self.safe_int_conversion(df[col])
        
        # Оптимизация количественных колонок
        quantity_columns = ['weekly_quantity']
        for col in quantity_columns:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], downcast='unsigned')
        
        # Оптимизация ценовых колонок
        price_columns = ['avg_price', 'total_revenue', 'purchase_price', 'avg_profit_margin']
        for col in price_columns:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], downcast='float')
        
        # Оптимизация категориальных колонок
        categorical_columns = ['category', 'brand', 'product_name']
        for col in categorical_columns:
            if col in df.columns:
                df[col] = df[col].astype('category')
        
        return df
    
    def transform_data(self, df):
        """Оптимизированное преобразование данных"""
        
        if df.empty:
            print("❌ Нет данных для преобразования")
            return pd.DataFrame()
            
        print("🔄 Преобразование данных...")
        
        try:
            # Убедимся, что неделя и год - целые числа
            df['week_number'] = self.safe_int_conversion(df['week_number'])
            df['year'] = self.safe_int_conversion(df['year'])
            
            # Создаем уникальный идентификатор недели
            df['year_week'] = df['year'].astype(str) + '-' + df['week_number'].astype(str).str.zfill(2)
            
            # Убираем ненужные колонки
            columns_to_drop = ['week_start', 'week_number', 'year']
            df = df.drop([col for col in columns_to_drop if col in df.columns], axis=1)
            
            # Создаем полный временной ряд для каждого товара
            all_products = df['product_id'].unique()
            all_weeks = sorted(df['year_week'].unique())
            
            print(f"✅ Уникальных товаров: {len(all_products)}")
            print(f"✅ Уникальных недель: {len(all_weeks)}")
            
            # Создаем полный индекс только для существующих комбинаций
            existing_combinations = df[['product_id', 'year_week']].drop_duplicates()
            full_df = existing_combinations.merge(
                df, on=['product_id', 'year_week'], how='left'
            )
            
            # Заполнение пропусков
            numeric_cols = ['weekly_quantity', 'total_revenue', 'transaction_count']
            price_cols = ['avg_price', 'avg_profit_margin']
            info_cols = ['product_name', 'category', 'brand', 'purchase_price']
            
            # Заполняем нулями там, где это логично
            for col in numeric_cols:
                if col in full_df.columns:
                    full_df[col] = full_df[col].fillna(0)
            
            # Для цен используем forward fill в рамках каждого товара
            for col in price_cols + info_cols:
                if col in full_df.columns:
                    full_df[col] = full_df.groupby('product_id')[col].transform(
                        lambda x: x.ffill().bfill()
                    )
            
            # Заполняем оставшиеся пропуски средними значениями
            for col in price_cols:
                if col in full_df.columns:
                    full_df[col] = full_df[col].fillna(full_df[col].mean())
            
            # Создание временных меток
            full_df['week_num'] = full_df.groupby('product_id').cumcount() + 1
            
            print(f"✅ Данные преобразованы: {len(full_df)} записей")
            return full_df
            
        except Exception as e:
            print(f"❌ Ошибка при преобразовании данных: {e}")
            import traceback
            traceback.print_exc()
            return pd.DataFrame()
    
    def create_features(self, df):
        """Оптимизированное создание признаков"""
        
        if df.empty:
            return pd.DataFrame()
            
        print("🔧 Создание признаков для ML...")
        
        try:
            features_df = df.copy()
            
            # Сортировка по товару и времени
            features_df = features_df.sort_values(['product_id', 'week_num'])
            
            print("✅ Создание лагов...")
            # Создание лагов с обработкой ошибок
            lags = [1, 2, 4]
            for lag in lags:
                try:
                    features_df[f'lag_{lag}'] = features_df.groupby('product_id')['weekly_quantity'].shift(lag)
                except Exception as e:
                    print(f"⚠️ Ошибка при создании лага {lag}: {e}")
                    features_df[f'lag_{lag}'] = np.nan
            
            print("✅ Создание скользящих статистик...")
            # Скользящие статистики с обработкой ошибок
            windows = [4, 8]
            for window in windows:
                try:
                    features_df[f'rolling_mean_{window}'] = features_df.groupby('product_id')['weekly_quantity'].transform(
                        lambda x: x.rolling(window=window, min_periods=1).mean()
                    )
                    features_df[f'rolling_std_{window}'] = features_df.groupby('product_id')['weekly_quantity'].transform(
                        lambda x: x.rolling(window=window, min_periods=1).std()
                    )
                except Exception as e:
                    print(f"⚠️ Ошибка при создании скользящего окна {window}: {e}")
                    features_df[f'rolling_mean_{window}'] = np.nan
                    features_df[f'rolling_std_{window}'] = np.nan
            
            print("✅ Создание сезонных признаков...")
            # Безопасное создание сезонных признаков
            try:
                # Извлекаем номер недели из year_week
                week_numbers = features_df['year_week'].str.split('-').str[1]
                features_df['week_of_year'] = pd.to_numeric(week_numbers, errors='coerce').fillna(1).astype(int)
                features_df['week_of_year'] = features_df['week_of_year'].clip(1, 53)
                
                # Создаем месяц из номера недели
                features_df['month'] = ((features_df['week_of_year'] - 1) / 4.345).astype(int) + 1
                features_df['month'] = features_df['month'].clip(1, 12)
                
            except Exception as e:
                print(f"⚠️ Ошибка при создании сезонных признаков: {e}")
                features_df['week_of_year'] = 1
                features_df['month'] = 1
            
            # Признаки тренда
            features_df['trend'] = features_df.groupby('product_id').cumcount()
            
            print("✅ Создание ценовых признаков...")
            # Ценовые признаки с защитой от деления на ноль
            try:
                features_df['price_ratio'] = np.where(
                    features_df['purchase_price'] > 0,
                    features_df['avg_price'] / features_df['purchase_price'],
                    1.0
                )
                features_df['price_elasticity'] = np.where(
                    features_df['avg_price'] > 0,
                    features_df['weekly_quantity'] / features_df['avg_price'],
                    0
                )
            except Exception as e:
                print(f"⚠️ Ошибка при создании ценовых признаков: {e}")
                features_df['price_ratio'] = 1.0
                features_df['price_elasticity'] = 0
            
            print("✅ Создание признаков эффективности...")
            # Признаки эффективности
            try:
                features_df['revenue_per_transaction'] = np.where(
                    features_df['transaction_count'] > 0,
                    features_df['total_revenue'] / features_df['transaction_count'],
                    0
                )
                features_df['margin_contribution'] = features_df['total_revenue'] * features_df['avg_profit_margin']
            except Exception as e:
                print(f"⚠️ Ошибка при создании признаков эффективности: {e}")
                features_df['revenue_per_transaction'] = 0
                features_df['margin_contribution'] = 0
            
            print("✅ Обработка выбросов...")
            # Безопасная обработка выбросов
            try:
                Q1 = features_df['weekly_quantity'].quantile(0.05)
                Q3 = features_df['weekly_quantity'].quantile(0.95)
                IQR = Q3 - Q1
                lower_bound = max(0, Q1 - 1.5 * IQR)
                upper_bound = Q3 + 1.5 * IQR
                
                features_df['weekly_quantity_clean'] = np.where(
                    features_df['weekly_quantity'] > upper_bound,
                    upper_bound,
                    np.where(
                        features_df['weekly_quantity'] < lower_bound,
                        lower_bound,
                        features_df['weekly_quantity']
                    )
                )
            except Exception as e:
                print(f"⚠️ Ошибка при обработке выбросов: {e}")
                features_df['weekly_quantity_clean'] = features_df['weekly_quantity']
            
            print("✅ Заполнение пропусков...")
            # Заполнение пропусков
            numeric_columns = features_df.select_dtypes(include=[np.number]).columns
            
            for col in numeric_columns:
                try:
                    # Заполняем медианой в рамках группы
                    features_df[col] = features_df.groupby('product_id')[col].transform(
                        lambda x: x.fillna(x.median() if not x.isnull().all() else 0)
                    )
                    # Заполняем оставшиеся нулями
                    features_df[col] = features_df[col].fillna(0)
                except Exception as e:
                    print(f"⚠️ Ошибка при заполнении пропусков для {col}: {e}")
                    features_df[col] = features_df[col].fillna(0)
            
            print("✅ One-Hot Encoding категорий...")
            # Безопасное кодирование категорий
            try:
                # Используем только топ категории для уменьшения размерности
                if 'category' in features_df.columns:
                    top_categories = features_df['category'].value_counts().head(8).index
                    features_df['category_encoded'] = features_df['category'].where(
                        features_df['category'].isin(top_categories), 'Other'
                    )
                    
                    category_dummies = pd.get_dummies(features_df['category_encoded'], prefix='cat')
                    features_df = pd.concat([features_df, category_dummies], axis=1)
                
                # Аналогично для брендов
                if 'brand' in features_df.columns:
                    top_brands = features_df['brand'].value_counts().head(6).index
                    features_df['brand_encoded'] = features_df['brand'].where(
                        features_df['brand'].isin(top_brands), 'Other'
                    )
                    brand_dummies = pd.get_dummies(features_df['brand_encoded'], prefix='brand')
                    features_df = pd.concat([features_df, brand_dummies], axis=1)
                
                print(f"✅ Создано категориальных признаков: {len(category_dummies.columns) if 'category' in features_df.columns else 0} категорий, {len(brand_dummies.columns) if 'brand' in features_df.columns else 0} брендов")
                
            except Exception as e:
                print(f"⚠️ Ошибка при создании категориальных признаков: {e}")
            
            # Удаляем временные колонки
            cols_to_drop = ['category_encoded', 'brand_encoded']
            features_df = features_df.drop([col for col in cols_to_drop if col in features_df.columns], axis=1)
            
            print(f"✅ Всего создано {len(features_df.columns)} признаков")
            return features_df
            
        except Exception as e:
            print(f"❌ Критическая ошибка при создании признаков: {e}")
            import traceback
            traceback.print_exc()
            return pd.DataFrame()
    
    def prepare_ml_dataset(self, features_df, target_product=None, min_samples=5):
        """Оптимизированная подготовка датасета для ML"""
        
        if features_df.empty:
            return pd.DataFrame(), pd.Series(), pd.DataFrame()
        
        print("🎯 Подготовка датасета для ML...")
        
        try:
            # Фильтрация товаров с достаточным количеством данных
            product_counts = features_df.groupby('product_id').size()
            valid_products = product_counts[product_counts >= min_samples].index
            
            if len(valid_products) == 0:
                print("❌ Нет товаров с достаточным количеством данных")
                return pd.DataFrame(), pd.Series(), pd.DataFrame()
            
            if target_product:
                # Для конкретного товара
                if target_product in valid_products:
                    product_data = features_df[features_df['product_id'] == target_product].copy()
                    print(f"✅ Выбран товар: {target_product}")
                else:
                    print(f"❌ Товар {target_product} не имеет достаточного количества данных")
                    return pd.DataFrame(), pd.Series(), pd.DataFrame()
            else:
                # Для топ товаров по продажам
                product_sales = features_df.groupby('product_id')['weekly_quantity'].sum()
                top_products = product_sales.nlargest(10).index
                valid_top_products = [p for p in top_products if p in valid_products]
                
                if not valid_top_products:
                    print("❌ Нет валидных топовых товаров")
                    return pd.DataFrame(), pd.Series(), pd.DataFrame()
                
                product_data = features_df[features_df['product_id'].isin(valid_top_products)].copy()
                print(f"✅ Выбрано {len(valid_top_products)} топовых товаров")
            
            # Удаление строк с пропусками в целевой переменной
            initial_count = len(product_data)
            product_data = product_data.dropna(subset=['weekly_quantity_clean'])
            final_count = len(product_data)
            
            if initial_count != final_count:
                print(f"✅ Удалено {initial_count - final_count} строк с пропусками")
            
            if final_count == 0:
                print("❌ Нет данных после очистки")
                return pd.DataFrame(), pd.Series(), pd.DataFrame()
            
            # Выбор признаков для модели
            exclude_columns = [
                'product_id', 'product_name', 'category', 'brand', 'year_week', 
                'weekly_quantity', 'year', 'week', 'weekly_quantity_clean'
            ]
            
            # Исключаем несуществующие колонки
            exclude_columns = [col for col in exclude_columns if col in product_data.columns]
            
            feature_columns = [col for col in product_data.columns if col not in exclude_columns]
            
            # Добавляем категориальные признаки
            categorical_columns = [col for col in product_data.columns if col.startswith(('cat_', 'brand_'))]
            feature_columns.extend(categorical_columns)
            
            # Убедимся, что все признаки существуют
            available_features = [col for col in feature_columns if col in product_data.columns]
            
            if not available_features:
                print("❌ Нет доступных признаков для обучения")
                return pd.DataFrame(), pd.Series(), pd.DataFrame()
            
            X = product_data[available_features]
            y = product_data['weekly_quantity_clean']
            
            print(f"✅ Размерность датасета: X {X.shape}, y {y.shape}")
            print(f"✅ Используется {len(available_features)} признаков")
            
            return X, y, product_data
            
        except Exception as e:
            print(f"❌ Ошибка при подготовке ML датасета: {e}")
            import traceback
            traceback.print_exc()
            return pd.DataFrame(), pd.Series(), pd.DataFrame()
    
    def run_pipeline(self, target_product=None):
        """Запуск исправленного ETL-пайплайна"""
        
        print("🚀 ЗАПУСК ИСПРАВЛЕННОГО ETL-ПАЙПЛАЙНА")
        print("=" * 50)
        
        start_time = datetime.now()
        
        try:
            # 1. Extract
            raw_data = self.extract_data()
            
            if raw_data.empty:
                print("❌ Нет данных для обработки")
                return None
            
            # 2. Transform
            transformed_data = self.transform_data(raw_data)
            
            if transformed_data.empty:
                print("❌ Ошибка при преобразовании данных")
                return None
            
            # 3. Feature Engineering
            features_data = self.create_features(transformed_data)
            
            if features_data.empty:
                print("❌ Ошибка при создании признаков")
                return None
            
            # 4. Prepare ML Dataset
            X, y, final_data = self.prepare_ml_dataset(features_data, target_product)
            
            if X.empty or y.empty:
                print("❌ Не удалось подготовить данные для ML")
                return None
            
            self.processed_data = {
                'X': X,
                'y': y,
                'full_data': final_data,
                'feature_names': list(X.columns),
                'metadata': {
                    'processing_time': str(datetime.now() - start_time),
                    'total_records': len(final_data),
                    'unique_products': final_data['product_id'].nunique(),
                    'feature_count': X.shape[1],
                    'date_range': f"{final_data['year_week'].min()} - {final_data['year_week'].max()}"
                }
            }
            
            print("=" * 50)
            print("✅ ETL-пайплайн успешно завершен!")
            print(f"📊 Итоговая статистика:")
            print(f"   Время выполнения: {self.processed_data['metadata']['processing_time']}")
            print(f"   Всего записей: {self.processed_data['metadata']['total_records']}")
            print(f"   Уникальных товаров: {self.processed_data['metadata']['unique_products']}")
            print(f"   Признаков для ML: {self.processed_data['metadata']['feature_count']}")
            print(f"   Период данных: {self.processed_data['metadata']['date_range']}")
            
            return self.processed_data
            
        except Exception as e:
            print(f"❌ Критическая ошибка в ETL-пайплайне: {e}")
            import traceback
            traceback.print_exc()
            return None

# Запуск ETL-процесса
if __name__ == "__main__":
    try:
        etl = ETLPipeline()
        
        # Можно указать конкретный товар или оставить None для топовых товаров
        processed_data = etl.run_pipeline(target_product=None)
        
        if processed_data:
            # Сохранение обработанных данных
            processed_data['full_data'].to_csv('processed_sales_data.csv', index=False)
            print("💾 Данные сохранены в 'processed_sales_data.csv'")
            
            # Сохранение списка признаков
            feature_info = pd.DataFrame({
                'feature_name': processed_data['feature_names'],
                'feature_type': 'numeric'
            })
            feature_info.to_csv('feature_names.csv', index=False)
            print("💾 Список признаков сохранен в 'feature_names.csv'")
            
        else:
            print("❌ ETL-пайплайн завершился с ошибкой")
            
    except Exception as e:
        print(f"💥 Критическая ошибка при запуске ETL: {e}")
        import traceback
        traceback.print_exc()