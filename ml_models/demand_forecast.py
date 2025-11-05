# demand_forecast_improved.py

import pandas as pd
import numpy as np
from sklearn.model_selection import TimeSeriesSplit, cross_val_score, GridSearchCV
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, mean_absolute_percentage_error, r2_score
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
import joblib
import warnings
from sqlalchemy import create_engine
import os
from datetime import datetime, timedelta
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings('ignore')

class ImprovedDemandForecastModel:
    """Улучшенная модель прогнозирования спроса с фокусом на предотвращение переобучения"""
    
    def __init__(self, db_url='postgresql://postgres:62gerofa@localhost:5432/retail_db'):
        self.engine = create_engine(db_url)
        self.best_model = None
        self.feature_names = []
        self.scaler = StandardScaler()
        self.imputer = SimpleImputer(strategy='median')
        
    def load_and_preprocess_data(self):
        """Загрузка и предобработка данных с акцентом на предотвращение переобучения"""
        print("📥 Загрузка данных из ETL-процесса...")
        
        try:
            if os.path.exists('processed_sales_data.csv'):
                data = pd.read_csv('processed_sales_data.csv')
                print(f"✅ Данные загружены из CSV: {data.shape}")
            else:
                print("❌ Файл processed_sales_data.csv не найден.")
                return None, None, None, None
            
            # Очистка данных от дубликатов колонок
            data = data.loc[:, ~data.columns.duplicated()]
            
            # Удаляем проблемные колонки с кириллицей
            problematic_columns = [col for col in data.columns if any(ord(c) > 127 for c in str(col))]
            for col in problematic_columns:
                if col in data.columns:
                    data = data.drop(columns=[col])
                    print(f"⚠️ Удалена проблемная колонка: {col}")
            
            # Фильтруем товары с достаточным количеством данных
            product_counts = data.groupby('product_id').size()
            valid_products = product_counts[product_counts >= 15].index  # Снизили требование
            data = data[data['product_id'].isin(valid_products)]
            
            if data.empty:
                print("❌ Нет товаров с достаточным количеством данных")
                return None, None, None, None
            
            print(f"✅ Обработано {len(data)} записей для {len(valid_products)} товаров")
            
            # ВЫБОР ПРИЗНАКОВ - КЛЮЧЕВОЕ ИЗМЕНЕНИЕ!
            # Исключаем признаки, которые могут вызывать переобучение
            exclude_columns = [
                'product_id', 'product_name', 'category', 'brand', 'year_week', 
                'weekly_quantity', 'year', 'week', 'weekly_quantity_clean'
            ]
            
            # Базовые числовые признаки
            numeric_columns = data.select_dtypes(include=[np.number]).columns.tolist()
            feature_columns = [col for col in numeric_columns if col not in exclude_columns]
            
            # УДАЛЯЕМ ПРИЗНАКИ, КОТОРЫЕ МОГУТ БЫТЬ "УТЕЧКАМИ ДАННЫХ"
            suspicious_columns = [col for col in feature_columns if any(x in col.lower() for x in 
                                                                       ['target', 'quantity', 'sales', 'demand', 'lag_1'])]
            if suspicious_columns:
                print(f"⚠️ Удалены подозрительные признаки: {suspicious_columns}")
                feature_columns = [col for col in feature_columns if col not in suspicious_columns]
            
            # Оставляем только самые важные признаки для предотвращения переобучения
            if len(feature_columns) > 10:
                print(f"⚠️ Слишком много признаков ({len(feature_columns)}). Ограничиваем до 10 самых важных.")
                # Простой отбор по дисперсии
                variances = data[feature_columns].var().sort_values(ascending=False)
                feature_columns = variances.head(10).index.tolist()
            
            X = data[feature_columns]
            y = data['weekly_quantity_clean']
            
            # ДОБАВЛЯЕМ ШУМ ДЛЯ ПРЕДОТВРАЩЕНИЯ ПЕРЕОБУЧЕНИЯ
            print("🔧 Добавление шума для предотвращения переобучения...")
            for col in X.columns:
                noise = np.random.normal(0, X[col].std() * 0.01, len(X))
                X[col] = X[col] + noise
            
            # Обработка пропущенных значений
            if X.isnull().any().any():
                X = self.imputer.fit_transform(X)
                X = pd.DataFrame(X, columns=feature_columns)
            
            print(f"✅ Используется {len(feature_columns)} признаков:")
            for col in feature_columns:
                print(f"   - {col}")
            
            print(f"✅ Размерность: X {X.shape}, y {y.shape}")
            print(f"✅ Диапазон целевой переменной: {y.min():.1f} - {y.max():.1f}")
            
            return X, y, feature_columns, data
            
        except Exception as e:
            print(f"❌ Ошибка загрузки данных: {e}")
            import traceback
            traceback.print_exc()
            return None, None, None, None
    
    def create_time_series_split_cv(self, X, y, n_splits=5):
        """Создание временных разделений с акцентом на проверку обобщающей способности"""
        print("🔄 Создание временных разделений...")
        
        try:
            # Используем меньше разделений для большей стабильности
            tscv = TimeSeriesSplit(n_splits=min(4, len(X)//10))  # Адаптивное количество
            
            X_sorted = X.copy()
            y_sorted = y.copy()
            
            cv_splits = []
            for train_idx, test_idx in tscv.split(X_sorted):
                cv_splits.append((train_idx, test_idx))
            
            print(f"✅ Создано {len(cv_splits)} временных разделений")
            return cv_splits, X_sorted, y_sorted
            
        except Exception as e:
            print(f"❌ Ошибка создания временных разделений: {e}")
            return None, X, y
    
    def train_gradient_boosting(self, X, y, cv_splits):
        """Обучение Gradient Boosting с акцентом на предотвращение переобучения"""
        print("\n🎯 Обучение Gradient Boosting...")
        
        if X is None or len(X) == 0:
            print("❌ Нет данных для обучения")
            return None
        
        try:
            # ПАРАМЕТРЫ ДЛЯ БОРЬБЫ С ПЕРЕОБУЧЕНИЕМ
            param_grid = {
                'n_estimators': [50, 100],  # Меньше деревьев
                'max_depth': [2, 3],        # Меньшая глубина
                'learning_rate': [0.05, 0.1],  # Меньшая скорость обучения
                'subsample': [0.7, 0.8],    # Subsampling для разнообразия
                'min_samples_split': [10, 15],  # Больше минимальных samples
                'min_samples_leaf': [5, 10],    # Больше leaf samples
                'max_features': [0.5, 0.7]  # Ограничение features
            }
            
            # Создаем базовую модель с регуляризацией
            base_model = GradientBoostingRegressor(
                random_state=42,
                validation_fraction=0.1,  # Доля для validation
                n_iter_no_change=5,       # Ранняя остановка
                tol=1e-4
            )
            
            grid_search = GridSearchCV(
                base_model,
                param_grid,
                cv=cv_splits,
                scoring='neg_mean_absolute_error',
                n_jobs=-1,
                verbose=1
            )
            
            print("⏳ Настройка гиперпараметров...")
            grid_search.fit(X, y)
            
            best_estimator = grid_search.best_estimator_
            
            # КРОСС-ВАЛИДАЦИЯ С АКЦЕНТОМ НА ОБОБЩАЮЩУЮ СПОСОБНОСТЬ
            print("📊 Проверка обобщающей способности...")
            cv_scores = cross_val_score(best_estimator, X, y, 
                                      cv=cv_splits, 
                                      scoring='neg_mean_absolute_error')
            
            cv_mae = -cv_scores.mean()
            cv_std = cv_scores.std()
            
            # ПРЕДСКАЗАНИЯ ДЛЯ АНАЛИЗА ПЕРЕОБУЧЕНИЯ
            y_pred = best_estimator.predict(X)
            
            # МЕТРИКИ С АКЦЕНТОМ НА ПРАКТИЧЕСКУЮ ПОЛЕЗНОСТЬ
            mae = mean_absolute_error(y, y_pred)
            rmse = np.sqrt(mean_squared_error(y, y_pred))
            r2 = r2_score(y, y_pred)
            
            # Безопасный расчет MAPE
            if (y != 0).all():
                mape = mean_absolute_percentage_error(y, y_pred)
            else:
                non_zero_mask = y != 0
                if non_zero_mask.any():
                    mape = np.mean(np.abs((y[non_zero_mask] - y_pred[non_zero_mask]) / y[non_zero_mask]))
                else:
                    mape = np.nan
            
            # ДИАГНОСТИКА ПЕРЕОБУЧЕНИЯ
            train_score = best_estimator.score(X, y)
            
            print("\n📈 РЕЗУЛЬТАТЫ ОБУЧЕНИЯ:")
            print(f"   ✅ MAE: {mae:.2f}")
            print(f"   ✅ RMSE: {rmse:.2f}")
            print(f"   ✅ MAPE: {mape:.2%}")
            print(f"   ✅ R²: {r2:.3f}")
            print(f"   📊 CV MAE: {cv_mae:.2f} ± {cv_std:.2f}")
            print(f"   ⚙️  Лучшие параметры: {grid_search.best_params_}")
            
            # ПРОВЕРКА НА ПЕРЕОБУЧЕНИЕ
            if r2 > 0.95 and cv_mae > mae * 2:
                print("🚨 ВОЗМОЖНОЕ ПЕРЕОБУЧЕНИЕ! R² слишком высокий при большой разнице CV и train ошибок")
            elif r2 > 0.98:
                print("⚠️ ВЫСОКИЙ R² - возможны утечки данных в признаках")
            
            self.best_model = {
                'model': best_estimator,
                'mae': mae,
                'rmse': rmse,
                'mape': mape,
                'r2': r2,
                'cv_mae': cv_mae,
                'cv_std': cv_std,
                'best_params': grid_search.best_params_,
                'predictions': y_pred
            }
            
            return self.best_model
            
        except Exception as e:
            print(f"❌ Ошибка при обучении Gradient Boosting: {e}")
            import traceback
            traceback.print_exc()
            return None
    
    def analyze_model_performance(self, X, y, full_data):
        """Детальный анализ производительности с акцентом на диагностику переобучения"""
        if not self.best_model:
            print("❌ Нет обученной модели для анализа")
            return
        
        print("\n🔍 ДИАГНОСТИКА МОДЕЛИ И АНАЛИЗ ПЕРЕОБУЧЕНИЯ")
        print("=" * 60)
        
        try:
            y_pred = self.best_model['model'].predict(X)
            
            # Анализ остатков
            residuals = y - y_pred
            residual_std = residuals.std()
            residual_mean = residuals.mean()
            
            print(f"\n📊 АНАЛИЗ ОСТАТКОВ:")
            print(f"   Среднее остатков: {residual_mean:.4f} (должно быть близко к 0)")
            print(f"   Std остатков: {residual_std:.4f}")
            print(f"   Отношение std остатков к std целевой: {residual_std/y.std():.4f}")
            
            # Проверка нормальности остатков
            from scipy import stats
            _, p_value = stats.normaltest(residuals)
            print(f"   P-value теста на нормальность: {p_value:.4f}")
            
            # Анализ по товарам
            full_data = full_data.copy()
            full_data['prediction'] = y_pred
            full_data['error'] = full_data['prediction'] - full_data['weekly_quantity_clean']
            full_data['abs_error'] = np.abs(full_data['error'])
            
            error_by_product = full_data.groupby('product_name').agg({
                'weekly_quantity_clean': ['mean', 'std'],
                'abs_error': 'mean',
                'error': 'std'
            }).round(2)
            
            print(f"\n📦 СТАТИСТИКА ОШИБОК ПО ТОВАРАМ:")
            print(error_by_product.head(10).to_string())
            
            # Визуализации для диагностики
            plt.figure(figsize=(15, 10))
            
            # 1. Фактические vs Предсказанные
            plt.subplot(2, 3, 1)
            plt.scatter(y, y_pred, alpha=0.6)
            plt.plot([y.min(), y.max()], [y.min(), y.max()], 'r--', lw=2)
            plt.xlabel('Фактические значения')
            plt.ylabel('Предсказанные значения')
            plt.title(f'Фактические vs Предсказанные (R² = {self.best_model["r2"]:.3f})')
            
            # 2. Распределение остатков
            plt.subplot(2, 3, 2)
            plt.hist(residuals, bins=30, alpha=0.7, edgecolor='black')
            plt.axvline(x=0, color='red', linestyle='--')
            plt.xlabel('Остатки')
            plt.ylabel('Частота')
            plt.title('Распределение остатков')
            
            # 3. Остатки vs Предсказанные
            plt.subplot(2, 3, 3)
            plt.scatter(y_pred, residuals, alpha=0.6)
            plt.axhline(y=0, color='red', linestyle='--')
            plt.xlabel('Предсказанные значения')
            plt.ylabel('Остатки')
            plt.title('Остатки vs Предсказанные')
            
            # 4. Важность признаков
            plt.subplot(2, 3, 4)
            feature_importance = self.best_model['model'].feature_importances_
            indices = np.argsort(feature_importance)[::-1]
            
            plt.bar(range(len(feature_importance)), feature_importance[indices])
            plt.xticks(range(len(feature_importance)), [self.feature_names[i] for i in indices], rotation=45)
            plt.title('Важность признаков')
            
            # 5. Временные ряды для примеров товаров
            plt.subplot(2, 3, 5)
            sample_products = full_data['product_id'].unique()[:3]
            for product_id in sample_products:
                product_data = full_data[full_data['product_id'] == product_id]
                plt.plot(product_data['week_num'], product_data['weekly_quantity_clean'], 
                        label=f'Product {product_id}', alpha=0.7)
            plt.xlabel('Номер недели')
            plt.ylabel('Продажи')
            plt.title('Примеры временных рядов')
            plt.legend()
            
            # 6. QQ-plot для проверки нормальности
            plt.subplot(2, 3, 6)
            stats.probplot(residuals, dist="norm", plot=plt)
            plt.title('Q-Q plot остатков')
            
            plt.tight_layout()
            plt.savefig('model_diagnostic_analysis.png', dpi=300, bbox_inches='tight')
            plt.close()
            
            print("💾 Диагностические графики сохранены в 'model_diagnostic_analysis.png'")
            
        except Exception as e:
            print(f"❌ Ошибка при анализе производительности: {e}")
    
    def forecast_future(self, product_id, periods=4):
        """Консервативный прогноз будущих продаж"""
        if not self.best_model:
            print("❌ Модель не обучена")
            return None
        
        try:
            if os.path.exists('processed_sales_data.csv'):
                data = pd.read_csv('processed_sales_data.csv')
                product_data = data[data['product_id'] == product_id].copy()
                
                if product_data.empty:
                    print(f"❌ Нет данных для товара {product_id}")
                    return None
                
                product_data = product_data.sort_values('week_num')
                latest_data = product_data.iloc[-1:].copy()
                
                # Проверяем наличие признаков
                missing_features = [col for col in self.feature_names if col not in latest_data.columns]
                if missing_features:
                    print(f"⚠️ Отсутствуют признаки: {missing_features}")
                    return None
                
                forecasts = []
                historical_mean = product_data['weekly_quantity_clean'].mean()
                historical_std = product_data['weekly_quantity_clean'].std()
                
                for i in range(periods):
                    current_features = latest_data[self.feature_names].iloc[0].copy()
                    
                    # Консервативное обновление временных признаков
                    if 'week_num' in current_features:
                        current_features['week_num'] = current_features['week_num'] + i + 1
                    
                    # Прогнозируем
                    base_prediction = self.best_model['model'].predict([current_features])[0]
                    
                    # ДОБАВЛЯЕМ КОНСЕРВАТИВНОСТЬ В ПРОГНОЗ
                    # Учитываем историческую волатильность
                    conservative_prediction = base_prediction
                    
                    # Ограничиваем экстремальные прогнозы
                    max_reasonable = historical_mean + 2 * historical_std
                    min_reasonable = max(0, historical_mean - 2 * historical_std)
                    
                    conservative_prediction = np.clip(conservative_prediction, min_reasonable, max_reasonable)
                    
                    # Добавляем небольшой шум для реалистичности
                    noise = np.random.normal(0, historical_std * 0.1)
                    final_prediction = max(0, conservative_prediction + noise)
                    
                    forecasts.append({
                        'period': i + 1,
                        'prediction': round(final_prediction, 1),
                        'confidence_interval': f"±{historical_std:.1f}"
                    })
                
                return forecasts
                
            else:
                print("❌ Файл processed_sales_data.csv не найден")
                return None
                
        except Exception as e:
            print(f"❌ Ошибка при прогнозировании: {e}")
            return None
    
    def save_model(self):
        """Сохранение модели"""
        if self.best_model:
            try:
                model_data = {
                    'model': self.best_model['model'],
                    'metrics': self.best_model,
                    'feature_names': self.feature_names,
                    'model_type': 'gradient_boosting_conservative',
                    'training_date': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                    'model_version': '4.0'
                }
                
                joblib.dump(model_data, 'improved_demand_forecast_model.pkl')
                print(f"💾 Модель сохранена в: improved_demand_forecast_model.pkl")
                return True
                
            except Exception as e:
                print(f"❌ Ошибка сохранения модели: {e}")
                return False
        else:
            print("❌ Нет модели для сохранения")
            return False
    
    def run_improved_pipeline(self):
        """Запуск улучшенного пайплайна"""
        print("🚀 ЗАПУСК УЛУЧШЕННОГО ПАЙПЛАЙНА ПРОГНОЗИРОВАНИЯ")
        print("=" * 60)
        
        start_time = datetime.now()
        
        try:
            # 1. Загрузка данных
            X, y, feature_names, full_data = self.load_and_preprocess_data()
            if X is None:
                return None
            
            self.feature_names = feature_names
            
            # 2. Создание CV разделений
            cv_splits, X_sorted, y_sorted = self.create_time_series_split_cv(X, y)
            if cv_splits is None:
                return None
            
            # 3. Обучение Gradient Boosting
            self.train_gradient_boosting(X_sorted, y_sorted, cv_splits)
            
            if not self.best_model:
                return None
            
            # 4. Анализ производительности
            self.analyze_model_performance(X_sorted, y_sorted, full_data)
            
            # 5. Сохранение модели
            self.save_model()
            
            processing_time = datetime.now() - start_time
            print("=" * 60)
            print("✅ ПАЙПЛАЙН ЗАВЕРШЕН!")
            print(f"⏱️  Время выполнения: {processing_time}")
            
            return self.best_model
            
        except Exception as e:
            print(f"❌ Ошибка в пайплайне: {e}")
            import traceback
            traceback.print_exc()
            return None

if __name__ == "__main__":
    print("🤖 УЛУЧШЕННАЯ СИСТЕМА ПРОГНОЗИРОВАНИЯ СПРОСА v4.0")
    print("=" * 50)
    
    model = ImprovedDemandForecastModel()
    best_model = model.run_improved_pipeline()
    
    if best_model:
        print("\n🎉 Модель успешно обучена!")
    else:
        print("\n❌ Обучение модели завершилось с ошибками")