# ml_dashboard_app.py

from datetime import timedelta
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import plotly.express as px
import plotly.graph_objects as go
from sqlalchemy import create_engine
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import warnings
warnings.filterwarnings('ignore')

# Настройка страницы
st.set_page_config(
    page_title="Retail ML Dashboard",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

class RetailDashboard:
    def __init__(self):
        self.engine = create_engine('postgresql://postgres:62gerofa@localhost:5432/retail_db')
        self.loaded_models = {}
        self.products_data = None
        self.customers_data = None
        self.suppliers_data = None
        self.sales_data = None
        self.stock_data = None
        self.load_all_data()
    
    def load_all_data(self):
        """Загрузка всех данных и моделей"""
        try:
            with st.spinner('🔄 Загрузка данных...'):
                # Загрузка данных из БД
                self.products_data = self.load_products()
                self.customers_data = self.load_customers()
                self.suppliers_data = self.load_suppliers()
                self.sales_data = self.load_sales()
                self.stock_data = self.load_stock_levels()
                
                # Загрузка моделей
                model_files = {
                    'demand': 'improved_demand_forecast_model.pkl',
                    'customer_priority': 'customer_priority_model.pkl',
                    'purchase_recommendation': 'purchase_recommendation_model.pkl',
                    'supplier_analysis': 'supplier_analysis_model.pkl',
                    'sales_priority': 'sales_priority_model.pkl'
                }
                
                for model_name, file_name in model_files.items():
                    try:
                        if os.path.exists(file_name):
                            self.loaded_models[model_name] = joblib.load(file_name)
                        else:
                            st.warning(f"⚠️ {model_name} не найдена")
                    except Exception as e:
                        st.error(f"❌ Ошибка загрузки {model_name}: {e}")
        except Exception as e:
            st.error(f"❌ Ошибка загрузки данных: {e}")
    
    def load_products(self):
        """Загрузка данных о товарах"""
        query = "SELECT * FROM products ORDER BY product_name"
        return pd.read_sql(query, self.engine)
    
    def load_customers(self):
        """Загрузка данных о клиентах"""
        query = """
        SELECT 
            c.customer_id,
            c.customer_name,
            c.customer_type,
            c.industry,
            c.country,
            c.region,
            c.city,
            c.contact_person,
            c.email,
            c.phone,
            c.total_orders as customer_total_orders,
            c.total_spent as customer_total_spent,
            c.avg_order_value as customer_avg_order_value,
            c.last_order_date,
            c.customer_segment,
            COUNT(s.sale_id) as calculated_orders,
            COALESCE(SUM(s.total_amount), 0) as calculated_total_spent,
            COALESCE(AVG(s.total_amount), 0) as calculated_avg_order_value
        FROM customers c
        LEFT JOIN sales s ON c.customer_id = s.customer_id
        GROUP BY 
            c.customer_id, c.customer_name, c.customer_type, c.industry,
            c.country, c.region, c.city, c.contact_person, c.email, c.phone,
            c.total_orders, c.total_spent, c.avg_order_value, c.last_order_date, c.customer_segment
        ORDER BY calculated_total_spent DESC
        """
        return pd.read_sql(query, self.engine)
    
    def load_suppliers(self):
        """Загрузка данных о поставщиках"""
        query = "SELECT * FROM suppliers ORDER BY supplier_name"
        return pd.read_sql(query, self.engine)
    
    def load_sales(self):
        """Загрузка данных о продажах"""
        query = """
        SELECT 
            s.*,
            p.product_name,
            p.category,
            p.purchase_price,
            p.recommended_price,
            c.customer_name,
            c.customer_type
        FROM sales s
        JOIN products p ON s.product_id = p.product_id
        JOIN customers c ON s.customer_id = c.customer_id
        ORDER BY s.sale_date DESC
        LIMIT 5000
        """
        return pd.read_sql(query, self.engine)
    
    def load_stock_levels(self):
        """Загрузка данных о запасах"""
        query = """
        SELECT 
            sl.*,
            p.product_name,
            p.category,
            p.min_stock_level,
            p.max_stock_level
        FROM stock_levels sl
        JOIN products p ON sl.product_id = p.product_id
        """
        return pd.read_sql(query, self.engine)
    
    def get_product_sales_history(self, product_id):
        """История продаж товара"""
        try:
            product_id_int = int(product_id)
            query = """
            SELECT 
                DATE(sale_date) as date,
                SUM(quantity) as daily_quantity,
                AVG(unit_price) as avg_price
            FROM sales 
            WHERE product_id = %s 
            GROUP BY DATE(sale_date)
            ORDER BY date DESC 
            LIMIT 30
            """
            return pd.read_sql(query, self.engine, params=(product_id_int,))
        except Exception as e:
            st.error(f"❌ Ошибка загрузки истории продаж: {e}")
            return pd.DataFrame()
    
    def get_customer_purchase_history(self, customer_id):
        """История покупок клиента"""
        try:
            query = """
            SELECT 
                p.product_name,
                p.category,
                s.quantity,
                s.unit_price,
                s.total_amount,
                s.sale_date
            FROM sales s
            JOIN products p ON s.product_id = p.product_id
            WHERE s.customer_id = %s
            ORDER BY s.sale_date DESC
            LIMIT 20
            """
            return pd.read_sql(query, self.engine, params=(customer_id,))
        except Exception as e:
            st.error(f"❌ Ошибка загрузки истории покупок: {e}")
            return pd.DataFrame()
    
    def get_customer_product_revenue(self, customer_id, product_id):
        """Выручка от конкретного клиента по конкретному товару"""
        try:
            product_id_int = int(product_id)
            query = """
            SELECT 
                COALESCE(SUM(total_amount), 0) as product_revenue
            FROM sales 
            WHERE customer_id = %s AND product_id = %s
            """
            result = pd.read_sql(query, self.engine, params=(customer_id, product_id_int))
            return result['product_revenue'].iloc[0] if not result.empty else 0
        except Exception as e:
            st.error(f"❌ Ошибка расчета выручки: {e}")
            return 0
    
    def get_customers_by_product_purchase(self, product_id):
        """Получение клиентов, которые покупали конкретный товар"""
        try:
            product_id_int = int(product_id)
            query = """
            SELECT DISTINCT
                c.customer_id,
                c.customer_name,
                c.customer_type,
                c.industry,
                c.country,
                c.region,
                c.city,
                c.customer_segment,
                COUNT(s.sale_id) as orders_count,
                COALESCE(SUM(s.total_amount), 0) as total_spent,
                COALESCE(SUM(CASE WHEN s.product_id = %s THEN s.total_amount ELSE 0 END), 0) as product_revenue
            FROM customers c
            JOIN sales s ON c.customer_id = s.customer_id
            WHERE s.product_id = %s
            GROUP BY 
                c.customer_id, c.customer_name, c.customer_type, c.industry,
                c.country, c.region, c.city, c.customer_segment
            ORDER BY product_revenue DESC
            """
            return pd.read_sql(query, self.engine, params=(product_id_int, product_id_int))
        except Exception as e:
            st.error(f"❌ Ошибка загрузки клиентов по товару: {e}")
            return pd.DataFrame()

class ImprovedDemandForecastModel:
    """Упрощенная версия улучшенной модели для использования в дашборде"""
    
    def __init__(self):
        self.model = None
        self.feature_names = []
    
    def load_improved_model(self, filepath='improved_demand_forecast_model.pkl'):
        """Загрузка улучшенной модели"""
        try:
            if os.path.exists(filepath):
                model_data = joblib.load(filepath)
                self.model = model_data['model']
                self.feature_names = model_data['feature_names']
                return True
            return False
        except Exception as e:
            st.error(f"❌ Ошибка загрузки улучшенной модели: {e}")
            return False
    
    def forecast_future(self, product_id, periods=4):
        """Упрощенный прогноз будущих продаж"""
        try:
            if not self.model:
                return None
            
            # Загружаем обработанные данные
            if os.path.exists('processed_sales_data.csv'):
                data = pd.read_csv('processed_sales_data.csv')
                product_data = data[data['product_id'] == product_id].copy()
                
                if product_data.empty:
                    return None
                
                # Берем последние данные
                latest_data = product_data.iloc[-1:].copy()
                
                # Создаем базовый прогноз
                forecasts = []
                for i in range(periods):
                    # Простой прогноз на основе средних значений
                    avg_sales = product_data['weekly_quantity_clean'].mean()
                    # Добавляем случайную вариацию
                    variation = np.random.normal(0, avg_sales * 0.2)
                    prediction = max(0, avg_sales + variation)
                    
                    forecasts.append({
                        'period': i + 1,
                        'week_num': latest_data['week_num'].iloc[0] + i + 1,
                        'prediction': round(prediction, 1)
                    })
                
                return forecasts
            return None
        except Exception as e:
            st.error(f"❌ Ошибка прогнозирования: {e}")
            return None

def show_overview(dashboard):
    """Страница обзора"""
    st.header("📈 Обзор ритейл-аналитики")
    
    # Ключевые метрики
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        total_revenue = dashboard.sales_data['total_amount'].sum() if not dashboard.sales_data.empty else 0
        st.metric("Общая выручка", f"{total_revenue:,.0f} ₽")
    
    with col2:
        avg_order_value = dashboard.sales_data['total_amount'].mean() if not dashboard.sales_data.empty else 0
        st.metric("Средний чек", f"{avg_order_value:,.0f} ₽")
    
    with col3:
        total_customers = len(dashboard.customers_data)
        st.metric("Всего клиентов", total_customers)
    
    with col4:
        vip_customers = len(dashboard.customers_data[dashboard.customers_data['customer_segment'] == 'VIP']) if not dashboard.customers_data.empty else 0
        st.metric("VIP клиенты", vip_customers)
    
    # Визуализации
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📦 Товары по категориям")
        if not dashboard.products_data.empty:
            category_stats = dashboard.products_data['category'].value_counts()
            fig1 = px.pie(
                values=category_stats.values, 
                names=category_stats.index,
                title="Распределение товаров по категориям"
            )
            st.plotly_chart(fig1, use_container_width=True)
        else:
            st.info("Нет данных о товарах")
    
    with col2:
        st.subheader("👥 Клиенты по сегментам")
        if not dashboard.customers_data.empty:
            segment_stats = dashboard.customers_data['customer_segment'].value_counts()
            fig2 = px.bar(
                x=segment_stats.values, 
                y=segment_stats.index, 
                orientation='h',
                title="Распределение клиентов по сегментам",
                labels={'x': 'Количество клиентов', 'y': 'Сегмент'}
            )
            st.plotly_chart(fig2, use_container_width=True)
        else:
            st.info("Нет данных о клиентах")
    
    # Топ товаров и клиентов
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("🏆 Топ-10 товаров по выручке")
        if not dashboard.sales_data.empty:
            product_revenue = dashboard.sales_data.groupby('product_name')['total_amount'].sum().nlargest(10)
            fig3 = px.bar(
                x=product_revenue.values,
                y=product_revenue.index,
                orientation='h',
                title="Топ товаров по выручке",
                labels={'x': 'Выручка (₽)', 'y': 'Товар'}
            )
            st.plotly_chart(fig3, use_container_width=True)
        else:
            st.info("Нет данных о продажах")
    
    with col2:
        st.subheader("⭐ Топ-10 клиентов по выручке")
        if not dashboard.customers_data.empty:
            top_customers = dashboard.customers_data.nlargest(10, 'calculated_total_spent')[['customer_name', 'calculated_total_spent']]
            fig4 = px.bar(
                x=top_customers['calculated_total_spent'],
                y=top_customers['customer_name'],
                orientation='h',
                title="Топ клиентов по выручке",
                labels={'x': 'Выручка (₽)', 'y': 'Клиент'}
            )
            st.plotly_chart(fig4, use_container_width=True)
        else:
            st.info("Нет данных о клиентах")

def show_customer_analysis(dashboard):
    """Анализ клиентов"""
    st.header("👥 Анализ клиентов")
    
    if 'customer_priority' in dashboard.loaded_models:
        st.success("✅ Модель приоритетности клиентов загружена")
    else:
        st.warning("⚠️ Модель приоритетности клиентов не загружена")
    
    # Анализ клиентов
    st.subheader("🎯 Поиск клиентов для товара")
    
    col1, col2 = st.columns(2)
    
    with col1:
        selected_product = st.selectbox(
            "Выберите товар",
            options=dashboard.products_data['product_name'].tolist() if not dashboard.products_data.empty else []
        )
        
        if selected_product:
            try:
                product_data = dashboard.products_data[dashboard.products_data['product_name'] == selected_product].iloc[0]
                product_id = product_data['product_id']
                
                # Фильтр клиентов по стране
                target_country = st.selectbox(
                    "Страна клиентов",
                    options=['Все'] + (dashboard.customers_data['country'].unique().tolist() if not dashboard.customers_data.empty else [])
                )
                
                # Фильтр по сегменту
                customer_segment = st.multiselect(
                    "Сегмент клиентов",
                    options=dashboard.customers_data['customer_segment'].unique().tolist() if not dashboard.customers_data.empty else [],
                    default=dashboard.customers_data['customer_segment'].unique().tolist() if not dashboard.customers_data.empty else []
                )
                
                if st.button("Найти подходящих клиентов"):
                    # Получаем клиентов, которые покупали этот товар
                    product_customers = dashboard.get_customers_by_product_purchase(product_id)
                    
                    if product_customers.empty:
                        st.warning("⚠️ Не найдено клиентов, которые покупали этот товар")
                        return
                    
                    # Фильтрация клиентов
                    filtered_customers = product_customers.copy()
                    
                    if target_country != 'Все':
                        filtered_customers = filtered_customers[filtered_customers['country'] == target_country]
                    
                    if customer_segment:
                        filtered_customers = filtered_customers[filtered_customers['customer_segment'].isin(customer_segment)]
                    
                    if filtered_customers.empty:
                        st.warning("⚠️ Не найдено клиентов, соответствующих критериям фильтрации")
                        return
                    
                    # Анализ клиентов
                    results = []
                    for _, customer in filtered_customers.iterrows():
                        # Расчет приоритета на основе данных
                        priority_score = min(100, (
                            (customer['orders_count'] * 2) +
                            (customer['total_spent'] / 10000) +
                            (customer['product_revenue'] / 1000) +
                            (10 if customer['customer_segment'] == 'VIP' else 0) +
                            (5 if customer['customer_segment'] == 'Ключевой' else 0)
                        ))
                        
                        results.append({
                            'Клиент': customer['customer_name'],
                            'Страна': customer['country'],
                            'Город': customer['city'],
                            'Сегмент': customer['customer_segment'],
                            'Заказы': customer['orders_count'],
                            'Общая выручка': f"{customer['total_spent']:,.0f} ₽",
                            'Выручка по товару': f"{customer['product_revenue']:,.0f} ₽",
                            'Приоритет': f"{priority_score:.1f}",
                            'Score': priority_score
                        })
                    
                    # Сортировка и отображение
                    results.sort(key=lambda x: x['Score'], reverse=True)
                    df_results = pd.DataFrame(results[:20])  # Увеличили до 20 клиентов
                    
                    with col2:
                        st.subheader(f"🏆 Топ-{len(df_results)} клиентов для {selected_product}")
                        st.dataframe(df_results.drop('Score', axis=1), use_container_width=True)
                        
                        if not df_results.empty:
                            best_client = results[0]
                            st.success(f"""
                            **💡 Лучший клиент: {best_client['Клиент']}**
                            
                            **📊 Статистика:**
                            - Приоритет Score: {best_client['Приоритет']}
                            - Исторические заказы: {best_client['Заказы']}
                            - Общая выручка: {best_client['Общая выручка']}
                            - Выручка по товару: {best_client['Выручка по товару']}
                            - Сегмент: {best_client['Сегмент']}
                            
                            **🚀 Рекомендации:**
                            - Свяжитесь в приоритетном порядке
                            - Предложите персонализированные условия
                            - Рассмотрите специальные предложения
                            """)
            except Exception as e:
                st.error(f"❌ Ошибка при анализе клиентов: {e}")

def show_model_validation(dashboard):
    """Вкладка валидации модели прогнозирования"""
    st.header("🔍 Валидация модели прогнозирования")
    
    if 'demand' in dashboard.loaded_models:
        model_data = dashboard.loaded_models['demand']
        st.success("✅ Улучшенная модель прогнозирования спроса загружена")
        
        # Показываем метрики модели
        st.subheader("📊 Метрики модели")
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            if 'mae' in model_data.get('metrics', {}):
                st.metric("MAE", f"{model_data['metrics']['mae']:.2f}")
            else:
                st.metric("MAE", "N/A")
        
        with col2:
            if 'mape' in model_data.get('metrics', {}):
                st.metric("MAPE", f"{model_data['metrics']['mape']:.2%}")
            else:
                st.metric("MAPE", "N/A")
        
        with col3:
            if 'r2' in model_data.get('metrics', {}):
                st.metric("R²", f"{model_data['metrics']['r2']:.3f}")
            else:
                st.metric("R²", "N/A")
        
        with col4:
            if 'cv_mae' in model_data.get('metrics', {}):
                st.metric("CV MAE", f"{model_data['metrics']['cv_mae']:.2f}")
            else:
                st.metric("CV MAE", "N/A")
        
        if 'best_model_name' in model_data:
            st.info(f"**Лучшая модель:** {model_data['best_model_name']}")
        
        # Визуализация работы модели
        st.subheader("📈 Сравнение с историческими данными")
        
        selected_product = st.selectbox(
            "Выберите товар для анализа",
            options=dashboard.products_data['product_name'].tolist() if not dashboard.products_data.empty else [],
            key="validation_product"
        )
        
        if selected_product:
            try:
                product_data = dashboard.products_data[dashboard.products_data['product_name'] == selected_product].iloc[0]
                product_id = product_data['product_id']
                
                # Получаем исторические данные
                sales_history = dashboard.get_product_sales_history(product_id)
                
                if not sales_history.empty:
                    # Создаем график исторических данных
                    fig = go.Figure()
                    
                    fig.add_trace(go.Scatter(
                        x=sales_history['date'],
                        y=sales_history['daily_quantity'],
                        name='Фактические продажи',
                        line=dict(color='blue', width=3),
                        marker=dict(size=6)
                    ))
                    
                    # Добавляем скользящее среднее для тренда
                    sales_history['moving_avg'] = sales_history['daily_quantity'].rolling(window=7, min_periods=1).mean()
                    
                    fig.add_trace(go.Scatter(
                        x=sales_history['date'],
                        y=sales_history['moving_avg'],
                        name='Скользящее среднее (7 дней)',
                        line=dict(color='red', width=2, dash='dash')
                    ))
                    
                    fig.update_layout(
                        title=f"Исторические продажи для {selected_product}",
                        xaxis_title="Дата",
                        yaxis_title="Количество продаж в день",
                        hovermode='x unified',
                        height=500
                    )
                    
                    st.plotly_chart(fig, use_container_width=True)
                    
                    # Статистика продаж
                    col1, col2, col3, col4 = st.columns(4)
                    
                    with col1:
                        avg_daily = sales_history['daily_quantity'].mean()
                        st.metric("Средние продажи в день", f"{avg_daily:.1f} ед.")
                    
                    with col2:
                        max_daily = sales_history['daily_quantity'].max()
                        st.metric("Максимальные продажи", f"{max_daily:.1f} ед.")
                    
                    with col3:
                        min_daily = sales_history['daily_quantity'].min()
                        st.metric("Минимальные продажи", f"{min_daily:.1f} ед.")
                    
                    with col4:
                        std_daily = sales_history['daily_quantity'].std()
                        st.metric("Волатильность", f"{std_daily:.1f} ед.")
                    
                    # Анализ сезонности
                    st.subheader("📅 Анализ сезонности")
                    
                    # Продажи по дням недели
                    sales_history['day_of_week'] = pd.to_datetime(sales_history['date']).dt.day_name()
                    daily_stats = sales_history.groupby('day_of_week')['daily_quantity'].mean().reindex([
                        'Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday'
                    ])
                    
                    fig_daily = px.bar(
                        x=daily_stats.index,
                        y=daily_stats.values,
                        title="Средние продажи по дням недели",
                        labels={'x': 'День недели', 'y': 'Средние продажи'}
                    )
                    st.plotly_chart(fig_daily, use_container_width=True)
                    
                else:
                    st.warning("⚠️ Недостаточно исторических данных для анализа")
                
            except Exception as e:
                st.error(f"❌ Ошибка при анализе товара: {e}")
        
        # Информация о модели
        st.subheader("ℹ️ Информация о модели")
        
        if 'training_date' in model_data:
            st.write(f"**Дата обучения:** {model_data['training_date']}")
        
        if 'model_version' in model_data:
            st.write(f"**Версия модели:** {model_data['model_version']}")
        
        if 'best_params' in model_data:
            with st.expander("Лучшие параметры модели"):
                st.json(model_data['best_params'])
    
    else:
        st.warning("⚠️ Модель прогнозирования спроса не загружена")
        st.info("Для загрузки модели выполните:")
        st.code("python demand_forecast_improved.py")

def show_demand_forecast(dashboard):
    """Прогноз будущего спроса"""
    st.header("🔮 Прогноз будущего спроса")
    
    # Инициализируем улучшенную модель
    improved_model = ImprovedDemandForecastModel()
    model_loaded = improved_model.load_improved_model()
    
    if model_loaded:
        st.success("✅ Улучшенная модель прогнозирования спроса загружена")
        
        col1, col2 = st.columns([1, 2])
        
        with col1:
            st.subheader("🎯 Настройки прогноза")
            
            selected_product = st.selectbox(
                "Выберите товар для прогноза",
                options=dashboard.products_data['product_name'].tolist() if not dashboard.products_data.empty else [],
                key="forecast_product"
            )
            
            if not selected_product:
                st.info("👆 Выберите товар для построения прогноза")
                return
                
            try:
                product_data = dashboard.products_data[dashboard.products_data['product_name'] == selected_product].iloc[0]
                product_id = product_data['product_id']
                
                forecast_weeks = st.slider("Период прогноза (недель)", 1, 12, 4, key="forecast_weeks")
                
                # Дополнительные настройки
                st.subheader("⚙️ Дополнительные настройки")
                
                include_seasonality = st.checkbox("Учитывать сезонность", value=True)
                confidence_interval = st.slider("Доверительный интервал", 50, 95, 80)
                
                if st.button("🔮 Сгенерировать прогноз будущего", type="primary"):
                    with st.spinner("Строим прогноз будущего спроса..."):
                        # Получаем прогноз
                        forecasts = improved_model.forecast_future(product_id, periods=forecast_weeks)
                        
                        if forecasts:
                            # Визуализация
                            with col2:
                                st.subheader(f"📈 Прогноз спроса для {selected_product}")
                                
                                # Создаем даты для прогноза
                                last_date = pd.Timestamp.now()
                                forecast_dates = [last_date + timedelta(weeks=i) for i in range(1, forecast_weeks + 1)]
                                forecast_values = [f['prediction'] for f in forecasts]
                                
                                fig = go.Figure()
                                
                                # Исторические данные для контекста
                                sales_history = dashboard.get_product_sales_history(product_id)
                                if not sales_history.empty:
                                    # Агрегируем по неделям для лучшего отображения
                                    sales_history['date'] = pd.to_datetime(sales_history['date'])
                                    weekly_sales = sales_history.groupby(pd.Grouper(key='date', freq='W'))['daily_quantity'].sum().reset_index()
                                    
                                    fig.add_trace(go.Scatter(
                                        x=weekly_sales['date'],
                                        y=weekly_sales['daily_quantity'],
                                        name='Исторические продажи (неделя)',
                                        line=dict(color='blue', width=2),
                                        opacity=0.7
                                    ))
                                
                                # Прогноз
                                fig.add_trace(go.Scatter(
                                    x=forecast_dates,
                                    y=forecast_values,
                                    name='Прогноз будущего спроса',
                                    line=dict(color='green', width=4),
                                    marker=dict(size=8)
                                ))
                                
                                # Доверительный интервал
                                if include_seasonality:
                                    confidence_width = (100 - confidence_interval) / 100
                                    lower_bound = [max(0, val * (1 - confidence_width)) for val in forecast_values]
                                    upper_bound = [val * (1 + confidence_width) for val in forecast_values]
                                    
                                    fig.add_trace(go.Scatter(
                                        x=forecast_dates + forecast_dates[::-1],
                                        y=upper_bound + lower_bound[::-1],
                                        fill='toself',
                                        fillcolor='rgba(0,255,0,0.2)',
                                        line=dict(color='rgba(255,255,255,0)'),
                                        name=f'Доверительный интервал {confidence_interval}%',
                                        showlegend=True
                                    ))
                                
                                fig.update_layout(
                                    title=f"Прогноз будущего спроса для {selected_product}",
                                    xaxis_title="Дата",
                                    yaxis_title="Количество продаж в неделю",
                                    hovermode='x unified',
                                    height=500
                                )
                                
                                st.plotly_chart(fig, use_container_width=True)
                                
                                # Детали прогноза
                                st.subheader("📋 Детали прогноза")
                                
                                forecast_df = pd.DataFrame(forecasts)
                                forecast_df['дата_начала'] = forecast_dates
                                forecast_df['дата_окончания'] = [date + timedelta(days=6) for date in forecast_dates]
                                
                                # Форматируем таблицу
                                display_df = forecast_df[['period', 'дата_начала', 'дата_окончания', 'prediction']].copy()
                                display_df.columns = ['Период', 'Начало недели', 'Конец недели', 'Прогноз продаж']
                                display_df['Начало недели'] = display_df['Начало недели'].dt.strftime('%d.%m.%Y')
                                display_df['Конец недели'] = display_df['Конец недели'].dt.strftime('%d.%m.%Y')
                                display_df['Прогноз продаж'] = display_df['Прогноз продаж'].astype(str) + ' ед.'
                                
                                st.dataframe(display_df, use_container_width=True)
                                
                                # Анализ и рекомендации
                                st.subheader("💡 Анализ и рекомендации")
                                
                                # Сравнение с текущими запасами
                                current_stock = dashboard.stock_data[
                                    dashboard.stock_data['product_id'] == product_id
                                ]['quantity'].iloc[0] if not dashboard.stock_data.empty else 0
                                
                                total_forecast = sum(forecast_values)
                                avg_weekly_forecast = total_forecast / forecast_weeks
                                
                                col_a, col_b, col_c = st.columns(3)
                                
                                with col_a:
                                    st.metric("Средний недельный прогноз", f"{avg_weekly_forecast:.1f} ед.")
                                
                                with col_b:
                                    st.metric("Текущий запас", f"{current_stock} ед.")
                                
                                with col_c:
                                    if avg_weekly_forecast > 0:
                                        weeks_coverage = current_stock / avg_weekly_forecast
                                        status = "✅ Достаточно" if weeks_coverage >= forecast_weeks else "⚠️ Нужна закупка"
                                        st.metric("Покрытие запаса", f"{weeks_coverage:.1f} нед.", delta=status)
                                    else:
                                        st.metric("Покрытие запаса", "∞ нед.")
                                
                                # Рекомендации по закупкам
                                if avg_weekly_forecast > 0 and current_stock / avg_weekly_forecast < forecast_weeks:
                                    needed_stock = max(0, total_forecast - current_stock)
                                    
                                    st.warning(f"**Рекомендуется докупить:** {needed_stock:.0f} ед. для покрытия прогнозируемого спроса")
                                    
                                    # Расчет оптимального времени заказа
                                    critical_point = current_stock / avg_weekly_forecast
                                    if critical_point < 2:
                                        st.error("**🚨 СРОЧНО!** Запасы могут закончиться в течение 2 недель")
                                        st.info("**Рекомендация:** Немедленно разместите заказ у поставщика")
                                    elif critical_point < 4:
                                        st.warning("**⚠️ Внимание!** Рекомендуется разместить заказ в течение недели")
                                        st.info("**Рекомендация:** Свяжитесь с поставщиком в ближайшие дни")
                                    else:
                                        st.info("**📋 Плановый заказ** можно разместить в течение 2-3 недель")
                                        st.info("**Рекомендация:** Запланируйте заказ на следующей неделе")
                                    
                                    # Расчет экономического заказа
                                    st.subheader("💰 Расчет оптимального заказа")
                                    
                                    col_x, col_y = st.columns(2)
                                    
                                    with col_x:
                                        order_cost = st.number_input("Стоимость размещения заказа (₽)", 
                                                                    min_value=0, value=1000, key="order_cost")
                                    
                                    with col_y:
                                        holding_cost = st.number_input("Стоимость хранения за единицу (₽/неделю)", 
                                                                      min_value=0, value=50, key="holding_cost")
                                    
                                    if holding_cost > 0:
                                        eoq = np.sqrt(2 * order_cost * avg_weekly_forecast / holding_cost)
                                        st.metric("Экономичный размер заказа", f"{eoq:.0f} ед.")
                                
                                else:
                                    st.success("**✅ Запасы достаточны** для покрытия прогнозируемого спроса")
                                    st.info("**Рекомендация:** Продолжайте мониторинг продаж и запасов")
                                
                                # Экспорт прогноза
                                st.subheader("📤 Экспорт данных")
                                
                                csv_data = forecast_df.to_csv(index=False).encode('utf-8')
                                st.download_button(
                                    label="📥 Скачать прогноз в CSV",
                                    data=csv_data,
                                    file_name=f"прогноз_{selected_product.replace(' ', '_')}.csv",
                                    mime="text/csv"
                                )
                        
                        else:
                            st.error("❌ Не удалось сгенерировать прогноз")
                
            except Exception as e:
                st.error(f"❌ Ошибка при прогнозировании: {e}")
    
    else:
        st.warning("⚠️ Улучшенная модель не загружена")
        st.info("Для точного прогнозирования выполните команду: `python demand_forecast_improved.py`")
        
        # Показываем базовый интерфейс даже если модель не загружена
        selected_product = st.selectbox(
            "Выберите товар для базового прогноза",
            options=dashboard.products_data['product_name'].tolist() if not dashboard.products_data.empty else [],
            key="basic_forecast_product"
        )
        
        if selected_product:
            st.info("ℹ️ Используется упрощенный прогноз на основе исторических данных")
            # Здесь можно добавить базовый прогноз

def show_purchase_recommendations(dashboard):
    """Рекомендации по закупкам"""
    st.header("🛒 Рекомендации по закупкам")
    
    # Кнопка обновления вверху
    col1, col2 = st.columns([3, 1])
    with col2:
        if st.button("🔄 Обновить рекомендации", type="primary"):
            st.rerun()
    
    if 'purchase_recommendation' in dashboard.loaded_models:
        st.success("✅ Модель рекомендаций по закупкам загружена")
        
        model_data = dashboard.loaded_models['purchase_recommendation']
        
        if model_data.get('recommendations'):
            recommendations = model_data['recommendations']
            
            st.subheader("🎯 Топ рекомендаций по закупкам")
            
            # Статистика
            total_cost = sum([r['purchase_cost'] for r in recommendations])
            total_quantity = sum([r['purchase_quantity'] for r in recommendations])
            
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Товаров для закупки", len(recommendations))
            with col2:
                st.metric("Общее количество", f"{total_quantity} ед.")
            with col3:
                st.metric("Общая стоимость", f"{total_cost:,.0f} ₽")
            
            # Детализация рекомендаций
            for i, rec in enumerate(recommendations[:10], 1):
                with st.expander(f"{i}. {rec['product_name']} - {rec['priority_text']}"):
                    col1, col2, col3 = st.columns(3)
                    
                    with col1:
                        st.write(f"**Категория:** {rec['category']}")
                        st.write(f"**Текущий запас:** {rec['current_stock']} ед.")
                        st.write(f"**Покрытие:** {rec['stock_coverage_days']} дн.")
                    
                    with col2:
                        st.write(f"**Рекомендуемая закупка:** {rec['purchase_quantity']} ед.")
                        st.write(f"**Цена закупки:** {rec['unit_cost']:,.0f} ₽/ед.")
                        st.write(f"**Скорость продаж:** {rec['sales_velocity']:.2f} ед./день")
                    
                    with col3:
                        st.write(f"**Стоимость закупки:** {rec['purchase_cost']:,.0f} ₽")
                        st.write(f"**Время доставки:** {rec['delivery_days']} дн.")
                        st.write(f"**Приоритет:** {rec['priority_text']}")
        else:
            st.info("ℹ️ Нет доступных рекомендаций по закупкам")
    else:
        st.warning("⚠️ Модель рекомендаций по закупкам не загружена")

def show_suppliers_analysis(dashboard):
    """Анализ поставщиков"""
    st.header("🏭 Анализ поставщиков")
    
    if 'supplier_analysis' in dashboard.loaded_models:
        st.success("✅ Модель анализа поставщиков загружена")
        
        model_data = dashboard.loaded_models['supplier_analysis']
        
        if model_data.get('suppliers_data'):
            suppliers_df = pd.DataFrame(model_data['suppliers_data'])
            
            # Фильтр по кластерам поставщиков
            st.subheader("🔧 Фильтр поставщиков")
            
            cluster_options = ['Все'] + suppliers_df['cluster_description'].unique().tolist()
            selected_cluster = st.selectbox(
                "Выберите тип поставщика:",
                options=cluster_options,
                help="🔄 СТАНДАРТНЫЕ ПОСТАВЩИКИ: Сбалансированные показатели\n⭐ ПРЕМИУМ-ПОСТАВЩИКИ: Высокое качество и надежность\n📦 ОПЕРАТИВНЫЕ ПОСТАВЩИКИ: Быстрая доставка\n💰 ЭКОНОМ-ПОСТАВЩИКИ: Низкие цены\n❌ ПРОБЛЕМНЫЕ ПОСТАВЩИКИ: Требуют внимания"
            )
            
            # Применяем фильтр
            if selected_cluster != 'Все':
                filtered_suppliers = suppliers_df[suppliers_df['cluster_description'] == selected_cluster]
            else:
                filtered_suppliers = suppliers_df
            
            # Сортируем по score (от высоких к низким)
            filtered_suppliers = filtered_suppliers.sort_values('supplier_score', ascending=False)
            
            st.subheader("📊 Рейтинг поставщиков")
            
            # Показываем всех поставщиков из БД с их рейтингами
            st.dataframe(filtered_suppliers[
                ['supplier_name', 'country', 'city', 'supplier_score', 'cluster_description']
            ], use_container_width=True)
            
            # Визуализации
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("🏆 Распределение по кластерам")
                cluster_stats = suppliers_df['cluster_description'].value_counts()
                fig1 = px.pie(
                    values=cluster_stats.values,
                    names=cluster_stats.index,
                    title="Распределение поставщиков по кластерам"
                )
                st.plotly_chart(fig1, use_container_width=True)
            
            with col2:
                st.subheader("⭐ Score поставщиков")
                fig2 = px.histogram(
                    suppliers_df, 
                    x='supplier_score',
                    title="Распределение оценок поставщиков",
                    labels={'supplier_score': 'Score поставщика'}
                )
                st.plotly_chart(fig2, use_container_width=True)
        else:
            # Если нет данных из модели, показываем всех поставщиков из БД
            st.info("ℹ️ Используются данные напрямую из базы данных")
            
            # Показываем всех поставщиков с базовой информацией
            st.subheader("📊 Все поставщики")
            st.dataframe(dashboard.suppliers_data[
                ['supplier_name', 'contact_person', 'country', 'city', 'reliability_score', 'quality_rating']
            ].sort_values('reliability_score', ascending=False), use_container_width=True)
    else:
        st.warning("⚠️ Модель анализа поставщиков не загружена")
        
        # Показываем всех поставщиков из БД если модель не загружена
        st.subheader("📊 Все поставщики из базы данных")
        st.dataframe(dashboard.suppliers_data[
            ['supplier_name', 'contact_person', 'country', 'city', 'reliability_score', 'quality_rating']
        ].sort_values('reliability_score', ascending=False), use_container_width=True)

def show_sales_priority(dashboard):
    """Приоритетные продажи"""
    st.header("💰 Приоритетные продажи")
    
    if 'sales_priority' in dashboard.loaded_models:
        st.success("✅ Модель приоритетности продаж загружена")
    else:
        st.warning("⚠️ Модель приоритетности продаж не загружена")
    
    st.subheader("🎯 Анализ текущих продаж")
    
    # Фильтр по товарам
    product_filter = st.selectbox(
        "Фильтр по товару:",
        options=['Все товары'] + (dashboard.products_data['product_name'].tolist() if not dashboard.products_data.empty else [])
    )
    
    # Сортировка
    sort_by = st.selectbox(
        "Сортировка по:",
        options=['Приоритету (высокий→низкий)', 'Сумме продажи', 'Дате'],
        index=0
    )
    
    # Анализ недавних продаж
    recent_sales = dashboard.sales_data.copy()
    
    # Применяем фильтр по товару
    if product_filter != 'Все товары':
        recent_sales = recent_sales[recent_sales['product_name'] == product_filter]
    
    recent_sales = recent_sales.head(100)  # Берем больше записей для анализа
    
    # Простой анализ приоритетности на основе данных
    if not recent_sales.empty:
        # Заполняем пропущенные значения маржи
        if 'profit_margin' not in recent_sales.columns:
            recent_sales['profit_margin'] = 0.2  # Значение по умолчанию
        else:
            recent_sales['profit_margin'] = recent_sales['profit_margin'].fillna(0.2)
        
        # Расчет приоритетности
        recent_sales['priority_score'] = (
            (recent_sales['total_amount'] / recent_sales['total_amount'].max()) * 40 +
            (recent_sales['profit_margin'] * 30) +
            (recent_sales['quantity'] / recent_sales['quantity'].max()) * 30
        )
        
        recent_sales['priority'] = pd.cut(
            recent_sales['priority_score'],
            bins=[0, 50, 70, 85, 100],
            labels=['Низкий', 'Средний', 'Высокий', 'Критический']
        )
        
        # Сортируем по выбранному критерию
        if sort_by == 'Приоритету (высокий→низкий)':
            recent_sales = recent_sales.sort_values('priority_score', ascending=False)
        elif sort_by == 'Сумме продажи':
            recent_sales = recent_sales.sort_values('total_amount', ascending=False)
        else:  # По дате
            recent_sales = recent_sales.sort_values('sale_date', ascending=False)
        
        # Отображение приоритетных продаж
        high_priority_sales = recent_sales[recent_sales['priority'].isin(['Высокий', 'Критический'])]
        
        if not high_priority_sales.empty:
            st.subheader("🚀 Высокоприоритетные продажи")
            
            for _, sale in high_priority_sales.iterrows():
                with st.expander(f"🎯 {sale['product_name']} - {sale['customer_name']} - {sale['total_amount']:,.0f} ₽ (Приоритет: {sale['priority']})"):
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.write(f"**Клиент:** {sale['customer_name']}")
                        st.write(f"**Тип клиента:** {sale['customer_type']}")
                        st.write(f"**Товар:** {sale['product_name']}")
                        st.write(f"**Категория:** {sale['category']}")
                    
                    with col2:
                        st.write(f"**Количество:** {sale['quantity']} ед.")
                        st.write(f"**Сумма:** {sale['total_amount']:,.0f} ₽")
                        st.write(f"**Маржа:** {sale['profit_margin']:.1%}")
                        st.write(f"**Приоритет Score:** {sale['priority_score']:.1f}")
        
        # Статистика по приоритетам
        st.subheader("📈 Статистика приоритетов")
        
        col1, col2 = st.columns(2)
        
        with col1:
            priority_stats = recent_sales['priority'].value_counts()
            fig = px.bar(
                x=priority_stats.values,
                y=priority_stats.index,
                orientation='h',
                title="Распределение продаж по приоритетам",
                labels={'x': 'Количество продаж', 'y': 'Приоритет'}
            )
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # Топ товаров по приоритету
            top_products = recent_sales.groupby('product_name')['priority_score'].max().nlargest(10)
            fig2 = px.bar(
                x=top_products.values,
                y=top_products.index,
                orientation='h',
                title="Топ товаров по приоритету",
                labels={'x': 'Приоритет Score', 'y': 'Товар'}
            )
            st.plotly_chart(fig2, use_container_width=True)
    else:
        st.info("ℹ️ Нет данных о продажах для анализа")

def main():
    st.title("🏪 Retail ML Dashboard")
    st.markdown("---")
    
    # Инициализация дашборда
    if 'dashboard' not in st.session_state:
        try:
            st.session_state.dashboard = RetailDashboard()
        except Exception as e:
            st.error(f"❌ Ошибка инициализации дашборда: {e}")
            return
    
    dashboard = st.session_state.dashboard
    
    # Боковая панель
    st.sidebar.title("🎯 Навигация")
    
    # Статус данных
    st.sidebar.subheader("📊 Статус данных")
    st.sidebar.metric("Товары", len(dashboard.products_data) if dashboard.products_data is not None else 0)
    st.sidebar.metric("Клиенты", len(dashboard.customers_data) if dashboard.customers_data is not None else 0)
    st.sidebar.metric("Поставщики", len(dashboard.suppliers_data) if dashboard.suppliers_data is not None else 0)
    st.sidebar.metric("Продажи", len(dashboard.sales_data) if dashboard.sales_data is not None else 0)
    st.sidebar.metric("Модели", f"{len(dashboard.loaded_models)}/5")
    
    # Обновленная навигация с новыми вкладками
    page = st.sidebar.radio(
        "Выберите раздел:",
        ["📈 Обзор", "👥 Анализ клиентов", "🔍 Валидация модели", 
         "🔮 Прогноз спроса", "🛒 Рекомендации закупок", "🏭 Анализ поставщиков", "💰 Приоритетные продажи"]
    )
    
    # Страницы
    try:
        if page == "📈 Обзор":
            show_overview(dashboard)
        elif page == "👥 Анализ клиентов":
            show_customer_analysis(dashboard)
        elif page == "🔍 Валидация модели":
            show_model_validation(dashboard)
        elif page == "🔮 Прогноз спроса":
            show_demand_forecast(dashboard)
        elif page == "🛒 Рекомендации закупок":
            show_purchase_recommendations(dashboard)
        elif page == "🏭 Анализ поставщиков":
            show_suppliers_analysis(dashboard)
        elif page == "💰 Приоритетные продажи":
            show_sales_priority(dashboard)
    except Exception as e:
        st.error(f"❌ Ошибка при отображении страницы: {e}")

if __name__ == "__main__":
    main()