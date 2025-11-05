# database.py

import pandas as pd
import numpy as np
from sqlalchemy import create_engine, text
from datetime import datetime, timedelta
import random

class RealisticDatabase:
    def __init__(self, db_url='postgresql://postgres:62gerofa@localhost:5432/retail_db'):
        self.engine = create_engine(db_url)
    
    def drop_all_tables(self):
        """Удаление всех таблиц в правильном порядке (с учетом зависимостей)"""
        tables = [
            'logistics', 'stock_levels', 'sales', 'purchases', 
            'customers', 'products', 'suppliers'
        ]
        
        with self.engine.connect() as conn:
            # Отключаем проверку внешних ключей для безопасного удаления
            conn.execute(text('SET session_replication_role = replica;'))
            
            for table in tables:
                try:
                    conn.execute(text(f'DROP TABLE IF EXISTS {table} CASCADE;'))
                    print(f"✅ Таблица {table} удалена")
                except Exception as e:
                    print(f"⚠️ Не удалось удалить таблицу {table}: {e}")
            
            # Включаем проверку внешних ключей обратно
            conn.execute(text('SET session_replication_role = origin;'))
            conn.commit()
    
    def create_tables(self):
        """Создание таблиц с улучшенной структурой"""
        commands = [
            # Таблица товаров
            """
            CREATE TABLE IF NOT EXISTS products (
                product_id SERIAL PRIMARY KEY,
                product_name VARCHAR(255) NOT NULL,
                category VARCHAR(100) NOT NULL,
                subcategory VARCHAR(100),
                brand VARCHAR(100),
                purchase_price DECIMAL(10,2),
                recommended_price DECIMAL(10,2),
                weight_kg DECIMAL(8,3),
                volume_m3 DECIMAL(8,4),
                is_fragile BOOLEAN,
                min_stock_level INTEGER,
                max_stock_level INTEGER,
                created_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """,
            
            # Таблица поставщиков
            """
            CREATE TABLE IF NOT EXISTS suppliers (
                supplier_id SERIAL PRIMARY KEY,
                supplier_name VARCHAR(255) NOT NULL,
                contact_person VARCHAR(255),
                email VARCHAR(255),
                phone VARCHAR(50),
                country VARCHAR(100),
                city VARCHAR(100),
                reliability_score DECIMAL(3,2),
                avg_delivery_days INTEGER,
                quality_rating DECIMAL(3,2),
                payment_terms VARCHAR(100),
                created_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """,
            
            # Таблица клиентов
            """
            CREATE TABLE IF NOT EXISTS customers (
                customer_id SERIAL PRIMARY KEY,
                customer_name VARCHAR(255) NOT NULL,
                customer_type VARCHAR(50),
                industry VARCHAR(100),
                country VARCHAR(100),
                region VARCHAR(100),
                city VARCHAR(100),
                contact_person VARCHAR(255),
                email VARCHAR(255),
                phone VARCHAR(50),
                total_orders INTEGER DEFAULT 0,
                total_spent DECIMAL(12,2) DEFAULT 0,
                avg_order_value DECIMAL(10,2) DEFAULT 0,
                last_order_date TIMESTAMP,
                customer_segment VARCHAR(50),
                created_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """,
            
            # Таблица закупок
            """
            CREATE TABLE IF NOT EXISTS purchases (
                purchase_id SERIAL PRIMARY KEY,
                supplier_id INTEGER REFERENCES suppliers(supplier_id),
                product_id INTEGER REFERENCES products(product_id),
                quantity INTEGER NOT NULL,
                unit_cost DECIMAL(10,2) NOT NULL,
                total_cost DECIMAL(12,2) NOT NULL,
                order_date TIMESTAMP,
                delivery_date TIMESTAMP,
                delivery_days INTEGER,
                status VARCHAR(50),
                created_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """,
            
            # Таблица продаж
            """
            CREATE TABLE IF NOT EXISTS sales (
                sale_id SERIAL PRIMARY KEY,
                customer_id INTEGER REFERENCES customers(customer_id),
                product_id INTEGER REFERENCES products(product_id),
                quantity INTEGER NOT NULL,
                unit_price DECIMAL(10,2) NOT NULL,
                total_amount DECIMAL(12,2) NOT NULL,
                profit_margin DECIMAL(5,4),
                sale_date TIMESTAMP,
                country VARCHAR(100),
                region VARCHAR(100),
                city VARCHAR(100),
                status VARCHAR(50),
                created_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """,
            
            # Таблица складских запасов
            """
            CREATE TABLE IF NOT EXISTS stock_levels (
                stock_id SERIAL PRIMARY KEY,
                product_id INTEGER REFERENCES products(product_id),
                quantity INTEGER NOT NULL,
                min_stock_level INTEGER,
                max_stock_level INTEGER,
                last_updated TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """,
            
            # Таблица логистики
            """
            CREATE TABLE IF NOT EXISTS logistics (
                route_id SERIAL PRIMARY KEY,
                from_city VARCHAR(100),
                to_city VARCHAR(100),
                distance_km INTEGER,
                base_cost_per_km DECIMAL(8,2),
                weight_factor DECIMAL(5,2),
                volume_factor DECIMAL(5,2),
                fragility_factor DECIMAL(5,2),
                season_factor DECIMAL(5,2),
                avg_delivery_days INTEGER
            )
            """
        ]
        
        with self.engine.connect() as conn:
            for command in commands:
                conn.execute(text(command))
            conn.commit()
        
        print("✅ Таблицы созданы успешно")
    
    def generate_realistic_products(self):
        """Генерация реалистичных товаров"""
        products_data = []
        
        # Электроника
        electronics = [
            # Смартфоны
            {'name': 'iPhone 15 Pro 256GB', 'category': 'Электроника', 'subcategory': 'Смартфоны', 'brand': 'Apple', 
             'purchase_price': 75000, 'recommended_price': 99990, 'weight': 0.187, 'volume': 0.001, 'fragile': True},
            {'name': 'Samsung Galaxy S24 Ultra', 'category': 'Электроника', 'subcategory': 'Смартфоны', 'brand': 'Samsung',
             'purchase_price': 65000, 'recommended_price': 89990, 'weight': 0.232, 'volume': 0.001, 'fragile': True},
            {'name': 'Xiaomi Redmi Note 13', 'category': 'Электроника', 'subcategory': 'Смартфоны', 'brand': 'Xiaomi',
             'purchase_price': 18000, 'recommended_price': 24990, 'weight': 0.185, 'volume': 0.001, 'fragile': True},
            
            # Ноутбуки
            {'name': 'MacBook Air M2 13"', 'category': 'Электроника', 'subcategory': 'Ноутбуки', 'brand': 'Apple',
             'purchase_price': 95000, 'recommended_price': 129990, 'weight': 1.24, 'volume': 0.005, 'fragile': True},
            {'name': 'ASUS VivoBook 15', 'category': 'Электроника', 'subcategory': 'Ноутбуки', 'brand': 'ASUS',
             'purchase_price': 45000, 'recommended_price': 59990, 'weight': 1.7, 'volume': 0.006, 'fragile': True},
            {'name': 'Lenovo IdeaPad 3', 'category': 'Электроника', 'subcategory': 'Ноутбуки', 'brand': 'Lenovo',
             'purchase_price': 35000, 'recommended_price': 45990, 'weight': 1.6, 'volume': 0.005, 'fragile': True},
            
            # Наушники
            {'name': 'AirPods Pro 2', 'category': 'Электроника', 'subcategory': 'Аксессуары', 'brand': 'Apple',
             'purchase_price': 15000, 'recommended_price': 24990, 'weight': 0.045, 'volume': 0.0002, 'fragile': True},
            {'name': 'Sony WH-1000XM5', 'category': 'Электроника', 'subcategory': 'Аксессуары', 'brand': 'Sony',
             'purchase_price': 22000, 'recommended_price': 34990, 'weight': 0.250, 'volume': 0.001, 'fragile': True},
        ]
        
        # Одежда
        clothing = [
            {'name': 'Футболка хлопковая мужская', 'category': 'Одежда', 'subcategory': 'Футболки', 'brand': 'BasicWear',
             'purchase_price': 400, 'recommended_price': 1490, 'weight': 0.2, 'volume': 0.001, 'fragile': False},
            {'name': 'Джинсы классические', 'category': 'Одежда', 'subcategory': 'Джинсы', 'brand': 'DenimPro',
             'purchase_price': 1200, 'recommended_price': 3490, 'weight': 0.6, 'volume': 0.003, 'fragile': False},
            {'name': 'Куртка зимняя', 'category': 'Одежда', 'subcategory': 'Верхняя одежда', 'brand': 'WinterStyle',
             'purchase_price': 2500, 'recommended_price': 5990, 'weight': 1.2, 'volume': 0.008, 'fragile': False},
            {'name': 'Кроссовки спортивные', 'category': 'Одежда', 'subcategory': 'Обувь', 'brand': 'RunFast',
             'purchase_price': 1800, 'recommended_price': 4490, 'weight': 0.8, 'volume': 0.005, 'fragile': False},
        ]
        
        # Книги и канцелярия
        books = [
            {'name': 'Книга "Искусство войны"', 'category': 'Книги', 'subcategory': 'Бизнес', 'brand': 'Профиздат',
             'purchase_price': 200, 'recommended_price': 590, 'weight': 0.4, 'volume': 0.001, 'fragile': False},
            {'name': 'Роман "Мастер и Маргарита"', 'category': 'Книги', 'subcategory': 'Художественная', 'brand': 'АСТ',
             'purchase_price': 250, 'recommended_price': 690, 'weight': 0.5, 'volume': 0.001, 'fragile': False},
            {'name': 'Набор карандашей 12 цветов', 'category': 'Канцелярия', 'subcategory': 'Рисование', 'brand': 'ArtLine',
             'purchase_price': 150, 'recommended_price': 390, 'weight': 0.1, 'volume': 0.0005, 'fragile': False},
            {'name': 'Ежедневник кожаный', 'category': 'Канцелярия', 'subcategory': 'Блокноты', 'brand': 'Moleskine',
             'purchase_price': 600, 'recommended_price': 1290, 'weight': 0.3, 'volume': 0.001, 'fragile': False},
        ]
        
        # Спорт товары
        sports = [
            {'name': 'Беговая дорожка электрическая', 'category': 'Спорт', 'subcategory': 'Кардио', 'brand': 'FitMaster',
             'purchase_price': 30000, 'recommended_price': 45990, 'weight': 35.0, 'volume': 0.3, 'fragile': True},
            {'name': 'Гантели наборные 20кг', 'category': 'Спорт', 'subcategory': 'Силовые', 'brand': 'IronGym',
             'purchase_price': 1500, 'recommended_price': 2990, 'weight': 20.0, 'volume': 0.02, 'fragile': False},
            {'name': 'Йога-мат Premium', 'category': 'Спорт', 'subcategory': 'Йога', 'brand': 'YogaPro',
             'purchase_price': 800, 'recommended_price': 1890, 'weight': 1.5, 'volume': 0.005, 'fragile': False},
            {'name': 'Спортивный костюм', 'category': 'Спорт', 'subcategory': 'Одежда', 'brand': 'SportStyle',
             'purchase_price': 1200, 'recommended_price': 2990, 'weight': 0.7, 'volume': 0.004, 'fragile': False},
        ]
        
        # Дом и сад
        home_garden = [
            {'name': 'Набор посуды 12 предметов', 'category': 'Дом', 'subcategory': 'Кухня', 'brand': 'HomeChef',
             'purchase_price': 2500, 'recommended_price': 4990, 'weight': 4.5, 'volume': 0.03, 'fragile': True},
            {'name': 'Лейка садовая 10л', 'category': 'Сад', 'subcategory': 'Инвентарь', 'brand': 'GardenPro',
             'purchase_price': 400, 'recommended_price': 890, 'weight': 0.8, 'volume': 0.01, 'fragile': False},
            {'name': 'Горшок для цветов керамический', 'category': 'Сад', 'subcategory': 'Цветоводство', 'brand': 'Flora',
             'purchase_price': 300, 'recommended_price': 690, 'weight': 1.2, 'volume': 0.004, 'fragile': True},
        ]
        
        all_products = electronics + clothing + books + sports + home_garden
        
        for product in all_products:
            products_data.append({
                'product_name': product['name'],
                'category': product['category'],
                'subcategory': product['subcategory'],
                'brand': product['brand'],
                'purchase_price': product['purchase_price'],
                'recommended_price': product['recommended_price'],
                'weight_kg': product['weight'],
                'volume_m3': product['volume'],
                'is_fragile': product['fragile'],
                'min_stock_level': random.randint(10, 50),
                'max_stock_level': random.randint(100, 300)
            })
        
        products_df = pd.DataFrame(products_data)
        products_df.to_sql('products', self.engine, if_exists='append', index=False)
        print(f"✅ Создано {len(products_df)} реалистичных товаров")
        
        return products_df
    
    def generate_realistic_suppliers(self):
        """Генерация реалистичных поставщиков"""
        suppliers_data = [
            # Электроника
            {'name': 'Apple Official Russia', 'contact': 'Иван Петров', 'email': 'supply@apple.ru', 'phone': '+7-495-123-4567',
             'country': 'Россия', 'city': 'Москва', 'reliability': 9.8, 'delivery_days': 7, 'quality': 9.9, 'payment_terms': '30 дней'},
            {'name': 'Samsung Distribution', 'contact': 'Мария Сидорова', 'email': 'orders@samsung.ru', 'phone': '+7-495-234-5678',
             'country': 'Россия', 'city': 'Москва', 'reliability': 9.5, 'delivery_days': 10, 'quality': 9.7, 'payment_terms': '45 дней'},
            {'name': 'Xiaomi Official Partner', 'contact': 'Алексей Козлов', 'email': 'supply@xiaomi-partner.ru', 'phone': '+7-495-345-6789',
             'country': 'Россия', 'city': 'Москва', 'reliability': 9.2, 'delivery_days': 14, 'quality': 9.3, 'payment_terms': '30 дней'},
            
            # Одежда
            {'name': 'BasicWear Manufacturing', 'contact': 'Ольга Новикова', 'email': 'production@basicwear.ru', 'phone': '+7-495-456-7890',
             'country': 'Россия', 'city': 'Иваново', 'reliability': 8.8, 'delivery_days': 5, 'quality': 8.5, 'payment_terms': '15 дней'},
            {'name': 'DenimPro Factory', 'contact': 'Сергей Волков', 'email': 'sales@denimpro.ru', 'phone': '+7-495-567-8901',
             'country': 'Россия', 'city': 'Москва', 'reliability': 9.0, 'delivery_days': 7, 'quality': 8.8, 'payment_terms': '30 дней'},
            
            # Книги
            {'name': 'Профиздат', 'contact': 'Татьяна Морозова', 'email': 'wholesale@profizdat.ru', 'phone': '+7-495-678-9012',
             'country': 'Россия', 'city': 'Москва', 'reliability': 9.1, 'delivery_days': 3, 'quality': 9.0, 'payment_terms': '60 дней'},
            {'name': 'Издательство АСТ', 'contact': 'Дмитрий Орлов', 'email': 'distribution@ast.ru', 'phone': '+7-495-789-0123',
             'country': 'Россия', 'city': 'Москва', 'reliability': 9.3, 'delivery_days': 4, 'quality': 9.2, 'payment_terms': '45 дней'},
            
            # Спорт товары
            {'name': 'FitMaster Russia', 'contact': 'Анна Соколова', 'email': 'orders@fitmaster.ru', 'phone': '+7-495-890-1234',
             'country': 'Россия', 'city': 'Санкт-Петербург', 'reliability': 8.9, 'delivery_days': 12, 'quality': 8.7, 'payment_terms': '30 дней'},
            {'name': 'IronGym Equipment', 'contact': 'Павел Лебедев', 'email': 'sales@irongym.ru', 'phone': '+7-495-901-2345',
             'country': 'Россия', 'city': 'Екатеринбург', 'reliability': 8.7, 'delivery_days': 10, 'quality': 8.9, 'payment_terms': '30 дней'},
            
            # Дом и сад
            {'name': 'HomeChef Kitchenware', 'contact': 'Елена Ковалева', 'email': 'supply@homechef.ru', 'phone': '+7-495-012-3456',
             'country': 'Россия', 'city': 'Казань', 'reliability': 8.6, 'delivery_days': 8, 'quality': 8.4, 'payment_terms': '30 дней'},
            {'name': 'GardenPro Tools', 'contact': 'Михаил Новиков', 'email': 'orders@gardenpro.ru', 'phone': '+7-495-123-4567',
             'country': 'Россия', 'city': 'Ростов-на-Дону', 'reliability': 8.5, 'delivery_days': 6, 'quality': 8.6, 'payment_terms': '20 дней'},
        ]
        
        suppliers_df = pd.DataFrame(suppliers_data)
        suppliers_df = suppliers_df.rename(columns={
            'name': 'supplier_name',
            'contact': 'contact_person',
            'reliability': 'reliability_score',
            'delivery_days': 'avg_delivery_days',
            'quality': 'quality_rating'
        })
        
        suppliers_df.to_sql('suppliers', self.engine, if_exists='append', index=False)
        print(f"✅ Создано {len(suppliers_df)} реалистичных поставщиков")
        
        return suppliers_df
    
    def generate_realistic_customers(self):
        """Генерация реалистичных клиентов"""
        customers_data = []
        
        # Корпоративные клиенты
        corporate_clients = [
            {'name': 'ООО "ТехноПрофи"', 'type': 'Корпоративный', 'industry': 'IT', 'country': 'Россия', 'region': 'Москва', 'city': 'Москва',
             'contact': 'Андрей Смирнов', 'email': 'purchases@technoprofi.ru', 'phone': '+7-495-111-2233', 'segment': 'VIP'},
            {'name': 'ООО "СтройГарант"', 'type': 'Корпоративный', 'industry': 'Строительство', 'country': 'Россия', 'region': 'Москва', 'city': 'Москва',
             'contact': 'Марина Иванова', 'email': 'procurement@stroygarant.ru', 'phone': '+7-495-222-3344', 'segment': 'Ключевой'},
            {'name': 'ООО "ТоргСервис"', 'type': 'Корпоративный', 'industry': 'Розничная торговля', 'country': 'Россия', 'region': 'Центр', 'city': 'Воронеж',
             'contact': 'Сергей Козлов', 'email': 'supplies@torgservice.ru', 'phone': '+7-473-333-4455', 'segment': 'Ключевой'},
            {'name': 'ООО "МедТехника"', 'type': 'Корпоративный', 'industry': 'Здравоохранение', 'country': 'Россия', 'region': 'Северо-Запад', 'city': 'Санкт-Петербург',
             'contact': 'Ольга Петрова', 'email': 'orders@medtech.ru', 'phone': '+7-812-444-5566', 'segment': 'VIP'},
        ]
        
        # Розничные сети
        retail_chains = [
            {'name': 'Сеть магазинов "Электроник"', 'type': 'Розничная сеть', 'industry': 'Розничная торговля', 'country': 'Россия', 'region': 'Сибирь', 'city': 'Новосибирск',
             'contact': 'Алексей Волков', 'email': 'purchasing@electronik.ru', 'phone': '+7-383-555-6677', 'segment': 'Ключевой'},
            {'name': 'ТЦ "МегаМаркет"', 'type': 'Розничная сеть', 'industry': 'Розничная торговля', 'country': 'Россия', 'region': 'Урал', 'city': 'Екатеринбург',
             'contact': 'Наталья Семенова', 'email': 'suppliers@megamarket.ru', 'phone': '+7-343-666-7788', 'segment': 'Ключевой'},
            {'name': 'Сеть "СпортМастер"', 'type': 'Розничная сеть', 'industry': 'Розничная торговля', 'country': 'Россия', 'region': 'Юг', 'city': 'Краснодар',
             'contact': 'Денис Федоров', 'email': 'procurement@sportmaster.ru', 'phone': '+7-861-777-8899', 'segment': 'VIP'},
        ]
        
        # Малый бизнес
        small_business = [
            {'name': 'ИП Иванов А.С.', 'type': 'Малый бизнес', 'industry': 'Розничная торговля', 'country': 'Россия', 'region': 'Москва', 'city': 'Москва',
             'contact': 'Александр Иванов', 'email': 'ip.ivanov@mail.ru', 'phone': '+7-495-888-9900', 'segment': 'Стандартный'},
            {'name': 'ИП Петрова М.К.', 'type': 'Малый бизнес', 'industry': 'Услуги', 'country': 'Россия', 'region': 'Центр', 'city': 'Нижний Новгород',
             'contact': 'Мария Петрова', 'email': 'petrova.business@gmail.com', 'phone': '+7-831-999-0011', 'segment': 'Стандартный'},
            {'name': 'ООО "СтартАп Технолоджи"', 'type': 'Малый бизнес', 'industry': 'IT', 'country': 'Россия', 'region': 'Северо-Запад', 'city': 'Санкт-Петербург',
             'contact': 'Артем Сидоров', 'email': 'ceo@startaptech.ru', 'phone': '+7-812-000-1122', 'segment': 'Перспективный'},
        ]
        
        # Образовательные учреждения
        education = [
            {'name': 'Университет "ТехноЛогик"', 'type': 'Образование', 'industry': 'Образование', 'country': 'Россия', 'region': 'Северо-Запад', 'city': 'Санкт-Петербург',
             'contact': 'Ирина Николаева', 'email': 'procurement@technologic.edu', 'phone': '+7-812-111-2233', 'segment': 'Госучреждение'},
            {'name': 'Колледж "БизнесАкадемия"', 'type': 'Образование', 'industry': 'Образование', 'country': 'Россия', 'region': 'Москва', 'city': 'Москва',
             'contact': 'Виктор Кузнецов', 'email': 'purchasing@businessacademy.ru', 'phone': '+7-495-222-3344', 'segment': 'Госучреждение'},
        ]
        
        # Международные клиенты
        international = [
            {'name': 'TechSolutions KZ', 'type': 'Корпоративный', 'industry': 'IT', 'country': 'Казахстан', 'region': 'Алматы', 'city': 'Алматы',
             'contact': 'Айдар Жумабаев', 'email': 'purchasing@techsolutions.kz', 'phone': '+7-727-333-4455', 'segment': 'Международный'},
            {'name': 'BaltTrade LT', 'type': 'Корпоративный', 'industry': 'Оптовая торговля', 'country': 'Литва', 'region': 'Вильнюс', 'city': 'Вильнюс',
             'contact': 'Darius Petrauskas', 'email': 'orders@balttrade.lt', 'phone': '+370-5-444-5566', 'segment': 'Международный'},
        ]
        
        all_customers = corporate_clients + retail_chains + small_business + education + international
        
        for customer in all_customers:
            customers_data.append({
                'customer_name': customer['name'],
                'customer_type': customer['type'],
                'industry': customer['industry'],
                'country': customer['country'],
                'region': customer['region'],
                'city': customer['city'],
                'contact_person': customer['contact'],
                'email': customer['email'],
                'phone': customer['phone'],
                'customer_segment': customer['segment'],
                'total_orders': random.randint(5, 200),
                'total_spent': random.randint(50000, 5000000),
                'avg_order_value': random.randint(5000, 50000),
                'last_order_date': datetime.now() - timedelta(days=random.randint(1, 90))
            })
        
        customers_df = pd.DataFrame(customers_data)
        customers_df.to_sql('customers', self.engine, if_exists='append', index=False)
        print(f"✅ Создано {len(customers_df)} реалистичных клиентов")
        
        return customers_df
    
    def generate_realistic_sales(self, products_df, customers_df, num_records=8000):
        """Генерация реалистичных данных о продажах до конца 2025 года"""
        sales_data = []
        
        # Расширяем диапазон дат до конца 2025 года
        start_date = datetime(2023, 1, 1)
        end_date = datetime(2025, 12, 31)
        
        for _ in range(num_records):
            product = products_df.sample(1).iloc[0]
            customer = customers_df.sample(1).iloc[0]
            
            # Реалистичная цена продажи (наценка 20-50%)
            markup = random.uniform(1.2, 1.5)
            unit_price = round(product['purchase_price'] * markup, -2)
            
            quantity = random.randint(1, 20)
            if customer['customer_type'] == 'Корпоративный':
                quantity = random.randint(10, 100)
            elif customer['customer_type'] == 'Розничная сеть':
                quantity = random.randint(50, 200)
            
            total_amount = unit_price * quantity
            profit_margin = (unit_price - product['purchase_price']) / unit_price
            
            # Генерация даты в расширенном диапазоне
            sale_date = start_date + timedelta(
                days=random.randint(0, (end_date - start_date).days),
                hours=random.randint(9, 18)
            )
            
            sales_data.append({
                'customer_id': customer.name + 1,
                'product_id': product.name + 1,
                'quantity': quantity,
                'unit_price': unit_price,
                'total_amount': total_amount,
                'profit_margin': profit_margin,
                'sale_date': sale_date,
                'country': customer['country'],
                'region': customer['region'],
                'city': customer['city'],
                'status': 'completed'
            })
        
        sales_df = pd.DataFrame(sales_data)
        sales_df.to_sql('sales', self.engine, if_exists='append', index=False)
        print(f"✅ Создано {len(sales_df)} записей о продажах (2023-2025)")
        
        return sales_df
    
    def generate_realistic_purchases(self, products_df, suppliers_df, num_records=1000):
        """Генерация реалистичных данных о закупках"""
        purchases_data = []
        
        start_date = datetime(2022, 6, 1)
        end_date = datetime(2024, 1, 1)
        
        for _ in range(num_records):
            product = products_df.sample(1).iloc[0]
            supplier = suppliers_df.sample(1).iloc[0]
            
            # Цена закупки может немного отличаться от стандартной
            price_variation = random.uniform(0.9, 1.1)
            unit_cost = round(product['purchase_price'] * price_variation, 2)
            
            quantity = random.randint(50, 500)
            total_cost = unit_cost * quantity
            
            order_date = start_date + timedelta(
                days=random.randint(0, (end_date - start_date).days)
            )
            
            # Преобразуем numpy.int64 в обычный int
            delivery_days = int(supplier['avg_delivery_days']) + random.randint(-2, 2)
            delivery_date = order_date + timedelta(days=delivery_days)
            
            purchases_data.append({
                'supplier_id': supplier.name + 1,
                'product_id': product.name + 1,
                'quantity': quantity,
                'unit_cost': unit_cost,
                'total_cost': total_cost,
                'order_date': order_date,
                'delivery_date': delivery_date,
                'delivery_days': delivery_days,
                'status': 'delivered'
            })
        
        purchases_df = pd.DataFrame(purchases_data)
        purchases_df.to_sql('purchases', self.engine, if_exists='append', index=False)
        print(f"✅ Создано {len(purchases_df)} записей о закупках")
        
        return purchases_df
    
    def generate_stock_levels(self, products_df):
        """Генерация данных о складских запасах"""
        stock_data = []
        
        for idx, product in products_df.iterrows():
            current_stock = random.randint(
                product['min_stock_level'], 
                product['max_stock_level']
            )
            
            stock_data.append({
                'product_id': idx + 1,
                'quantity': current_stock,
                'min_stock_level': product['min_stock_level'],
                'max_stock_level': product['max_stock_level']
            })
        
        stock_df = pd.DataFrame(stock_data)
        stock_df.to_sql('stock_levels', self.engine, if_exists='append', index=False)
        print(f"✅ Созданы данные о складских запасах для {len(stock_df)} товаров")
        
        return stock_df
    
    def generate_logistics_data(self):
        """Генерация данных о логистике"""
        cities = ['Москва', 'Санкт-Петербург', 'Новосибирск', 'Екатеринбург', 'Казань', 
                 'Нижний Новгород', 'Краснодар', 'Воронеж', 'Алматы', 'Вильнюс']
        
        logistics_data = []
        
        for from_city in cities:
            for to_city in cities:
                if from_city != to_city:
                    # Реалистичные расстояния между городами
                    distances = {
                        ('Москва', 'Санкт-Петербург'): 710,
                        ('Москва', 'Новосибирск'): 2810,
                        ('Москва', 'Екатеринбург'): 1420,
                        ('Москва', 'Алматы'): 3250,
                        ('Санкт-Петербург', 'Москва'): 710,
                        ('Санкт-Петербург', 'Вильнюс'): 790,
                    }
                    
                    distance = distances.get((from_city, to_city), random.randint(500, 3500))
                    
                    logistics_data.append({
                        'from_city': from_city,
                        'to_city': to_city,
                        'distance_km': distance,
                        'base_cost_per_km': round(random.uniform(1.0, 2.5), 2),
                        'weight_factor': round(random.uniform(0.8, 1.5), 2),
                        'volume_factor': round(random.uniform(0.7, 1.3), 2),
                        'fragility_factor': round(random.uniform(1.2, 2.0), 2),
                        'season_factor': round(random.uniform(0.9, 1.4), 2),
                        'avg_delivery_days': max(2, distance // 500 + random.randint(-1, 2))
                    })
        
        logistics_df = pd.DataFrame(logistics_data)
        logistics_df.to_sql('logistics', self.engine, if_exists='append', index=False)
        print(f"✅ Создано {len(logistics_df)} маршрутов логистики")
        
        return logistics_df
    
    def populate_database(self):
        """Полное заполнение базы данных реалистичными данными"""
        print("🚀 Начинаем генерацию реалистичных данных...")
        
        # Сначала удаляем все таблицы
        self.drop_all_tables()
        
        # Затем создаем заново
        self.create_tables()
        products_df = self.generate_realistic_products()
        suppliers_df = self.generate_realistic_suppliers()
        customers_df = self.generate_realistic_customers()
        sales_df = self.generate_realistic_sales(products_df, customers_df)
        purchases_df = self.generate_realistic_purchases(products_df, suppliers_df)
        stock_df = self.generate_stock_levels(products_df)
        logistics_df = self.generate_logistics_data()
        
        print("🎉 База данных успешно заполнена реалистичными данными!")
        
        return {
            'products': products_df,
            'suppliers': suppliers_df,
            'customers': customers_df,
            'sales': sales_df,
            'purchases': purchases_df,
            'stock': stock_df,
            'logistics': logistics_df
        }

def main():
    """Основная функция для заполнения базы данных"""
    db = RealisticDatabase()
    db.populate_database()

if __name__ == "__main__":
    main()