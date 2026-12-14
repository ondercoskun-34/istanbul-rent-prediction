import streamlit as st  # Web uygulaması
import pandas as pd  # Veri işlemleri
import joblib  # Kaydedilen modeli yükleme

model = joblib.load('xgb_model.pkl')  # XGBoost modeli
sc = joblib.load('scaler.pkl')  # Ölçeklendirici
columns = joblib.load('columns.pkl')  # Model sütunları

st.title('🏠 İstanbul Kira Tahmin Uygulaması')
st.write('Konut özelliklerini girerek aylık kira fiyatını tahmin edin.')

df = pd.read_csv('options.csv')  # Seçenekleri oku

district = st.selectbox('İlçe', sorted(df['District'].unique()))

neighborhood = st.selectbox('Mahalle', sorted(df[df['District'] == district]['Neighborhood'].unique()))

rooms = st.selectbox('Oda Sayısı', sorted(df['Rooms'].unique()))

area = st.number_input('Metrekare', min_value=10, value=50)

floor = st.selectbox('Kat', sorted(df['Floor'].unique()))

if st.button('Kira Tahmin Et'):
    nd = pd.DataFrame({'District':[district],
                       'Neighborhood':[' ' + neighborhood.strip()],
                       'Rooms':[rooms],
                       'Area':[area],
                       'Floor':[floor]})  # Yeni konut bilgileri

    nd = pd.get_dummies(nd, dtype=int)  # Kategorik dönüşüm
    nd = nd.reindex(columns=columns, fill_value=0)  # Sütunları eşitle
    yd = sc.transform(nd)  # Ölçeklendir
    pred = model.predict(yd)  # Kira tahmini

    st.metric('Tahmini Aylık Kira', f'{pred[0]:,.2f} TL')
    st.caption('Tahmini fiyat, gerçek kiralama bedelinden farklı olabilir.')

st.sidebar.header('Model Bilgileri')
st.sidebar.write('Model: XGBoost')
st.sidebar.metric('Veri Sayısı', '6.518')
st.sidebar.metric('R² Skoru', '0.7620')
st.sidebar.metric('RMSE', '22.072,33 TL')
st.sidebar.caption('Tahminler kiralık konut ilanlarına dayanmaktadır.')