import os
import streamlit as st
import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler, LabelEncoder

# Cek keberadaan file model dan data
if not os.path.exists('best_model.pkl'):
    st.error("File model 'best_model.pkl' tidak ditemukan. Pastikan file sudah ada di folder aplikasi.")
    st.stop()

if not os.path.exists('onlinefoods.csv'):
    st.error("File data 'onlinefoods.csv' tidak ditemukan. Pastikan file sudah ada di folder aplikasi.")
    st.stop()

# Memuat model terbaik
model = joblib.load('best_model.pkl')

# Memuat dataset asli untuk referensi encoding & scaling
data = pd.read_csv('onlinefoods.csv')

# Daftar kolom yang digunakan saat pelatihan
required_columns = [
    'Age', 'Gender', 'Marital Status', 'Occupation',
    'Monthly Income', 'Educational Qualifications',
    'Family size', 'latitude', 'longitude', 'Pin code'
]

# Filter kolom sesuai pelatihan
data = data[required_columns]

label_encoders = {}
for column in data.select_dtypes(include=['object']).columns:
    le = LabelEncoder()
    data[column] = data[column].astype(str)
    le.fit(data[column])
    data[column] = le.transform(data[column])
    label_encoders[column] = le

scaler = StandardScaler()
numeric_features = ['Age', 'Family size', 'latitude', 'longitude', 'Pin code']
data[numeric_features] = scaler.fit_transform(data[numeric_features])

def preprocess_input(user_input):
    processed_input = {col: [user_input.get(col, '')] for col in required_columns}
    
    # Encoding label
    for column in label_encoders:
        if column in processed_input:
            input_value = str(processed_input[column][0])
            if input_value in label_encoders[column].classes_:
                processed_input[column] = label_encoders[column].transform([input_value])
            else:
                processed_input[column] = [-1]  # nilai default jika tidak dikenal
    
    # DataFrame
    processed_input = pd.DataFrame(processed_input)
    
    # Scaling numeric
    processed_input[numeric_features] = scaler.transform(processed_input[numeric_features])
    return processed_input

st.title("Analisis Keberadaan Data Pelanggan")

st.markdown("<h3>Masukkan Data Pelanggan</h3>", unsafe_allow_html=True)

# Input form
age = st.number_input('Umur', min_value=18, max_value=100)
gender = st.selectbox('Jenis Kelamin', label_encoders['Gender'].classes_)
marital_status = st.selectbox('Status Pernikahan', label_encoders['Marital Status'].classes_)
occupation = st.selectbox('Pekerjaan', label_encoders['Occupation'].classes_)
monthly_income = st.selectbox('Pendapatan Bulanan', label_encoders['Monthly Income'].classes_)
educational_qualifications = st.selectbox('Tingkat Pendidikan', label_encoders['Educational Qualifications'].classes_)
family_size = st.number_input('Jumlah Anggota Keluarga', min_value=1, max_value=20)
latitude = st.number_input('Latitude', format="%f")
longitude = st.number_input('Longitude', format="%f")
pin_code = st.number_input('Kode Pos', min_value=100000, max_value=999999)

# Kumpulkan input
user_input = {
    'Age': age,
    'Gender': gender,
    'Marital Status': marital_status,
    'Occupation': occupation,
    'Monthly Income': monthly_income,
    'Educational Qualifications': educational_qualifications,
    'Family size': family_size,
    'latitude': latitude,
    'longitude': longitude,
    'Pin code': pin_code
}

# Tombol prediksi
if st.button('Telusuri'):
    try:
        user_input_processed = preprocess_input(user_input)
        prediction = model.predict(user_input_processed)
        st.success(f'Hasil Prediksi: {prediction[0]}')
    except ValueError as e:
        st.error(f"Error dalam prediksi: {e}")

# Keterangan
st.markdown("""
**Keterangan:**
- `0` : Tidak ada data pembeli dengan kriteria tersebut dalam dataset  
- `1` : Terdapat data pembeli dengan kriteria tersebut dalam dataset
""")
