import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import os

# ==============================================================================
# 1. KONFIGURASI HALAMAN & THEME
# ==============================================================================
st.set_page_config(
    page_title="AI Pengolah Sampah Rumah Tangga",
    page_icon="♻️",
    layout="centered"
)

# Title Aplikasi
st.title("♻️ Sistem Klasifikasi Sampah Rumah Tangga Digital")
st.write("Unggah foto atau ambil gambar menggunakan kamera untuk mengidentifikasi jenis sampah secara instan menggunakan Deep Learning.")

# ==============================================================================
# 2. MEMUAT MODEL & DAFTAR KELAS (CACHED)
# ==============================================================================
@st.cache_resource
def load_my_model():
    # Pastikan file model berada di folder yang sama dengan app.py
    model_path = "model_klasifikasi_sampah_terbaik.keras"
    if os.path.exists(model_path):
        return tf.keras.models.load_model(model_path)
    else:
        st.error(f"File model '{model_path}' tidak ditemukan! Pastikan file sudah dipindahkan ke folder project.")
        return None

model = load_my_model()

# Daftar 50 Kelas Sampah Rumah Tangga (Pastikan urutannya alfabetis sesuai dataset)
CLASS_NAMES = [
    'Styrofoam', 'ampas_kopi_teh', 'baterai_bekas', 'botol_kaca_bening',
    'botol_kaca_berwarna', 'botol_pembersih_lantai', 'botol_plastik_bening',
    'botol_plastik_berwarna', 'botol_shampoo_sabun', 'botol_skincare_handbody',
    'cangkang_telur', 'daun_kering_ranting', 'duri_kepala_ikan', 'gelas_plastik_bening',
    'gelas_plastik_minuman', 'jeriken_plastik', 'kain_perca_baju', 'kaleng_cat_kimia',
    'kaleng_minuman_alumunium', 'kaleng_susu', 'kantong_plastik_hitam',
    'kantong_plastik_warna', 'kardus_cokelat', 'karton_telur', 'kemasan_minuman_sachet',
    'kemasan_minyak_goreng', 'kemasan_sachet_detergen', 'kemasan_snack',
    'kemasan_tetra_pak', 'kertas_hvs_dokumen', 'koran_bekas', 'kulit_jeruk',
    'kulit_mangga', 'kulit_pisang', 'lampu_bohlam_led', 'logam_rusak',
    'masker_medis', 'paper_bag', 'pecahan_kaca', 'puntung_rokok', 'sedotan_plastik',
    'sikat_gigi_bekas', 'sisa_nasi', 'sisa_sayuran', 'spons_pencuci_piring',
    'struk_belanja', 'tulang_ayam', 'tutup_botol_logam', 'wadah_kosmetik',
    'wadah_plastik_rusak'
]

# ==============================================================================
# 3. FUNGSI PRE-PROCESSING & PREDIKSI
# ==============================================================================
def predict_waste(image_data, model_target):
    # Resize gambar sesuai input EfficientNetB0 (224x224)
    img = image_data.resize((224, 224))
    img_array = tf.keras.preprocessing.image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0) # Tambah dimensi batch (1, 224, 224, 3)
    
    # Jalankan prediksi
    predictions = model_target.predict(img_array)
    highest_index = np.argmax(predictions[0])
    confidence = predictions[0][highest_index] * 100
    
    return CLASS_NAMES[highest_index], confidence

# ==============================================================================
# 4. INTERFACE PENGGUNA (UI)
# ==============================================================================
if model is not None:
    # Membuat tab untuk pilihan input data
    tab1, tab2 = st.tabs(["📤 Unggah File Gambar", "📷 Gunakan Kamera (Live)"])
    
    image_to_process = None

    with tab1:
        uploaded_file = st.file_uploader("Pilih gambar sampah...", type=["jpg", "jpeg", "png"])
        if uploaded_file is not None:
            image_to_process = Image.open(uploaded_file)
            st.image(image_to_process, caption="Gambar yang Diunggah", use_container_width=True)

    with tab2:
        camera_file = st.camera_input("Arahkan sampah ke kamera webcam")
        if camera_file is not None:
            image_to_process = Image.open(camera_file)

    # Eksekusi Tombol Analisis jika gambar tersedia
    if image_to_process is not None:
        st.write("---")
        if st.button("🚀 Jalankan Analisis Klasifikasi AI"):
            with st.spinner("AI sedang mendeteksi karakteristik gambar..."):
                label_hasil, skor_kepercayaan = predict_waste(image_to_process, model)
                
                # Tampilkan Output Hasil dengan Desain Kartu Keren
                st.success("### Analisis Selesai!")
                
                col1, col2 = st.columns(2)
                with col1:
                    st.metric(label="Jenis Sampah Terdeteksi", value=label_hasil.replace('_', ' ').title())
                with col2:
                    st.metric(label="Tingkat Keyakinan (Confidence)", value=f"{skor_kepercayaan:.2f}%")
                
                # Edukasi Tambahan Singkat Berdasarkan Label
                st.write("**Rekomendasi Penanganan:**")
                if "plastik" in label_hasil or "kaleng" in label_hasil or "botol" in label_hasil:
                    st.info("💡 Masuk kategori Sampah Anorganik (Dapat Didaur Ulang). Pastikan dalam keadaan bersih dan kering sebelum disalurkan ke bank sampah.")
                elif "kulit" in label_hasil or "sisa" in label_hasil or "daun" in label_hasil:
                    st.success("🌱 Masuk kategori Sampah Organik. Sangat direkomendasikan untuk diolah menjadi pupuk kompos tanaman rumah tangga.")
                else:
                    st.warning("⚠️ Masuk kategori residu atau perlunya penanganan khusus (B3 jika berupa baterai/medis). Buanglah pada tempatnya.")