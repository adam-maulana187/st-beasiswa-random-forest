import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                           f1_score, confusion_matrix, classification_report, 
                           roc_curve, auc, roc_auc_score, precision_recall_curve)
from sklearn.inspection import permutation_importance
import warnings
warnings.filterwarnings('ignore')

# Import Streamlit
import streamlit as st
import io
import base64

# Set style untuk visualisasi
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# Konfigurasi halaman Streamlit
st.set_page_config(
    page_title="Analisis Penerimaan Beasiswa",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# CSS Custom
st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        color: #1E3A8A;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #3B82F6;
        margin-top: 1rem;
        margin-bottom: 1rem;
    }
    .metric-card {
        background-color: #F8FAFC;
        border-radius: 10px;
        padding: 1rem;
        border-left: 5px solid #3B82F6;
        margin-bottom: 1rem;
    }
    .prediction-high {
        background-color: #D1FAE5;
        padding: 0.5rem;
        border-radius: 5px;
        border-left: 4px solid #10B981;
    }
    .prediction-medium {
        background-color: #FEF3C7;
        padding: 0.5rem;
        border-radius: 5px;
        border-left: 4px solid #F59E0B;
    }
    .prediction-low {
        background-color: #FEE2E2;
        padding: 0.5rem;
        border-radius: 5px;
        border-left: 4px solid #EF4444;
    }
    </style>
""", unsafe_allow_html=True)

# Sidebar untuk navigasi
st.sidebar.title("🎓 Analisis Penerimaan Beasiswa")
st.sidebar.markdown("---")
menu_options = ["📊 Dashboard Utama", "🔍 Analisis Data", "🤖 Model & Prediksi", "📈 Visualisasi", "📋 Tentang"]
selected_menu = st.sidebar.selectbox("Menu Navigasi", menu_options)

# Header utama
st.markdown('<h1 class="main-header">ANALISIS PENERIMAAN BEASISWA MENGGUNAKAN RANDOM FOREST</h1>', unsafe_allow_html=True)

# Main content berdasarkan menu yang dipilih
if selected_menu == "📊 Dashboard Utama":
    st.markdown("---")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("### 📁 Dataset")
        st.info("""
        **Dataset Beasiswa 2020-2024**
        - 1000 sampel data
        - 11 fitur prediktif
        - Target: Diterima_Beasiswa
        """)
    
    with col2:
        st.markdown("### 🎯 Metode")
        st.success("""
        **Random Forest Classifier**
        - Ensemble Learning
        - Feature Importance
        - Cross-validation
        - Hyperparameter tuning
        """)
    
    with col3:
        st.markdown("### 📈 Output")
        st.warning("""
        **Hasil Analisis:**
        - Model prediktif
        - Visualisasi komprehensif
        - Faktor penentu utama
        - Rekomendasi kebijakan
        """)
    
    st.markdown("---")
    
    # Upload file dataset
    st.markdown("### 📤 Upload Dataset")
    uploaded_file = st.file_uploader("Upload file CSV dataset", type=['csv'])
    
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        st.success(f"✅ Dataset berhasil diupload: {df.shape[0]} baris x {df.shape[1]} kolom")
        
        # Tampilkan preview data
        with st.expander("🔍 Preview Dataset"):
            st.dataframe(df.head())
            
        # Tampilkan statistik
        with st.expander("📊 Statistik Deskriptif"):
            st.dataframe(df.describe())
            
        # Tampilkan distribusi target
        with st.expander("🎯 Distribusi Target"):
            target_dist = df['Diterima_Beasiswa'].value_counts()
            fig, ax = plt.subplots(figsize=(6, 4))
            colors = ['#FF6B6B', '#4ECDC4']
            ax.pie(target_dist.values, labels=['Tidak Diterima', 'Diterima'], 
                   autopct='%1.1f%%', colors=colors, startangle=90)
            ax.set_title('Distribusi Penerimaan Beasiswa')
            st.pyplot(fig)
            
        # Simpan dataset di session state
        st.session_state['df'] = df
    else:
        st.info("Silakan upload dataset CSV untuk melanjutkan analisis")

elif selected_menu == "🔍 Analisis Data":
    st.markdown('<h2 class="sub-header">🔍 ANALISIS DATA EKSPLORATIF</h2>', unsafe_allow_html=True)
    st.markdown("---")
    
    if 'df' not in st.session_state:
        st.warning("⚠️ Silakan upload dataset di menu Dashboard Utama terlebih dahulu")
        st.stop()
    
    df = st.session_state['df']
    
    # Tampilkan informasi dataset
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 📋 Informasi Dataset")
        st.write(f"**Jumlah Data:** {df.shape[0]} baris")
        st.write(f"**Jumlah Fitur:** {df.shape[1]} kolom")
        st.write(f"**Kolom:** {', '.join(df.columns[:5])}...")
    
    with col2:
        st.markdown("### 🎯 Distribusi Target")
        target_dist = df['Diterima_Beasiswa'].value_counts()
        st.write(f"**Diterima (1):** {target_dist[1]} ({target_dist[1]/len(df)*100:.1f}%)")
        st.write(f"**Tidak Diterima (0):** {target_dist[0]} ({target_dist[0]/len(df)*100:.1f}%)")
    
    st.markdown("---")
    
    # Analisis fitur numerik
    st.markdown("### 📊 Analisis Fitur Numerik")
    
    numeric_features = ['Pendapatan_Orang_Tua', 'Prestasi_Akademik', 
                       'Prestasi_Non_Akademik', 'Pengalaman_Sosial']
    
    selected_feature = st.selectbox("Pilih fitur untuk analisis:", numeric_features)
    
    if selected_feature:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
        
        # Histogram
        df[selected_feature].hist(ax=ax1, bins=30, edgecolor='black', color='#3B82F6')
        ax1.set_title(f'Distribusi {selected_feature}')
        ax1.set_xlabel(selected_feature)
        ax1.set_ylabel('Frekuensi')
        
        # Boxplot berdasarkan status penerimaan
        data_accepted = df[df['Diterima_Beasiswa'] == 1][selected_feature]
        data_rejected = df[df['Diterima_Beasiswa'] == 0][selected_feature]
        bp = ax2.boxplot([data_rejected, data_accepted], 
                        labels=['Tidak Diterima', 'Diterima'],
                        patch_artist=True)
        colors_box = ['#FF6B6B', '#4ECDC4']
        for patch, color in zip(bp['boxes'], colors_box):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
        ax2.set_title(f'{selected_feature} vs Penerimaan Beasiswa')
        ax2.set_ylabel(selected_feature)
        
        plt.tight_layout()
        st.pyplot(fig)
    
    # Analisis fitur kategorikal
    st.markdown("### 📊 Analisis Fitur Kategorikal")
    
    categorical_features = ['Asal_Sekolah', 'Lokasi_Domisili', 'Gender', 'Status_Disabilitas']
    selected_cat = st.selectbox("Pilih fitur kategorikal:", categorical_features)
    
    if selected_cat:
        fig, ax = plt.subplots(figsize=(10, 5))
        cross_tab = pd.crosstab(df[selected_cat], df['Diterima_Beasiswa'], 
                               normalize='index') * 100
        cross_tab.plot(kind='bar', ax=ax, color=['#FF6B6B', '#4ECDC4'], edgecolor='black')
        ax.set_title(f'Persentase Penerimaan Beasiswa berdasarkan {selected_cat}')
        ax.set_xlabel(selected_cat)
        ax.set_ylabel('Persentase (%)')
        ax.legend(['Tidak Diterima', 'Diterima'])
        plt.xticks(rotation=45)
        plt.tight_layout()
        st.pyplot(fig)

elif selected_menu == "🤖 Model & Prediksi":
    st.markdown('<h2 class="sub-header">🤖 TRAINING MODEL & PREDIKSI</h2>', unsafe_allow_html=True)
    st.markdown("---")
    
    if 'df' not in st.session_state:
        st.warning("⚠️ Silakan upload dataset di menu Dashboard Utama terlebih dahulu")
        st.stop()
    
    df = st.session_state['df']
    
    # Preprocessing data
    st.markdown("### 🔧 Preprocessing Data")
    
    with st.expander("Proses Preprocessing"):
        df_processed = df.copy()
        
        # Encoding variabel kategorikal
        label_encoders = {}
        categorical_cols = ['Asal_Sekolah', 'Lokasi_Domisili', 'Gender', 'Status_Disabilitas']
        
        for col in categorical_cols:
            le = LabelEncoder()
            df_processed[col] = le.fit_transform(df_processed[col])
            label_encoders[col] = le
        
        # Pisahkan fitur dan target
        X = df_processed.drop(['PK', 'Diterima_Beasiswa', 'Tahun_Pendaftaran'], axis=1)
        y = df_processed['Diterima_Beasiswa']
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Standardisasi
        scaler = StandardScaler()
        numerical_cols = ['Pendapatan_Orang_Tua', 'Pengalaman_Sosial']
        X_train_scaled = X_train.copy()
        X_test_scaled = X_test.copy()
        
        X_train_scaled[numerical_cols] = scaler.fit_transform(X_train[numerical_cols])
        X_test_scaled[numerical_cols] = scaler.transform(X_test[numerical_cols])
        
        # Simpan di session state
        st.session_state['X_train'] = X_train_scaled
        st.session_state['X_test'] = X_test_scaled
        st.session_state['y_train'] = y_train
        st.session_state['y_test'] = y_test
        st.session_state['label_encoders'] = label_encoders
        st.session_state['scaler'] = scaler
        st.session_state['feature_names'] = X.columns.tolist()
        
        st.success("✅ Preprocessing selesai!")
        st.write(f"**Training set:** {X_train_scaled.shape[0]} sampel")
        st.write(f"**Test set:** {X_test_scaled.shape[0]} sampel")
        st.write(f"**Jumlah fitur:** {X_train_scaled.shape[1]}")
    
    # Training model
    st.markdown("### 🎯 Training Model Random Forest")
    
    col1, col2 = st.columns(2)
    
    with col1:
        n_estimators = st.slider("Jumlah Trees (n_estimators)", 50, 500, 100, 50)
        max_depth = st.slider("Max Depth", 5, 50, 10, 5)
    
    with col2:
        min_samples_split = st.slider("Min Samples Split", 2, 20, 5, 1)
        min_samples_leaf = st.slider("Min Samples Leaf", 1, 10, 2, 1)
    
    if st.button("🚀 Train Model", type="primary"):
        with st.spinner("Training model..."):
            # Inisialisasi model
            rf_model = RandomForestClassifier(
                n_estimators=n_estimators,
                max_depth=max_depth,
                min_samples_split=min_samples_split,
                min_samples_leaf=min_samples_leaf,
                random_state=42,
                n_jobs=-1,
                class_weight='balanced'
            )
            
            # Training
            rf_model.fit(st.session_state['X_train'], st.session_state['y_train'])
            
            # Prediksi
            y_pred = rf_model.predict(st.session_state['X_test'])
            y_pred_proba = rf_model.predict_proba(st.session_state['X_test'])[:, 1]
            
            # Hitung metrik
            accuracy = accuracy_score(st.session_state['y_test'], y_pred)
            precision = precision_score(st.session_state['y_test'], y_pred)
            recall = recall_score(st.session_state['y_test'], y_pred)
            f1 = f1_score(st.session_state['y_test'], y_pred)
            roc_auc = roc_auc_score(st.session_state['y_test'], y_pred_proba)
            
            # Simpan model dan metrik
            st.session_state['model'] = rf_model
            st.session_state['y_pred'] = y_pred
            st.session_state['y_pred_proba'] = y_pred_proba
            st.session_state['metrics'] = {
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1': f1,
                'roc_auc': roc_auc
            }
            
            st.success("✅ Model berhasil dilatih!")
            
            # Tampilkan metrik
            st.markdown("### 📊 Hasil Evaluasi Model")
            
            col1, col2, col3, col4, col5 = st.columns(5)
            
            with col1:
                st.metric("Accuracy", f"{accuracy:.2%}")
            with col2:
                st.metric("Precision", f"{precision:.2%}")
            with col3:
                st.metric("Recall", f"{recall:.2%}")
            with col4:
                st.metric("F1-Score", f"{f1:.2%}")
            with col5:
                st.metric("ROC-AUC", f"{roc_auc:.2%}")
    
    # Prediksi untuk data baru
    st.markdown("---")
    st.markdown("### 🔮 Prediksi untuk Calon Baru")
    
    with st.form("prediction_form"):
        col1, col2, col3 = st.columns(3)
        
        with col1:
            pendapatan = st.number_input("Pendapatan Orang Tua (juta)", min_value=0.0, max_value=50.0, value=5.0)
            asal_sekolah = st.selectbox("Asal Sekolah", ["Negeri", "Swasta"])
            lokasi = st.selectbox("Lokasi Domisili", ["Desa", "Kota"])
        
        with col2:
            organisasi = st.slider("Keikutsertaan Organisasi", 0, 5, 2)
            pengalaman_sosial = st.number_input("Pengalaman Sosial (jam)", min_value=0, max_value=1000, value=200)
            gender = st.selectbox("Gender", ["L", "P"])
        
        with col3:
            disabilitas = st.selectbox("Status Disabilitas", ["Tidak", "Ya"])
            prestasi_akademik = st.slider("Prestasi Akademik", 0, 10, 6)
            prestasi_non_akademik = st.slider("Prestasi Non-Akademik", 0, 5, 2)
        
        submit_prediction = st.form_submit_button("🎯 Prediksi Kelayakan")
    
    if submit_prediction and 'model' in st.session_state:
        # Prepare input data
        input_data = {
            'Pendapatan_Orang_Tua': pendapatan,
            'Asal_Sekolah': asal_sekolah,
            'Lokasi_Domisili': lokasi,
            'Keikutsertaan_Organisasi': organisasi,
            'Pengalaman_Sosial': pengalaman_sosial,
            'Gender': gender,
            'Status_Disabilitas': disabilitas,
            'Prestasi_Akademik': prestasi_akademik,
            'Prestasi_Non_Akademik': prestasi_non_akademik
        }
        
        # Convert to DataFrame
        input_df = pd.DataFrame([input_data])
        
        # Encoding
        for col in categorical_cols:
            if col in st.session_state['label_encoders']:
                try:
                    input_df[col] = st.session_state['label_encoders'][col].transform([input_data[col]])
                except:
                    # Jika nilai tidak ada di encoder, gunakan nilai default
                    input_df[col] = 0
        
        # Reorder columns
        input_df = input_df[st.session_state['feature_names']]
        
        # Standardisasi
        input_df[numerical_cols] = st.session_state['scaler'].transform(input_df[numerical_cols])
        
        # Prediction
        prediction = st.session_state['model'].predict(input_df)[0]
        probability = st.session_state['model'].predict_proba(input_df)[0][1]
        
        # Display result
        st.markdown("### 📋 Hasil Prediksi")
        
        if probability >= 0.7:
            status_class = "prediction-high"
            status_text = "✅ DITERIMA"
            status_color = "green"
            recommendation = "Calon memiliki peluang tinggi untuk diterima. Pertahankan prestasi!"
        elif probability >= 0.4:
            status_class = "prediction-medium"
            status_text = "⚠️ BORDERLINE"
            status_color = "orange"
            recommendation = "Calon memiliki peluang sedang. Perlu peningkatan pada beberapa aspek."
        else:
            status_class = "prediction-low"
            status_text = "❌ TIDAK DITERIMA"
            status_color = "red"
            recommendation = "Calon perlu meningkatkan prestasi akademik dan non-akademik."
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown(f'<div class="{status_class}">', unsafe_allow_html=True)
            st.markdown(f"### {status_text}")
            st.markdown(f"**Probabilitas:** {probability:.2%}")
            st.markdown(f"**Kelas Prediksi:** {'Diterima' if prediction == 1 else 'Tidak Diterima'}")
            st.markdown("</div>", unsafe_allow_html=True)
        
        with col2:
            st.markdown("### 💡 Rekomendasi")
            st.info(recommendation)
            
            st.markdown("**Faktor yang perlu ditingkatkan:**")
            if prestasi_akademik < 5:
                st.write("• Prestasi Akademik")
            if prestasi_non_akademik < 2:
                st.write("• Prestasi Non-Akademik")
            if organisasi < 2:
                st.write("• Keikutsertaan Organisasi")
            if pengalaman_sosial < 100:
                st.write("• Pengalaman Sosial")

elif selected_menu == "📈 Visualisasi":
    st.markdown('<h2 class="sub-header">📈 VISUALISASI HASIL ANALISIS</h2>', unsafe_allow_html=True)
    st.markdown("---")
    
    if 'model' not in st.session_state:
        st.warning("⚠️ Silakan train model terlebih dahulu di menu Model & Prediksi")
        st.stop()
    
    # Pilih jenis visualisasi
    viz_options = ["Confusion Matrix", "ROC Curve", "Feature Importance", 
                   "Precision-Recall Curve", "Distribusi Probabilitas"]
    selected_viz = st.selectbox("Pilih jenis visualisasi:", viz_options)
    
    if selected_viz == "Confusion Matrix":
        st.markdown("### 🧮 Confusion Matrix")
        cm = confusion_matrix(st.session_state['y_test'], st.session_state['y_pred'])
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='YlOrRd', ax=ax,
                   xticklabels=['Prediksi Tidak', 'Prediksi Diterima'],
                   yticklabels=['Aktual Tidak', 'Aktual Diterima'])
        ax.set_title('Confusion Matrix')
        ax.set_ylabel('Aktual')
        ax.set_xlabel('Prediksi')
        st.pyplot(fig)
        
        # Detail confusion matrix
        tn, fp, fn, tp = cm.ravel()
        col1, col2 = st.columns(2)
        with col1:
            st.metric("True Positive (TP)", tp)
            st.metric("False Negative (FN)", fn)
        with col2:
            st.metric("False Positive (FP)", fp)
            st.metric("True Negative (TN)", tn)
    
    elif selected_viz == "ROC Curve":
        st.markdown("### 📈 ROC Curve")
        fpr, tpr, _ = roc_curve(st.session_state['y_test'], st.session_state['y_pred_proba'])
        roc_auc = st.session_state['metrics']['roc_auc']
        
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.3f})')
        ax.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random Classifier')
        ax.fill_between(fpr, tpr, alpha=0.3, color='darkorange')
        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.05])
        ax.set_xlabel('False Positive Rate')
        ax.set_ylabel('True Positive Rate')
        ax.set_title('Receiver Operating Characteristic (ROC) Curve')
        ax.legend(loc="lower right")
        ax.grid(True, alpha=0.3)
        st.pyplot(fig)
        
        st.info(f"**Interpretasi:** AUC = {roc_auc:.3f} - Model memiliki kemampuan {'sangat baik' if roc_auc > 0.9 else 'baik' if roc_auc > 0.8 else 'cukup'} dalam membedakan kelas.")
    
    elif selected_viz == "Feature Importance":
        st.markdown("### 🔝 Feature Importance")
        model = st.session_state['model']
        feature_names = st.session_state['feature_names']
        
        # Get feature importance
        importance = pd.DataFrame({
            'Feature': feature_names,
            'Importance': model.feature_importances_
        }).sort_values('Importance', ascending=False)
        
        fig, ax = plt.subplots(figsize=(10, 6))
        colors = ['#FF9999' if imp < 0.05 else '#66B2FF' if imp < 0.1 else '#99FF99' 
                 for imp in importance['Importance']]
        ax.barh(range(len(importance)), importance['Importance'], color=colors, edgecolor='black')
        ax.set_yticks(range(len(importance)))
        ax.set_yticklabels(importance['Feature'])
        ax.set_xlabel('Importance Score')
        ax.set_title('Feature Importance - Random Forest')
        ax.grid(True, alpha=0.3, axis='x')
        plt.tight_layout()
        st.pyplot(fig)
        
        # Tampilkan tabel importance
        st.markdown("### 📋 Ranking Feature Importance")
        st.dataframe(importance.head(10))
        
        # Rekomendasi berdasarkan top features
        st.markdown("### 💡 Insight dari Feature Importance")
        top_features = importance.head(3)
        for idx, row in top_features.iterrows():
            st.write(f"**{row['Feature']}** (Importance: {row['Importance']:.4f})")
            if 'Prestasi' in row['Feature']:
                st.caption("→ Fokus pada peningkatan aspek ini untuk meningkatkan peluang penerimaan")
    
    elif selected_viz == "Precision-Recall Curve":
        st.markdown("### ⚖️ Precision-Recall Curve")
        precision_curve, recall_curve, _ = precision_recall_curve(
            st.session_state['y_test'], st.session_state['y_pred_proba']
        )
        pr_auc = auc(recall_curve, precision_curve)
        
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.plot(recall_curve, precision_curve, color='green', lw=2,
               label=f'PR curve (AUC = {pr_auc:.3f})')
        ax.set_xlabel('Recall')
        ax.set_ylabel('Precision')
        ax.set_title('Precision-Recall Curve')
        ax.legend(loc="lower left")
        ax.grid(True, alpha=0.3)
        st.pyplot(fig)
    
    elif selected_viz == "Distribusi Probabilitas":
        st.markdown("### 📊 Distribusi Probabilitas Prediksi")
        y_test = st.session_state['y_test']
        y_pred_proba = st.session_state['y_pred_proba']
        
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.hist(y_pred_proba[y_test == 0], bins=20, alpha=0.7, 
               label='Aktual Tidak Diterima', color='#FF6B6B', edgecolor='black')
        ax.hist(y_pred_proba[y_test == 1], bins=20, alpha=0.7, 
               label='Aktual Diterima', color='#4ECDC4', edgecolor='black')
        ax.axvline(x=0.5, color='black', linestyle='--', linewidth=2, 
                  label='Decision Boundary (0.5)')
        ax.set_xlabel('Probabilitas Prediksi Diterima')
        ax.set_ylabel('Frekuensi')
        ax.set_title('Distribusi Probabilitas Prediksi')
        ax.legend()
        ax.grid(True, alpha=0.3)
        st.pyplot(fig)
        
        # Analisis threshold
        st.markdown("### 🎯 Analisis Decision Threshold")
        threshold = st.slider("Ubah decision threshold:", 0.0, 1.0, 0.5, 0.05)
        
        # Hitung metrik dengan threshold baru
        y_pred_new = (y_pred_proba >= threshold).astype(int)
        new_accuracy = accuracy_score(y_test, y_pred_new)
        new_precision = precision_score(y_test, y_pred_new)
        new_recall = recall_score(y_test, y_pred_new)
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Accuracy", f"{new_accuracy:.2%}")
        with col2:
            st.metric("Precision", f"{new_precision:.2%}")
        with col3:
            st.metric("Recall", f"{new_recall:.2%}")

elif selected_menu == "📋 Tentang":
    st.markdown('<h2 class="sub-header">📋 TENTANG APLIKASI</h2>', unsafe_allow_html=True)
    st.markdown("---")
    
    st.markdown("""
    ### 🎓 Aplikasi Analisis Penerimaan Beasiswa
    
    Aplikasi ini menggunakan algoritma **Random Forest** untuk menganalisis dan memprediksi 
    penerimaan beasiswa berdasarkan berbagai kriteria akademik dan non-akademik.
    
    ### 🎯 Fitur Utama:
    
    1. **📊 Dashboard Utama** - Upload dan preview dataset
    2. **🔍 Analisis Data** - EDA dan visualisasi data
    3. **🤖 Model & Prediksi** - Training model dan prediksi real-time
    4. **📈 Visualisasi** - Berbagai chart untuk interpretasi hasil
    
    ### 🔧 Teknologi yang Digunakan:
    - **Python** dengan **Streamlit** untuk frontend
    - **Scikit-learn** untuk machine learning
    - **Pandas & NumPy** untuk data processing
    - **Matplotlib & Seaborn** untuk visualisasi
    
    ### 📊 Metrik Evaluasi:
    - Accuracy, Precision, Recall, F1-Score
    - ROC-AUC Score
    - Confusion Matrix
    - Feature Importance
    
    ### 👨‍💻 Penggunaan:
    1. Upload dataset beasiswa dalam format CSV
    2. Lakukan analisis data eksploratif
    3. Train model Random Forest dengan parameter yang disesuaikan
    4. Gunakan model untuk prediksi calon baru
    5. Analisis hasil melalui berbagai visualisasi
    
    ### ⚠️ Catatan:
    - Dataset harus mengandung kolom 'Diterima_Beasiswa' sebagai target
    - Format data harus sesuai dengan struktur yang diharapkan
    - Model memerlukan data yang cukup untuk training yang optimal
    """)
    
    st.markdown("---")
    st.markdown("**Dikembangkan dengan ❤️ menggunakan Streamlit**")
    
    # Tampilkan kode sumber jika diperlukan
    with st.expander("📁 Struktur Kode"):
        st.code("""
        app.py
        ├── 📊 Dashboard Utama (Upload & Preview Data)
        ├── 🔍 Analisis Data (EDA & Statistik)
        ├── 🤖 Model & Prediksi (Training & Prediction)
        ├── 📈 Visualisasi (Charts & Graphs)
        └── 📋 Tentang (Documentation)
        """)

# Footer
st.markdown("---")
st.markdown(
    """
    <div style='text-align: center; color: #666; font-size: 0.9rem;'>
    © 2024 Analisis Penerimaan Beasiswa | Dibuat dengan Streamlit | Random Forest Classifier
    </div>
    """,
    unsafe_allow_html=True
)