import json, joblib
import numpy as np, pandas as pd, streamlit as st, matplotlib.pyplot as plt
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

B = Path(__file__).parent
FITUR = ['Fresh','Milk','Grocery','Frozen','Detergents_Paper','Delicassen']
F = ['variance','skewness','curtosis','entropy']
st.set_page_config(page_title='UAS ML - Kelompok A3', layout='wide')
def cari(*nama):
    """Cari berkas di folder data/, models/, atau folder utama repo."""
    for n in nama:
        for d in (B/'data', B/'models', B):
            if (d/n).is_file():
                return d/n
    st.error('Berkas tidak ditemukan di repo: ' + ' atau '.join(nama)); st.stop()

st.title('Aplikasi Machine Learning — Kelompok A3')
modul = st.sidebar.radio('Modul', ['Clustering', 'Classification'])

if modul == 'Clustering':
    st.header('Agglomerative Clustering — Wholesale Customers')
    st.caption('Clustering dilakukan ulang atas seluruh data yang dimuat. Tidak ada prediksi untuk satu data baru.')
    df = pd.read_csv(cari('Wholesale customers data.csv', 'wholesale.csv'))
    if not set(FITUR) <= set(df.columns):
        st.error('Kolom wajib: ' + ', '.join(FITUR)); st.stop()
    x = df[FITUR].apply(pd.to_numeric, errors='coerce')
    if x.isna().any().any() or (x < 0).any().any() or len(x) < 10:
        st.error('Butuh minimal 10 baris, angka tidak negatif, tanpa nilai kosong.'); st.stop()
    c1, c2 = st.columns(2)
    link = c1.selectbox('Linkage', ['complete','ward','average','single'])
    k = c2.slider('Jumlah cluster', 2, 6, 2)
    X = StandardScaler().fit_transform(np.log1p(x))
    df['Cluster'] = AgglomerativeClustering(n_clusters=k, linkage=link).fit_predict(X)
    a, b = st.columns(2)
    a.metric('Silhouette Score', f'{silhouette_score(X, df.Cluster):.3f}')
    b.metric('Jumlah data', len(df))
    P = PCA(2).fit_transform(X)
    fig, ax = plt.subplots(figsize=(8,4))
    for c in range(k):
        m = df.Cluster == c; ax.scatter(P[m,0], P[m,1], s=15, label=f'Cluster {c}')
    ax.set_xlabel('PC1'); ax.set_ylabel('PC2'); ax.legend(); st.pyplot(fig)
    st.subheader('Ringkasan karakteristik (median belanja)')
    ring = df.groupby('Cluster')[FITUR].median()
    ring.insert(0, 'Anggota', df.Cluster.value_counts().sort_index())
    st.dataframe(ring)
    st.subheader('Label tiap data'); st.dataframe(df)
    st.download_button('Unduh hasil CSV', df.to_csv(index=False), 'hasil_cluster.csv')
else:
    st.header('SVM — Banknote Authentication')
    svm = joblib.load(cari('svm_banknote.joblib'))
    r = json.loads(cari('ringkasan.json').read_text())
    t1, t2, t3 = st.tabs(['Prediksi satu data', 'Prediksi seluruh data', 'Evaluasi model'])
    with t1:
        awal = [3.62, 8.67, -2.81, -0.45]
        nilai = [col.number_input(f, value=v, format='%.4f') for col, f, v in zip(st.columns(4), F, awal)]
        if st.button('Prediksi', type='primary'):
            d = pd.DataFrame([nilai], columns=F)
            st.success(f'Hasil prediksi: kelas {svm.predict(d)[0]}')
            st.write(f'Nilai fungsi keputusan: {svm.decision_function(d)[0]:.3f} (makin jauh dari 0, makin jauh dari batas)')
            if any(not r['batas'][f][0] <= v <= r['batas'][f][1] for f, v in zip(F, nilai)):
                st.warning('Ada nilai di luar rentang dataset; hasil kurang dapat dipercaya.')
    with t2:
        d = pd.read_csv(cari('data_banknote_authentication.txt', 'banknote.csv'), header=None, names=F+['aktual'])
        d['prediksi'] = svm.predict(d[F])
        st.caption('Seluruh data, termasuk data latih. Untuk menilai model, lihat tab Evaluasi model.')
        st.dataframe(d)
        st.download_button('Unduh hasil', d.to_csv(index=False), 'prediksi.csv')
    with t3:
        a, b, c = st.columns(3)
        a.metric('Accuracy test', f"{r['accuracy']:.2%}"); b.metric('CV 5-fold', f"{r['cv']:.2%}")
        c.metric('Data latih / uji', f"{r['n_train']} / {r['n_test']}")
        st.write('Parameter:', r['params'])
        st.write('Confusion matrix')
        st.dataframe(pd.DataFrame(r['cm'], index=['aktual 0','aktual 1'], columns=['prediksi 0','prediksi 1']))
        st.dataframe(pd.DataFrame(r['report']).T)
