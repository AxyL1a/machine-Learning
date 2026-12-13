
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report)
from sklearn.model_selection import (GridSearchCV, StratifiedKFold,
                                     train_test_split)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FILE_DATA = "Pumpkin_Seeds_Dataset.xlsx"
SEED = 42
NAMA_KELAS = ["Çerçevelik", "Ürgüp Sivrisi"]
FITUR_BERULANG = ["Perimeter", "Convex_Area", "Equiv_Diameter"]

# 1. Muat dan periksa data
df = pd.read_excel(FILE_DATA)
X = df.drop(columns="Class")
y = (~df["Class"].str.startswith("Ç")).astype(int)  # Çerçevelik=0, Ürgüp=1
print("Ukuran data    :", df.shape)
print("Nilai kosong   :", int(df.isna().sum().sum()))
print("Baris duplikat :", int(df.duplicated().sum()))
print("Jumlah kelas   :", df["Class"].value_counts().to_dict())

q1, q3 = X.quantile(0.25), X.quantile(0.75)
iqr = q3 - q1
outlier = ((X < q1 - 1.5 * iqr) | (X > q3 + 1.5 * iqr)).mean() * 100
print("\nPersentase outlier (metode IQR):")
print(outlier.sort_values(ascending=False).round(2))

# 2. Korelasi antarfitur (Gambar 1)
plt.figure(figsize=(11, 9))
sns.heatmap(X.corr(), annot=True, fmt=".2f", cmap="coolwarm",
            annot_kws={"size": 7})
plt.title("Korelasi antar fitur")
plt.tight_layout()
plt.savefig("gambar1_korelasi.png", dpi=200)
plt.close()

# 3. Bagi data 70% latih, 15% validasi, 15% uji (proporsi kelas dijaga)
X_latih, X_sisa, y_latih, y_sisa = train_test_split(
    X, y, test_size=0.30, stratify=y, random_state=SEED)
X_val, X_uji, y_val, y_uji = train_test_split(
    X_sisa, y_sisa, test_size=0.50, stratify=y_sisa, random_state=SEED)
print("\nLatih/Validasi/Uji:", len(X_latih), len(X_val), len(X_uji))


def coba_k(kolom, pakai_skala):
    """Hitung error latih dan validasi untuk k = 1 sampai 30."""
    A, B = X_latih[kolom], X_val[kolom]
    if pakai_skala:
        skala = StandardScaler().fit(A)  # acuan hanya dari data latih
        A, B = skala.transform(A), skala.transform(B)
    baris = []
    for k in range(1, 31):
        model = KNeighborsClassifier(n_neighbors=k).fit(A, y_latih)
        baris.append((k, 1 - model.score(A, y_latih), 1 - model.score(B, y_val)))
    return pd.DataFrame(baris, columns=["k", "error_latih", "error_val"])


# 4. Bandingkan tiga skenario
semua = list(X.columns)
ringkas = [f for f in semua if f not in FITUR_BERULANG]
skenario = {
    "Tanpa scaling": coba_k(semua, False),
    "Dengan scaling": coba_k(semua, True),
    "Scaling + seleksi fitur": coba_k(ringkas, True),
}
print("\nPerbandingan skenario (data validasi):")
for nama, h in skenario.items():
    t = h.loc[h["error_val"].idxmin()]
    print(f"  {nama:25s} k={int(t.k):2d}  error={t.error_val:.2%}")

# Gambar 2: pemilihan k
h = skenario["Dengan scaling"]
k_terbaik = int(h.loc[h["error_val"].idxmin(), "k"])
plt.figure(figsize=(9, 5))
plt.plot(h.k, h.error_latih, marker="o", label="Error latih")
plt.plot(h.k, h.error_val, marker="s", label="Error validasi")
plt.axvline(k_terbaik, ls="--", c="gray", label=f"k terbaik = {k_terbaik}")
plt.xlabel("k")
plt.ylabel("Error rate")
plt.title("Pemilihan k (data ter-scaling)")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("gambar2_pemilihan_k.png", dpi=200)
plt.close()

# Gambar 3: pengaruh scaling dan seleksi fitur
plt.figure(figsize=(9, 5))
for nama, hasil in skenario.items():
    plt.plot(hasil.k, hasil.error_val, label=nama)
plt.xlabel("k")
plt.ylabel("Error validasi")
plt.title("Pengaruh scaling dan seleksi fitur")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("gambar3_skenario.png", dpi=200)
plt.close()

# 5. Cari pengaturan terbaik: 30 x 2 x 2 = 120 kombinasi, 5-fold CV
# Scaler di dalam Pipeline agar tidak ada kebocoran data antar-lipatan.
pipa = Pipeline([("skala", StandardScaler()), ("knn", KNeighborsClassifier())])
grid = {
    "knn__n_neighbors": list(range(1, 31)),
    "knn__metric": ["euclidean", "manhattan"],
    "knn__weights": ["uniform", "distance"],
}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
cari = GridSearchCV(pipa, grid, cv=cv, scoring="accuracy", n_jobs=-1)
cari.fit(X_latih, y_latih)
model = cari.best_estimator_  # sudah dilatih ulang pada seluruh data latih
print("\nPengaturan terbaik:", cari.best_params_)

# 6. Pengujian akhir
prediksi = model.predict(X_uji)
print("\nHasil per kelas (data uji):")
print(classification_report(y_uji, prediksi, target_names=NAMA_KELAS, digits=3))

ConfusionMatrixDisplay.from_predictions(
    y_uji, prediksi, display_labels=NAMA_KELAS, cmap="Blues")
plt.title("Confusion matrix (data uji)")
plt.tight_layout()
plt.savefig("gambar4_confusion_matrix.png", dpi=200)
plt.close()

# 7. Ringkasan error
print("Error model akhir:")
for nama, A, b in [("Latih", X_latih, y_latih), ("Validasi", X_val, y_val),
                   ("Uji", X_uji, y_uji)]:
    akurasi = accuracy_score(b, model.predict(A))
    print(f"  {nama:9s} error={1 - akurasi:.2%}  akurasi={akurasi:.2%}")
print(f"  CV 5-fold error={1 - cari.best_score_:.2%}  akurasi={cari.best_score_:.2%}")
