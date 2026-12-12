import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# CSV formatindaki kalp hastaligi veri setini okuyoruz
df = pd.read_csv("heart_disease.csv")
print(f"Veri seti basariyla yuklendi. Toplam {df.shape[0]} satir ve {df.shape[1]} sutun bulunuyor.")

# Tahmin etmeye calisacagimiz hedef sutunu (y) ve diger ozellikleri (X) birbirinden ayiriyoruz
X = df.drop(columns=["Heart Disease Status"])
y = df["Heart Disease Status"]

# Veri setini %80 modelin ogrenmesi (egitim), %20 ise basarisini olcmek (test) icin boluyoruz
# stratify=y parametresi hasta ve saglikli oraninin her iki kumede de esit kalmasini saglar
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# Veri on isleme icin sayisal ve metin (kategorik) sutunlari ayri ayri tespit ediyoruz
sayisal_sutunlar = X.select_dtypes(include=["int64", "float64"]).columns
kategorik_sutunlar = X.select_dtypes(include=["object", "category"]).columns

# Sayisal sutunlardaki bos degerleri o sutunun ortanca (medyan) degeri ile dolduruyoruz
sayisal_islem = Pipeline([
    ("imputer", SimpleImputer(strategy="median"))
])

# Metin sutunlarindaki bos degerleri en sik gecen degerle doldurup, algoritmanin anlayacagi 0 ve 1'lere ceviriyoruz
kategorik_islem = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore", drop="if_binary", sparse_output=False))
])

# Sayisal ve kategorik donusum adimlarini tek bir on isleme yapisinda birlestiriyoruz
on_isleme = ColumnTransformer([
    ("sayisal", sayisal_islem, sayisal_sutunlar),
    ("kategorik", kategorik_islem, kategorik_sutunlar)
])

# Gaussian Naive Bayes algoritmasi icin kullanacagimiz hiperparametreleri sozlukte tutuyoruz
# priors=[0.5, 0.5]: Veri setindeki dengesizlikten dolayi modelin sadece saglikli sinifi ezberlemesini engeller önsel olasılık
# var_smoothing=1e-9: Varyans sifira yaklastiginda bolme hatasi olusmasini onleyen duzeltme katsayisidir
parametreler = {
    "priors": [0.5, 0.5],
    "var_smoothing": 1e-9
}

# Veri on isleme adimi ile Gaussian Naive Bayes siniflandiricisini art arda bagliyoruz
model = Pipeline([
    ("on_isleme", on_isleme),
    ("nb", GaussianNB(**parametreler))
])

# Modeli egitim verileriyle egitip, daha once hic gormedigi test verileri uzerinde tahmin yaptiriyoruz
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

# Modelin tahmin basarisini olcen temel degerlendirme metriklerini hesapliyoruz
acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred, pos_label="Yes", zero_division=0)
rec = recall_score(y_test, y_pred, pos_label="Yes", zero_division=0)
f1 = f1_score(y_test, y_pred, pos_label="Yes", zero_division=0)

sonuclar = {
    "Genel Dogruluk (Accuracy)": round(acc, 4),
    "Kesinlik - Hasta Tahmin Isabeti (Precision)": round(prec, 4),
    "Duyarlilik - Hastalari Yakalama Orani (Recall)": round(rec, 4),
    "F1 Skoru (F1 Score)": round(f1, 4)
}

print("\nKullanilan Model Parametreleri:", parametreler)

print("\n--- BASARI METRIKLERI ---")
for k, v in sonuclar.items():
    print(f"{k}: {v} (%{v * 100:.2f})")

# Confusion Matrix (Karmasiklik Matrisi) degerlerini okunakli sekilde yazdiriyoruz
cm = confusion_matrix(y_test, y_pred, labels=["No", "Yes"])
tn, fp, fn, tp = cm.ravel()

print("\n--- TAHMIN KARSILASTIRMA TABLOSU (CONFUSION MATRIX) ---")
print(f"Gercekte Saglikli (No)  -> Model Saglikli Dedi (Dogru) : {tn} kisi")
print(f"Gercekte Saglikli (No)  -> Model Hasta Dedi    (Yanlis): {fp} kisi")
print(f"Gercekte Hasta (Yes)    -> Model Saglikli Dedi (Yanlis): {fn} kisi")
print(f"Gercekte Hasta (Yes)    -> Model Hasta Dedi    (Dogru) : {tp} kisi")

# Siniflandirma raporundaki Yes/No etiketlerini aciklayici hale getirip yazdiriyoruz
print("\n--- DETAYLI SINIFLANDIRMA RAPORU ---")
print(classification_report(
    y_test,
    y_pred,
    labels=["No", "Yes"],
    target_names=["Saglikli (No)", "Kalp Hastasi (Yes)"],
    zero_division=0
))
