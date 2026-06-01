# Kendi yazdigimiz kutuphaneden araclarimizi cagiriyoruz
from simple_ml import DataLoaderFactory, KNNClassifier, EuclideanDistance
from simple_ml import calculate_accuracy, parallel_predict

print("--- KUTUPHANE TESTI BASLIYOR ---\n")

# 1. VERI YUKLEME (Factory Pattern Testi)
print("1. Veri yukleniyor...")
loader = DataLoaderFactory.get_loader("mac_gecmisi.csv")
data = loader.load("mac_gecmisi.csv")

# Veriyi X (Ozellikler: Skor, Olum, Asist) ve y (Etiket: Kazanma Durumu) olarak ayiralim
X_train = data[:, :-1] # Son sutun haric hepsi
y_train = data[:, -1]  # Sadece son sutun

# 2. MODEL EGITIMI (Strategy Pattern ve OOP Testi)
print("\n2. KNN Modeli egitiliyor...")
# Mesafeyi Oklid ile olcecek sekilde modelimizi kuruyoruz
model = KNNClassifier(k=3, distance_strategy=EuclideanDistance())
model.fit(X_train, y_train)

# 3. YENI VERI TAHMINI VE ESZAMANLILIK (Concurrency Testi)
print("\n3. Yeni maclar icin tahminler yapiliyor (Eszamanli/Paralel calisiyor)...")
# Karsimizda daha once hic oynanmamis, sonucu bilinmeyen iki yeni mac var:
# 1. Oyuncu: 11 Skor, 3 Olum, 6 Asist (Kazanmasi beklenir)
# 2. Oyuncu:  1 Skor, 9 Olum, 2 Asist (Kaybetmesi beklenir)
yeni_maclar = [
    [11, 3, 6],
    [1, 9, 2]
]

# Tahminleri normal degil, eszamanli (concurrency) fonksiyonumuzla yapiyoruz
tahminler = parallel_predict(model, yeni_maclar)

print(f"1. Oyuncu icin tahmin (1=Kazanir, 0=Kaybeder): {tahminler[0]}")
print(f"2. Oyuncu icin tahmin (1=Kazanir, 0=Kaybeder): {tahminler[1]}")

# 4. HATA HESAPLAMA (Metrik Testi)
# Egitim verisini kendisine tekrar sorup dogruluguna bakalim
orijinal_tahminler = model.predict(X_train)
basari_orani = calculate_accuracy(y_train, orijinal_tahminler)
print(f"\n4. Modelin genel isabet orani: %{basari_orani * 100}")