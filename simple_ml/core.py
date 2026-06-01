import numpy as np

# TASARIM DESENİ 2: Strategy Pattern (Strateji Deseni)
# Uzaklık hesaplama yöntemini ana kodun içine gömmek yerine,
# dışarıdan sınıflar halinde veriyoruz. Böylece model esnek oluyor.

class EuclideanDistance:
    """Öklid (Kuş Uçuşu) mesafesi hesaplama stratejisi."""
    def calculate(self, point1: np.ndarray, point2: np.ndarray) -> float:
        # İki nokta arasındaki düz çizgi mesafesi (Pisagor teoremi)
        return np.sqrt(np.sum((point1 - point2) ** 2))

class ManhattanDistance:
    """Manhattan (Blok) mesafesi hesaplama stratejisi."""
    def calculate(self, point1: np.ndarray, point2: np.ndarray) -> float:
        # Mutlak değerlerin toplamı (Şehir bloklarında yürüme mesafesi)
        return np.sum(np.abs(point1 - point2))

# OOP (Nesne Yönelimli Programlama): Ana Model Sınıfımız
class KNNClassifier:
    """K-En Yakin Komşu Siniflandirma Modeli."""
    
    def __init__(self, k: int = 3, distance_strategy=None):
        self.k = k
        # Kullanıcı bir strateji vermezse varsayılan olarak Öklid kullan.
        self.distance_strategy = distance_strategy if distance_strategy else EuclideanDistance()
        self.X_train = None
        self.y_train = None

    def fit(self, X: np.ndarray, y: np.ndarray):
        # KNN algoritması aslında bir denklem çözmez, sadece veriyi hafızaya alır.
        self.X_train = X
        self.y_train = y
        print(f"Model {len(X)} adet veriyle eğitildi.")

    def predict(self, X_test: np.ndarray) -> np.ndarray:
        predictions = []
        for test_point in X_test:
            # 1. Test noktası ile eğitim setindeki tüm noktalar arasındaki mesafeleri hesapla
            distances = [self.distance_strategy.calculate(test_point, train_point) for train_point in self.X_train]
            
            # 2. En yakın (mesafesi en küçük) k adet komşunun indekslerini bul
            k_indices = np.argsort(distances)[:self.k]
            
            # 3. Bu komşuların etiketlerini al
            k_nearest_labels = [self.y_train[i] for i in k_indices]
            
            # 4. En çok tekrar eden etiketi seç (oylama yap)
            most_common = max(set(k_nearest_labels), key=k_nearest_labels.count)
            predictions.append(most_common)
            
        return np.array(predictions)