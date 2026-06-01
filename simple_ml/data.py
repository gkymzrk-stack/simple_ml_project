import numpy as np

# SOLID Prensibi: Tek Sorumluluk
class CSVLoader:
    """CSV formatindaki veri setlerini okuyan sinif."""
    
    def load(self, file_path: str) -> np.ndarray:
        print(f"{file_path} dosyasi CSV olarak yukleniyor...")
        data = np.genfromtxt(file_path, delimiter=',', skip_header=1)
        return data

# TASARIM DESENI 1: Factory Pattern
class DataLoaderFactory:
    """Dosya uzantisina gore dogru okuyucuyu ureten fabrika sinifi."""
    
    @staticmethod
    def get_loader(file_path: str):
        if file_path.endswith('.csv'):
            return CSVLoader()
        else:
            raise ValueError("Hata: Sadece .csv uzantili dosyalar desteklenmektedir.")