import concurrent.futures

# 1. BASİT HATA HESAPLAMA (Metrik)
def calculate_accuracy(y_true, y_pred):
    """Tahminlerin yüzde kaçinin doğru olduğunu hesaplar."""
    # Kaç tane doğru bildiğimizi sayıyoruz
    correct_count = 0
    for true_val, pred_val in zip(y_true, y_pred):
        if true_val == pred_val:
            correct_count += 1
            
    return correct_count / len(y_true)


# 2. FUNCTIONAL PROGRAMMING (Fonksiyonel Programlama Şartı İçin)
def min_max_scaler(data_list):
    """Verileri 0 ile 1 arasina çeker (Saf fonksiyon - Pure function)."""
    # map ve lambda kullanarak listeyi dönüştürüyoruz (Hocanın functional şartı)
    min_val = min(data_list)
    max_val = max(data_list)
    
    # Eğer bütün sayılar aynıysa sıfıra bölme hatası vermesin diye kontrol:
    if max_val == min_val:
        return [0.0 for _ in data_list]
        
    return list(map(lambda x: (x - min_val) / (max_val - min_val), data_list))


# 3. RECURSION (Özyineleme Şartı İçin)
def flatten_data(nested_list):
    """İç içe geçmiş karmaşik listeleri tek bir düz liste haline getirir (Recursion)."""
    # Fonksiyon kendi kendini çağırarak listeleri parçalıyor (Hocanın recursion şartı)
    flat_list = []
    for item in nested_list:
        if isinstance(item, list):
            flat_list.extend(flatten_data(item)) # Kendini tekrar çağırıyor
        else:
            flat_list.append(item)
    return flat_list


# 4. CONCURRENCY (Eşzamanlılık Şartı İçin)
def parallel_predict(model, X_test):
    """Büyük verilerde modeli hizlandirmak için tahminleri eşzamanli (paralel) yapar."""
    # Veriyi thread'lere (iş parçacıklarına) bölüyoruz
    predictions = []
    
    # ThreadPoolExecutor kullanarak işlemleri aynı anda çalıştırıyoruz
    with concurrent.futures.ThreadPoolExecutor() as executor:
        # X_test içindeki her bir satırı model.predict fonksiyonuna yolluyoruz
        # predict fonksiyonumuz orijinalde liste beklediği için [x] şeklinde veriyoruz
        results = executor.map(model.predict, [[x] for x in X_test])
        
        for res in results:
            predictions.append(res[0])
            
    return predictions