# Uzun Metin Analizi - Geliştirme Rehberi

Bu rehber, mevcut isim analizi kodunuzu uzun metinleri ve paragrafları analiz etmek için nasıl geliştirebileceğinizi açıklar.

## Mevcut Kodun Analizi

### Orijinal Kod Özellikleri:
- Kısa isimleri (şehir isimleri) sınıflandırır
- Her karakteri ayrı ayrı işler
- Basit RNN kullanır
- Sadece harf bazlı analiz yapar

## Uzun Metinler İçin Önerilen Değişiklikler

### 1. Model Mimarisi Değişiklikleri

#### LSTM Kullanımı
```python
# Orijinal RNN yerine LSTM kullanın
class EnhancedRNN(nn.Module):
    def __init__(self, input_size, hidden_size, output_size, num_layers=2, dropout=0.3):
        super(EnhancedRNN, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, 
                           batch_first=True, dropout=dropout if num_layers > 1 else 0)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size, output_size)
```

#### Embedding Katmanı
```python
# Karakter seviyesi yerine kelime seviyesi işleme
self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
```

### 2. Veri İşleme Geliştirmeleri

#### Metin Ön İşleme
```python
def preprocess_text(self, text):
    """Metni temizler ve normalize eder"""
    text = text.lower()
    text = re.sub(r'[^\w\s]', '', text)  # Noktalama işaretlerini kaldır
    text = re.sub(r'\s+', ' ', text).strip()  # Fazla boşlukları temizle
    return text
```

#### Tokenization
```python
def build_vocabulary(self, texts):
    """Metinlerden kelime hazinesi oluşturur"""
    word_counts = Counter()
    for text in texts:
        words = self.preprocess_text(text).split()
        word_counts.update(words)
    
    # En sık kullanılan kelimeleri al
    most_common = word_counts.most_common(self.max_vocab_size - 2)
```

### 3. Yeni Analiz Özellikleri

#### Duygu Analizi
```python
def analyze_sentiment(self, text):
    """Metin duygu analizi yapar"""
    positive_words = ['güzel', 'harika', 'mükemmel', 'sevgi', 'mutlu']
    negative_words = ['kötü', 'berbat', 'korkunç', 'nefret', 'üzgün']
    
    words = self.preprocess_text(text).split()
    positive_count = sum(1 for word in words if word in positive_words)
    negative_count = sum(1 for word in words if word in negative_words)
    
    if positive_count > negative_count:
        return "Pozitif"
    elif negative_count > positive_count:
        return "Negatif"
    else:
        return "Nötr"
```

#### Anahtar Kelime Çıkarma
```python
def extract_keywords(self, text, top_k=10):
    """Metinden anahtar kelimeleri çıkarır"""
    words = self.preprocess_text(text).split()
    word_counts = Counter(words)
    
    # Stop words'leri filtrele
    stop_words = {'ve', 'veya', 'ile', 'için', 'bu', 'bir'}
    filtered_words = {word: count for word, count in word_counts.items() 
                     if word not in stop_words and len(word) > 2}
    
    return sorted(filtered_words.items(), key=lambda x: x[1], reverse=True)[:top_k]
```

#### Okunabilirlik Hesaplama
```python
def calculate_readability(self, text):
    """Metin okunabilirlik skorunu hesaplar"""
    sentences = re.split(r'[.!?]+', text)
    words = self.preprocess_text(text).split()
    
    if len(sentences) == 0 or len(words) == 0:
        return 0
    
    avg_sentence_length = len(words) / len(sentences)
    avg_word_length = sum(len(word) for word in words) / len(words)
    
    readability_score = 100 - (avg_sentence_length * 0.5 + avg_word_length * 2)
    return max(0, min(100, readability_score))
```

### 4. Uzun Metin İşleme Stratejileri

#### Parçalara Bölme
```python
def analyze_long_text(text, chunk_size=100):
    """Uzun metni parçalara bölerek analiz eder"""
    chunks = [text[i:i+chunk_size] for i in range(0, len(text), chunk_size)]
    
    predictions = []
    confidences = []
    
    for chunk in chunks:
        guess, confidence = predict_enhanced(chunk)
        predictions.append(guess)
        confidences.append(confidence)
    
    # Genel tahmin
    most_common = Counter(predictions).most_common(1)[0][0]
    return most_common, sum(confidences) / len(confidences)
```

#### Sliding Window
```python
def sliding_window_analysis(text, window_size=200, step_size=50):
    """Sliding window ile metin analizi"""
    results = []
    
    for i in range(0, len(text) - window_size + 1, step_size):
        window = text[i:i+window_size]
        result = analyze_text(window)
        results.append(result)
    
    return aggregate_results(results)
```

### 5. Performans İyileştirmeleri

#### Gradient Clipping
```python
# Gradient explosion'ı önlemek için
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
```

#### Batch Processing
```python
def batch_predict(texts, batch_size=32):
    """Toplu tahmin işlemi"""
    results = []
    
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i+batch_size]
        batch_tensors = [text_to_tensor(text) for text in batch]
        batch_tensor = torch.stack(batch_tensors)
        
        with torch.no_grad():
            outputs = model(batch_tensor)
            predictions = torch.argmax(outputs, dim=1)
            results.extend(predictions.tolist())
    
    return results
```

### 6. Yeni Dosyalar

#### `text_analyzer.py`
- Gelişmiş metin analizi sınıfı
- Duygu analizi, anahtar kelime çıkarma
- Okunabilirlik hesaplama

#### `enhanced_rnn.py`
- LSTM tabanlı gelişmiş model
- Uzun metin işleme yetenekleri
- Güven skoru hesaplama

#### `enhanced_st.py`
- Gelişmiş veri işleme fonksiyonları
- Sentetik uzun metin oluşturma
- Metin yapısı analizi

#### `demo_long_text.py`
- Kullanım örnekleri
- Demo fonksiyonları

## Kullanım Örnekleri

### Temel Kullanım
```python
from enhanced_rnn import predict_enhanced

# Uzun metin analizi
text = "Bu çok uzun bir metin örneği. Türkiye'nin farklı şehirlerinden bahsediyoruz..."
result = predict_enhanced(text)
```

### Gelişmiş Analiz
```python
from text_analyzer import TextAnalyzer

analyzer = TextAnalyzer()
analyzer.build_vocabulary(texts)

# Duygu analizi
sentiment = analyzer.analyze_sentiment(text)

# Anahtar kelimeler
keywords = analyzer.extract_keywords(text)

# Okunabilirlik
readability = analyzer.calculate_readability(text)
```

## Önerilen Geliştirme Adımları

1. **Mevcut kodu analiz edin**: Hangi özelliklerin uzun metinler için uygun olmadığını belirleyin

2. **LSTM'e geçiş yapın**: RNN yerine LSTM kullanarak uzun metinleri daha iyi işleyin

3. **Metin ön işleme ekleyin**: Tokenization, normalizasyon ve temizleme

4. **Yeni analiz özellikleri ekleyin**: Duygu analizi, anahtar kelime çıkarma

5. **Performans optimizasyonu**: Batch processing, gradient clipping

6. **Test ve değerlendirme**: Uzun metinlerle test edin

## Dikkat Edilmesi Gerekenler

- **Bellek kullanımı**: Uzun metinler daha fazla bellek gerektirir
- **Eğitim süresi**: Daha karmaşık modeller daha uzun eğitim süresi gerektirir
- **Veri kalitesi**: Uzun metinler için daha kaliteli veri gerekir
- **Overfitting**: Daha karmaşık modeller overfitting'e daha yatkındır

Bu geliştirmeler sayesinde mevcut isim analizi kodunuzu uzun metinleri ve paragrafları analiz edebilecek güçlü bir sisteme dönüştürebilirsiniz.