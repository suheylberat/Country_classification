import torch 
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import re
import string
from collections import Counter
import numpy as np

from st import ALL_LETTERS, N_LETTERS
from st import load_data, lettor_to_tensor, line_to_tensor, random_training_example

class EnhancedRNN(nn.Module):
    def __init__(self, input_size, hidden_size, output_size, num_layers=2, dropout=0.3):
        super(EnhancedRNN, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        # LSTM kullanarak daha iyi uzun metin işleme
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, 
                           batch_first=True, dropout=dropout if num_layers > 1 else 0)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size, output_size)
        self.softmax = nn.LogSoftmax(dim=1)

    def forward(self, input_tensor, hidden=None):
        # LSTM için input formatını düzenle
        if len(input_tensor.shape) == 2:
            input_tensor = input_tensor.unsqueeze(0)  # batch dimension ekle
        
        lstm_out, (hidden, cell) = self.lstm(input_tensor, hidden)
        
        # Son hidden state'i al
        last_hidden = lstm_out[:, -1, :]
        dropped = self.dropout(last_hidden)
        output = self.fc(dropped)
        output = self.softmax(output)
        
        return output, (hidden, cell)
    
    def init_hidden(self, batch_size=1):
        return (torch.zeros(self.num_layers, batch_size, self.hidden_size),
                torch.zeros(self.num_layers, batch_size, self.hidden_size))

class TextProcessor:
    def __init__(self, max_length=1000):
        self.max_length = max_length
        self.char_to_idx = {char: idx for idx, char in enumerate(ALL_LETTERS)}
        self.idx_to_char = {idx: char for char, idx in self.char_to_idx.items()}
        
    def preprocess_text(self, text):
        """Metni temizler ve normalize eder"""
        # Küçük harfe çevir
        text = text.lower()
        # Sadece izin verilen karakterleri tut
        text = ''.join(char for char in text if char in ALL_LETTERS)
        # Maksimum uzunluğa kırp
        if len(text) > self.max_length:
            text = text[:self.max_length]
        return text
    
    def text_to_tensor(self, text):
        """Metni tensor'a çevirir"""
        text = self.preprocess_text(text)
        tensor = torch.zeros(len(text), 1, N_LETTERS)
        for i, char in enumerate(text):
            if char in self.char_to_idx:
                tensor[i][0][self.char_to_idx[char]] = 1
        return tensor
    
    def analyze_text_features(self, text):
        """Metin özelliklerini analiz eder"""
        text = self.preprocess_text(text)
        
        features = {
            'length': len(text),
            'unique_chars': len(set(text)),
            'char_frequency': Counter(text),
            'avg_word_length': self._calculate_avg_word_length(text),
            'complexity_score': self._calculate_complexity(text)
        }
        return features
    
    def _calculate_avg_word_length(self, text):
        """Ortalama kelime uzunluğunu hesaplar"""
        words = text.split()
        if not words:
            return 0
        return sum(len(word) for word in words) / len(words)
    
    def _calculate_complexity(self, text):
        """Metin karmaşıklık skorunu hesaplar"""
        # Benzersiz karakter oranı
        unique_ratio = len(set(text)) / max(1, len(text))
        # Ortalama kelime uzunluğu
        avg_word_len = self._calculate_avg_word_length(text)
        # Karmaşıklık skoru
        complexity = (unique_ratio * 0.6 + avg_word_len * 0.4) * 100
        return min(100, complexity)

# Veri yükleme ve işleme
category_lines, all_categories = load_data()
n_categories = len(all_categories)
print(f"Kategori sayısı: {n_categories}")

# Gelişmiş model parametreleri
n_hidden = 256
n_layers = 2
dropout = 0.3

# Model oluştur
text_processor = TextProcessor()
enhanced_rnn = EnhancedRNN(N_LETTERS, n_hidden, n_categories, n_layers, dropout)

def category_from_output(output):
    category_idx = torch.argmax(output).item()
    return all_categories[category_idx]

# Eğitim parametreleri
criterion = nn.NLLLoss()
learning_rate = 0.001
optimizer = torch.optim.Adam(enhanced_rnn.parameters(), lr=learning_rate)

def train_enhanced(line_tensor, category_tensor):
    """Gelişmiş eğitim fonksiyonu"""
    hidden = enhanced_rnn.init_hidden()
    
    # LSTM için input formatını düzenle
    if len(line_tensor.shape) == 3:
        # (seq_len, 1, input_size) -> (1, seq_len, input_size)
        line_tensor = line_tensor.squeeze(1).unsqueeze(0)
    
    output, hidden = enhanced_rnn(line_tensor, hidden)
    loss = criterion(output, category_tensor)

    optimizer.zero_grad()
    loss.backward()
    # Gradient clipping ekle
    torch.nn.utils.clip_grad_norm_(enhanced_rnn.parameters(), max_norm=1.0)
    optimizer.step()

    return output, loss.item()

def predict_enhanced(input_line):
    """Gelişmiş tahmin fonksiyonu"""
    print(f"\n> {input_line}")
    
    # Metin analizi
    features = text_processor.analyze_text_features(input_line)
    print(f"Metin uzunluğu: {features['length']}")
    print(f"Benzersiz karakter sayısı: {features['unique_chars']}")
    print(f"Karmaşıklık skoru: {features['complexity_score']:.1f}")
    
    with torch.no_grad():
        line_tensor = text_processor.text_to_tensor(input_line)
        
        # LSTM için input formatını düzenle
        if len(line_tensor.shape) == 3:
            line_tensor = line_tensor.squeeze(1).unsqueeze(0)
        
        hidden = enhanced_rnn.init_hidden()
        output, hidden = enhanced_rnn(line_tensor, hidden)
        guess = category_from_output(output)
        
        # Güven skoru hesapla
        probabilities = torch.exp(output)
        confidence = torch.max(probabilities).item()
        
        print(f"Tahmin: {guess}")
        print(f"Güven skoru: {confidence:.3f}")
        
        return guess, confidence

def analyze_long_text(text, chunk_size=100):
    """Uzun metni parçalara bölerek analiz eder"""
    print(f"\n=== UZUN METİN ANALİZİ ===")
    print(f"Metin uzunluğu: {len(text)} karakter")
    
    # Metni parçalara böl
    chunks = [text[i:i+chunk_size] for i in range(0, len(text), chunk_size)]
    print(f"Parça sayısı: {len(chunks)}")
    
    predictions = []
    confidences = []
    
    for i, chunk in enumerate(chunks):
        print(f"\n--- Parça {i+1}/{len(chunks)} ---")
        guess, confidence = predict_enhanced(chunk)
        predictions.append(guess)
        confidences.append(confidence)
    
    # Genel tahmin
    if predictions:
        most_common = Counter(predictions).most_common(1)[0][0]
        avg_confidence = sum(confidences) / len(confidences)
        print(f"\n=== GENEL SONUÇ ===")
        print(f"En yaygın tahmin: {most_common}")
        print(f"Ortalama güven skoru: {avg_confidence:.3f}")
        
        # Tahmin dağılımı
        prediction_dist = Counter(predictions)
        print(f"Tahmin dağılımı: {dict(prediction_dist)}")

# Eğitim döngüsü
current_loss = 0
all_losses = []
plot_steps, print_steps = 1000, 5000
n_iters = 50000  # Daha az iterasyon (daha karmaşık model)

print("Model eğitiliyor...")
for i in range(n_iters):
    category, line, category_tensor, line_tensor = random_training_example(category_lines, all_categories)
    
    # Uzun metin simülasyonu için mevcut satırı tekrarla
    if len(line) < 50:
        line = line * 3  # Kısa metinleri uzat
        line_tensor = text_processor.text_to_tensor(line)
    
    output, loss = train_enhanced(line_tensor, category_tensor)
    current_loss += loss

    if (i+1) % plot_steps == 0:
        all_losses.append(current_loss / plot_steps)
        current_loss = 0

    if (i+1) % print_steps == 0:
        guess = category_from_output(output)
        correct = "CORRECT" if guess == category else f"WRONG({category})"
        print(f"{i} {i/n_iters*100:.1f}% {loss:.4f} {line[:50]}... / {guess} {correct}")

print("Eğitim tamamlandı!")

# Test fonksiyonu
def test_long_texts():
    """Uzun metinlerle test"""
    test_texts = [
        "Bu çok uzun bir metin örneği. Türkiye'nin farklı şehirlerinden bahsediyoruz. İstanbul, Ankara, İzmir gibi büyük şehirler var. Ayrıca Antalya, Bursa, Adana gibi önemli şehirler de mevcut.",
        "Almanya'nın farklı bölgeleri hakkında konuşuyoruz. Berlin, Münih, Hamburg gibi büyük şehirler var. Frankfurt, Köln, Stuttgart gibi önemli şehirler de bulunuyor.",
        "Fransa'nın güzel şehirleri hakkında bilgi veriyoruz. Paris, Lyon, Marseille gibi büyük şehirler var. Nice, Toulouse, Nantes gibi önemli şehirler de mevcut."
    ]
    
    for text in test_texts:
        analyze_long_text(text)

# Ana döngü
print("\n=== GELİŞMİŞ METİN ANALİZ SİSTEMİ ===")
print("Komutlar:")
print("- 'test': Uzun metinlerle test yap")
print("- 'quit': Çıkış")

while True:
    command = input("\nKomut: ").strip().lower()
    
    if command == "quit":
        break
    elif command == "test":
        test_long_texts()
    else:
        # Normal tahmin
        predict_enhanced(command)