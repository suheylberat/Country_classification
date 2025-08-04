import torch 
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import re
import string
from collections import Counter
import matplotlib.pyplot as plt

class TextAnalyzer:
    def __init__(self, max_vocab_size=10000, max_length=500, embedding_dim=128, hidden_dim=256):
        self.max_vocab_size = max_vocab_size
        self.max_length = max_length
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.vocab = {}
        self.word_to_idx = {}
        self.idx_to_word = {}
        self.categories = []
        
    def preprocess_text(self, text):
        """Metni temizler ve tokenize eder"""
        # Küçük harfe çevir
        text = text.lower()
        # Noktalama işaretlerini kaldır
        text = re.sub(r'[^\w\s]', '', text)
        # Fazla boşlukları temizle
        text = re.sub(r'\s+', ' ', text).strip()
        # Kelimelere ayır
        words = text.split()
        return words
    
    def build_vocabulary(self, texts):
        """Metinlerden kelime hazinesi oluşturur"""
        word_counts = Counter()
        
        for text in texts:
            words = self.preprocess_text(text)
            word_counts.update(words)
        
        # En sık kullanılan kelimeleri al
        most_common = word_counts.most_common(self.max_vocab_size - 2)  # -2 for PAD and UNK
        
        # Kelime hazinesini oluştur
        self.word_to_idx = {'<PAD>': 0, '<UNK>': 1}
        self.idx_to_word = {0: '<PAD>', 1: '<UNK>'}
        
        for i, (word, _) in enumerate(most_common, 2):
            self.word_to_idx[word] = i
            self.idx_to_word[i] = word
            
        self.vocab_size = len(self.word_to_idx)
        print(f"Kelime hazinesi boyutu: {self.vocab_size}")
    
    def text_to_tensor(self, text):
        """Metni tensor'a çevirir"""
        words = self.preprocess_text(text)
        indices = []
        
        for word in words[:self.max_length]:
            if word in self.word_to_idx:
                indices.append(self.word_to_idx[word])
            else:
                indices.append(self.word_to_idx['<UNK>'])
        
        # Padding ekle
        while len(indices) < self.max_length:
            indices.append(self.word_to_idx['<PAD>'])
        
        return torch.tensor(indices, dtype=torch.long)
    
    def analyze_sentiment(self, text):
        """Metin duygu analizi yapar"""
        # Basit duygu analizi - gerçek uygulamada daha gelişmiş modeller kullanılabilir
        positive_words = ['güzel', 'harika', 'mükemmel', 'sevgi', 'mutlu', 'iyi', 'başarılı']
        negative_words = ['kötü', 'berbat', 'korkunç', 'nefret', 'üzgün', 'kötü', 'başarısız']
        
        words = self.preprocess_text(text)
        positive_count = sum(1 for word in words if word in positive_words)
        negative_count = sum(1 for word in words if word in negative_words)
        
        if positive_count > negative_count:
            return "Pozitif"
        elif negative_count > positive_count:
            return "Negatif"
        else:
            return "Nötr"
    
    def extract_keywords(self, text, top_k=10):
        """Metinden anahtar kelimeleri çıkarır"""
        words = self.preprocess_text(text)
        word_counts = Counter(words)
        
        # Stop words'leri filtrele
        stop_words = {'ve', 'veya', 'ile', 'için', 'bu', 'bir', 'da', 'de', 'mi', 'mu'}
        filtered_words = {word: count for word, count in word_counts.items() 
                         if word not in stop_words and len(word) > 2}
        
        return sorted(filtered_words.items(), key=lambda x: x[1], reverse=True)[:top_k]
    
    def calculate_readability(self, text):
        """Metin okunabilirlik skorunu hesaplar"""
        sentences = re.split(r'[.!?]+', text)
        words = self.preprocess_text(text)
        
        if len(sentences) == 0 or len(words) == 0:
            return 0
        
        avg_sentence_length = len(words) / len(sentences)
        avg_word_length = sum(len(word) for word in words) / len(words)
        
        # Basit okunabilirlik skoru
        readability_score = 100 - (avg_sentence_length * 0.5 + avg_word_length * 2)
        return max(0, min(100, readability_score))
    
    def analyze_text_structure(self, text):
        """Metin yapısını analiz eder"""
        sentences = re.split(r'[.!?]+', text)
        paragraphs = text.split('\n\n')
        words = self.preprocess_text(text)
        
        analysis = {
            'sentence_count': len(sentences),
            'paragraph_count': len(paragraphs),
            'word_count': len(words),
            'avg_sentence_length': len(words) / max(1, len(sentences)),
            'avg_paragraph_length': len(words) / max(1, len(paragraphs)),
            'readability_score': self.calculate_readability(text)
        }
        
        return analysis
    
    def generate_summary(self, text, max_sentences=3):
        """Metin özeti oluşturur"""
        sentences = re.split(r'[.!?]+', text)
        sentences = [s.strip() for s in sentences if s.strip()]
        
        # Basit özetleme - en uzun cümleleri seç
        sentence_scores = [(i, len(s.split())) for i, s in enumerate(sentences)]
        sentence_scores.sort(key=lambda x: x[1], reverse=True)
        
        selected_indices = sorted([i for i, _ in sentence_scores[:max_sentences]])
        summary = '. '.join([sentences[i] for i in selected_indices]) + '.'
        
        return summary

class LSTMTextClassifier(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_dim, num_classes, num_layers=2, dropout=0.3):
        super(LSTMTextClassifier, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.lstm = nn.LSTM(embedding_dim, hidden_dim, num_layers, 
                           batch_first=True, dropout=dropout if num_layers > 1 else 0)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim, num_classes)
        
    def forward(self, x):
        embedded = self.embedding(x)
        lstm_out, _ = self.lstm(embedded)
        # Son hidden state'i al
        last_hidden = lstm_out[:, -1, :]
        dropped = self.dropout(last_hidden)
        output = self.fc(dropped)
        return output

def train_text_classifier(model, train_data, train_labels, epochs=10, lr=0.001):
    """Metin sınıflandırıcısını eğitir"""
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    
    model.train()
    for epoch in range(epochs):
        total_loss = 0
        for i, (text_tensor, label) in enumerate(zip(train_data, train_labels)):
            optimizer.zero_grad()
            output = model(text_tensor.unsqueeze(0))
            loss = criterion(output, label.unsqueeze(0))
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            
        if (epoch + 1) % 5 == 0:
            print(f'Epoch [{epoch+1}/{epochs}], Loss: {total_loss/len(train_data):.4f}')

# Kullanım örneği
if __name__ == "__main__":
    analyzer = TextAnalyzer()
    
    # Örnek metinler
    sample_texts = [
        "Bu harika bir gün! Her şey çok güzel ve mutluyum.",
        "Bu berbat bir deneyimdi. Hiç beğenmedim ve çok üzgünüm.",
        "Bugün hava normal. Ne iyi ne kötü, sadece sıradan bir gün."
    ]
    
    # Kelime hazinesi oluştur
    analyzer.build_vocabulary(sample_texts)
    
    # Metin analizi
    for text in sample_texts:
        print(f"\nMetin: {text}")
        print(f"Duygu: {analyzer.analyze_sentiment(text)}")
        print(f"Anahtar kelimeler: {analyzer.extract_keywords(text)}")
        print(f"Okunabilirlik: {analyzer.calculate_readability(text):.1f}")
        print(f"Yapı analizi: {analyzer.analyze_text_structure(text)}")
        print(f"Özet: {analyzer.generate_summary(text)}")