import io
import os 
import unicodedata
import string
import glob
import torch
import random
import re
from collections import Counter

ALL_LETTERS = string.ascii_letters + ".,;!?()[]{}:;\"'`~@#$%^&*+=|\\<>/ "
N_LETTERS = len(ALL_LETTERS)

def unicode_to_ascii(s):
    return ''.join(
        c for c in unicodedata.normalize('NFD',s)
        if unicodedata.category(c) != 'Mn'
        and c in ALL_LETTERS
    )

def load_data():
    category_lines = {}
    all_categories = []

    def find_files(path):
        return glob.glob(path)

    def read_lines(filename):
        lines = io.open(filename,encoding='utf-8').read().strip().split('\n')
        return [unicode_to_ascii(line) for line in lines]

    for filename in find_files('data/data/*.txt'):
        category = os.path.splitext(os.path.basename(filename))[0]
        all_categories.append(category)
    
        lines = read_lines(filename)
        category_lines[category] = lines 
    
    return category_lines, all_categories

def load_long_text_data():
    """Uzun metinler için veri yükleme"""
    category_lines, all_categories = load_data()
    
    # Uzun metinler oluştur
    long_category_lines = {}
    
    for category, lines in category_lines.items():
        long_texts = []
        
        # Mevcut satırları birleştirerek uzun metinler oluştur
        for i in range(0, len(lines), 5):  # 5'erli gruplar
            group = lines[i:i+5]
            if group:
                # Grup satırlarını birleştir
                long_text = " ".join(group)
                # Cümle yapısı ekle
                long_text = f"Bu {category} ülkesinin şehirleri: {long_text}. "
                long_text += f"{category} ülkesinde bu şehirler bulunmaktadır. "
                long_text += f"{category} ülkesinin önemli şehirleri arasında bu şehirler yer almaktadır."
                
                long_texts.append(long_text)
        
        long_category_lines[category] = long_texts
    
    return long_category_lines, all_categories

def letter_to_index(letter):
    return ALL_LETTERS.find(letter)

def lettor_to_tensor(letter):
    tensor = torch.zeros(1, N_LETTERS)
    tensor[0][letter_to_index(letter)] = 1
    return tensor

def line_to_tensor(line):
    tensor = torch.zeros(len(line), 1, N_LETTERS)
    for i, letter in enumerate(line):
        tensor[i][0][letter_to_index(letter)] = 1
    return tensor

def long_text_to_tensor(text, max_length=1000):
    """Uzun metni tensor'a çevirir"""
    # Metni temizle ve normalize et
    text = text.lower()
    text = ''.join(char for char in text if char in ALL_LETTERS)
    
    # Maksimum uzunluğa kırp
    if len(text) > max_length:
        text = text[:max_length]
    
    tensor = torch.zeros(len(text), 1, N_LETTERS)
    for i, letter in enumerate(text):
        tensor[i][0][letter_to_index(letter)] = 1
    return tensor

def random_training_example(category_lines, all_categories):
    def random_choice(a):
        random_idx = random.randint(0, len(a)-1)
        return a[random_idx] 
    
    category = random_choice(all_categories)
    line = random_choice(category_lines[category])
    category_tensor = torch.tensor([all_categories.index(category)], dtype= torch.long)
    line_tensor = line_to_tensor(line)
    return category,line, category_tensor, line_tensor

def random_long_training_example(category_lines, all_categories):
    """Uzun metinler için rastgele eğitim örneği"""
    def random_choice(a):
        random_idx = random.randint(0, len(a)-1)
        return a[random_idx] 
    
    category = random_choice(all_categories)
    text = random_choice(category_lines[category])
    category_tensor = torch.tensor([all_categories.index(category)], dtype= torch.long)
    text_tensor = long_text_to_tensor(text)
    return category, text, category_tensor, text_tensor

class TextAnalyzer:
    def __init__(self):
        self.stop_words = {'ve', 'veya', 'ile', 'için', 'bu', 'bir', 'da', 'de', 'mi', 'mu', 'the', 'and', 'or', 'for', 'in', 'on', 'at', 'to', 'of', 'a', 'an', 'is', 'are', 'was', 'were', 'be', 'been', 'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could', 'should', 'may', 'might', 'can', 'must', 'shall'}
    
    def analyze_text_structure(self, text):
        """Metin yapısını analiz eder"""
        sentences = re.split(r'[.!?]+', text)
        words = text.split()
        
        analysis = {
            'char_count': len(text),
            'word_count': len(words),
            'sentence_count': len([s for s in sentences if s.strip()]),
            'avg_sentence_length': len(words) / max(1, len(sentences)),
            'avg_word_length': sum(len(word) for word in words) / max(1, len(words)),
            'unique_words': len(set(words)),
            'vocabulary_diversity': len(set(words)) / max(1, len(words))
        }
        return analysis
    
    def extract_keywords(self, text, top_k=10):
        """Anahtar kelimeleri çıkarır"""
        words = text.lower().split()
        # Stop words'leri filtrele
        filtered_words = [word for word in words if word not in self.stop_words and len(word) > 2]
        word_counts = Counter(filtered_words)
        return word_counts.most_common(top_k)
    
    def calculate_readability(self, text):
        """Okunabilirlik skorunu hesaplar"""
        analysis = self.analyze_text_structure(text)
        
        # Flesch Reading Ease benzeri skor
        avg_sentence_length = analysis['avg_sentence_length']
        avg_word_length = analysis['avg_word_length']
        
        # Basit okunabilirlik skoru (0-100)
        readability = 100 - (avg_sentence_length * 0.5 + avg_word_length * 2)
        return max(0, min(100, readability))
    
    def detect_language_patterns(self, text):
        """Dil kalıplarını tespit eder"""
        patterns = {
            'turkish_indicators': ['ç', 'ğ', 'ı', 'ö', 'ş', 'ü'],
            'german_indicators': ['ä', 'ö', 'ü', 'ß'],
            'french_indicators': ['é', 'è', 'ê', 'ë', 'à', 'â', 'ô', 'ù', 'û', 'ç'],
            'spanish_indicators': ['ñ', 'á', 'é', 'í', 'ó', 'ú', 'ü'],
            'russian_indicators': ['а', 'б', 'в', 'г', 'д', 'е', 'ё', 'ж', 'з', 'и', 'й', 'к', 'л', 'м', 'н', 'о', 'п', 'р', 'с', 'т', 'у', 'ф', 'х', 'ц', 'ч', 'ш', 'щ', 'ъ', 'ы', 'ь', 'э', 'ю', 'я']
        }
        
        text_lower = text.lower()
        scores = {}
        
        for lang, indicators in patterns.items():
            score = sum(1 for char in indicators if char in text_lower)
            scores[lang] = score
        
        return scores

def create_synthetic_long_texts(category_lines, all_categories, num_samples_per_category=10):
    """Sentetik uzun metinler oluşturur"""
    long_texts = {}
    
    templates = [
        "Bu {country} ülkesinin önemli şehirleri arasında {cities} bulunmaktadır. {country} ülkesi bu şehirleriyle tanınmaktadır.",
        "{country} ülkesinde {cities} gibi önemli şehirler yer almaktadır. Bu şehirler {country} ülkesinin gelişimine katkı sağlamaktadır.",
        "{cities} şehirleri {country} ülkesinin en önemli yerleşim yerleridir. Bu şehirler {country} ülkesinin kültürel ve ekonomik merkezleridir."
    ]
    
    for category in all_categories:
        if category in category_lines:
            texts = []
            cities = category_lines[category]
            
            for _ in range(num_samples_per_category):
                # Rastgele şehir seç
                selected_cities = random.sample(cities, min(5, len(cities)))
                cities_text = ", ".join(selected_cities)
                
                # Template seç ve doldur
                template = random.choice(templates)
                long_text = template.format(country=category, cities=cities_text)
                
                texts.append(long_text)
            
            long_texts[category] = texts
    
    return long_texts

# Test fonksiyonu
if __name__ == "__main__":
    # Normal veri yükleme
    category_lines, all_categories = load_data()
    print(f"Normal kategori sayısı: {len(all_categories)}")
    
    # Uzun metin verisi oluştur
    long_category_lines, _ = load_long_text_data()
    print(f"Uzun metin kategori sayısı: {len(long_category_lines)}")
    
    # Sentetik uzun metinler oluştur
    synthetic_texts = create_synthetic_long_texts(category_lines, all_categories)
    print(f"Sentetik metin örnekleri oluşturuldu")
    
    # Metin analizi testi
    analyzer = TextAnalyzer()
    
    for category in list(synthetic_texts.keys())[:3]:  # İlk 3 kategori
        if synthetic_texts[category]:
            sample_text = synthetic_texts[category][0]
            print(f"\n=== {category} ÖRNEĞİ ===")
            print(f"Metin: {sample_text[:100]}...")
            
            analysis = analyzer.analyze_text_structure(sample_text)
            print(f"Yapı analizi: {analysis}")
            
            keywords = analyzer.extract_keywords(sample_text)
            print(f"Anahtar kelimeler: {keywords[:5]}")
            
            readability = analyzer.calculate_readability(sample_text)
            print(f"Okunabilirlik skoru: {readability:.1f}")
            
            language_patterns = analyzer.detect_language_patterns(sample_text)
            print(f"Dil kalıpları: {language_patterns}")