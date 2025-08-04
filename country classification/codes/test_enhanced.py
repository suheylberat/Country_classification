#!/usr/bin/env python3
"""
Geliştirilmiş RNN Model Test
"""

import torch
import torch.nn as nn
from enhanced_st import load_data, TextAnalyzer, create_synthetic_long_texts

def test_data_loading():
    """Veri yükleme testi"""
    print("=== VERİ YÜKLEME TESTİ ===")
    
    try:
        category_lines, all_categories = load_data()
        print(f"Kategori sayısı: {len(all_categories)}")
        print(f"Kategoriler: {all_categories}")
        
        # Her kategoriden bir örnek göster
        for category in all_categories[:3]:  # İlk 3 kategori
            if category in category_lines:
                sample = category_lines[category][0] if category_lines[category] else "Boş"
                print(f"{category}: {sample}")
        
        return True
    except Exception as e:
        print(f"Veri yükleme hatası: {e}")
        return False

def test_text_analyzer():
    """Metin analizi testi"""
    print("\n=== METİN ANALİZİ TESTİ ===")
    
    analyzer = TextAnalyzer()
    
    test_text = "Türkiye'nin en büyük şehri İstanbul'dur. Bu şehir hem Avrupa hem de Asya kıtalarında yer almaktadır."
    
    # Yapı analizi
    structure = analyzer.analyze_text_structure(test_text)
    print(f"Metin yapısı: {structure}")
    
    # Anahtar kelimeler
    keywords = analyzer.extract_keywords(test_text, top_k=5)
    print(f"Anahtar kelimeler: {keywords}")
    
    # Okunabilirlik
    readability = analyzer.calculate_readability(test_text)
    print(f"Okunabilirlik skoru: {readability:.1f}")
    
    # Dil kalıpları
    language_patterns = analyzer.detect_language_patterns(test_text)
    print(f"Dil kalıpları: {language_patterns}")

def test_synthetic_data():
    """Sentetik veri testi"""
    print("\n=== SENTETİK VERİ TESTİ ===")
    
    try:
        category_lines, all_categories = load_data()
        synthetic_texts = create_synthetic_long_texts(category_lines, all_categories, num_samples_per_category=2)
        
        print(f"Oluşturulan kategori sayısı: {len(synthetic_texts)}")
        
        # Her kategoriden bir örnek göster
        for category in list(synthetic_texts.keys())[:3]:  # İlk 3 kategori
            if synthetic_texts[category]:
                sample_text = synthetic_texts[category][0]
                print(f"\n{category}: {sample_text[:100]}...")
        
        return True
    except Exception as e:
        print(f"Sentetik veri oluşturma hatası: {e}")
        return False

def test_model_creation():
    """Model oluşturma testi"""
    print("\n=== MODEL OLUŞTURMA TESTİ ===")
    
    try:
        from enhanced_rnn import EnhancedRNN, TextProcessor
        
        # Model parametreleri
        input_size = 57  # ALL_LETTERS boyutu
        hidden_size = 128
        output_size = 12  # Kategori sayısı
        num_layers = 2
        dropout = 0.3
        
        # Model oluştur
        model = EnhancedRNN(input_size, hidden_size, output_size, num_layers, dropout)
        print(f"Model oluşturuldu: {type(model)}")
        
        # Text processor oluştur
        processor = TextProcessor()
        print(f"Text processor oluşturuldu: {type(processor)}")
        
        # Test tensörü oluştur
        test_text = "Test metni"
        tensor = processor.text_to_tensor(test_text)
        print(f"Test tensörü boyutu: {tensor.shape}")
        
        return True
    except Exception as e:
        print(f"Model oluşturma hatası: {e}")
        return False

def main():
    """Ana test fonksiyonu"""
    print("GELİŞTİRİLMİŞ RNN MODEL TEST")
    print("=" * 50)
    
    # Testleri çalıştır
    tests = [
        ("Veri Yükleme", test_data_loading),
        ("Metin Analizi", test_text_analyzer),
        ("Sentetik Veri", test_synthetic_data),
        ("Model Oluşturma", test_model_creation)
    ]
    
    results = []
    for test_name, test_func in tests:
        print(f"\n{test_name} testi başlıyor...")
        try:
            result = test_func()
            results.append((test_name, result))
            print(f"{test_name} testi: {'BAŞARILI' if result else 'BAŞARISIZ'}")
        except Exception as e:
            print(f"{test_name} testi hatası: {e}")
            results.append((test_name, False))
    
    # Sonuçları özetle
    print("\n" + "=" * 50)
    print("TEST SONUÇLARI:")
    for test_name, result in results:
        status = "✓ BAŞARILI" if result else "✗ BAŞARISIZ"
        print(f"{test_name}: {status}")
    
    successful_tests = sum(1 for _, result in results if result)
    total_tests = len(results)
    print(f"\nToplam: {successful_tests}/{total_tests} test başarılı")

if __name__ == "__main__":
    main()