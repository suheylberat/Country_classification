#!/usr/bin/env python3
"""
Uzun Metin Analizi Demo
Bu dosya, mevcut isim analizi kodunu uzun metinler için nasıl kullanacağınızı gösterir.
"""

import torch
import torch.nn as nn
from enhanced_st import TextAnalyzer, create_synthetic_long_texts, load_data
from text_analyzer import TextAnalyzer as AdvancedTextAnalyzer

def demo_basic_text_analysis():
    """Temel metin analizi demo"""
    print("=== TEMEL METİN ANALİZİ DEMO ===")
    
    analyzer = TextAnalyzer()
    
    # Örnek uzun metinler
    sample_texts = [
        "Türkiye'nin en büyük şehri İstanbul'dur. Bu şehir hem Avrupa hem de Asya kıtalarında yer almaktadır. İstanbul, tarihi ve kültürel zenginlikleriyle dünya çapında tanınmaktadır. Boğaziçi Köprüsü ve Ayasofya gibi önemli yapılar bu şehirde bulunmaktadır.",
        
        "Almanya'nın başkenti Berlin'dir. Bu ülke Avrupa'nın en güçlü ekonomilerinden birine sahiptir. Berlin, tarihi Brandenburg Kapısı ve Reichstag binası ile ünlüdür. Almanya, otomotiv ve teknoloji alanlarında dünya liderlerinden biridir.",
        
        "Fransa'nın başkenti Paris'tir. Bu şehir moda, sanat ve kültürün merkezi olarak bilinmektedir. Eyfel Kulesi, Louvre Müzesi ve Notre Dame Katedrali gibi dünya çapında tanınan yapılar Paris'te yer almaktadır."
    ]
    
    for i, text in enumerate(sample_texts, 1):
        print(f"\n--- ÖRNEK {i} ---")
        print(f"Metin: {text[:100]}...")
        
        # Metin yapısı analizi
        structure = analyzer.analyze_text_structure(text)
        print(f"Karakter sayısı: {structure['char_count']}")
        print(f"Kelime sayısı: {structure['word_count']}")
        print(f"Cümle sayısı: {structure['sentence_count']}")
        print(f"Ortalama cümle uzunluğu: {structure['avg_sentence_length']:.1f}")
        print(f"Ortalama kelime uzunluğu: {structure['avg_word_length']:.1f}")
        
        # Anahtar kelimeler
        keywords = analyzer.extract_keywords(text, top_k=5)
        print(f"Anahtar kelimeler: {keywords}")
        
        # Okunabilirlik
        readability = analyzer.calculate_readability(text)
        print(f"Okunabilirlik skoru: {readability:.1f}")
        
        # Dil kalıpları
        language_patterns = analyzer.detect_language_patterns(text)
        print(f"Dil kalıpları: {language_patterns}")

def demo_advanced_text_analysis():
    """Gelişmiş metin analizi demo"""
    print("\n=== GELİŞMİŞ METİN ANALİZİ DEMO ===")
    
    analyzer = AdvancedTextAnalyzer()
    
    # Örnek metinler
    sample_texts = [
        "Bu harika bir gün! Her şey çok güzel ve mutluyum. Hayat bazen böyle güzel anlar yaşatıyor insana.",
        "Bu berbat bir deneyimdi. Hiç beğenmedim ve çok üzgünüm. Keşke hiç başlamasaydım bu işe.",
        "Bugün hava normal. Ne iyi ne kötü, sadece sıradan bir gün. Rutin işler yapıyorum."
    ]
    
    # Kelime hazinesi oluştur
    analyzer.build_vocabulary(sample_texts)
    
    for i, text in enumerate(sample_texts, 1):
        print(f"\n--- ÖRNEK {i} ---")
        print(f"Metin: {text}")
        
        # Duygu analizi
        sentiment = analyzer.analyze_sentiment(text)
        print(f"Duygu: {sentiment}")
        
        # Anahtar kelimeler
        keywords = analyzer.extract_keywords(text)
        print(f"Anahtar kelimeler: {keywords}")
        
        # Okunabilirlik
        readability = analyzer.calculate_readability(text)
        print(f"Okunabilirlik: {readability:.1f}")
        
        # Yapı analizi
        structure = analyzer.analyze_text_structure(text)
        print(f"Yapı analizi: {structure}")
        
        # Özet
        summary = analyzer.generate_summary(text)
        print(f"Özet: {summary}")

def demo_synthetic_data():
    """Sentetik veri oluşturma demo"""
    print("\n=== SENTETİK VERİ DEMO ===")
    
    # Veri yükle
    category_lines, all_categories = load_data()
    
    # Sentetik uzun metinler oluştur
    synthetic_texts = create_synthetic_long_texts(category_lines, all_categories, num_samples_per_category=3)
    
    print(f"Oluşturulan kategori sayısı: {len(synthetic_texts)}")
    
    # Her kategoriden bir örnek göster
    for category in list(synthetic_texts.keys())[:5]:  # İlk 5 kategori
        if synthetic_texts[category]:
            sample_text = synthetic_texts[category][0]
            print(f"\n--- {category} ---")
            print(f"Örnek metin: {sample_text[:150]}...")
            
            # Metin analizi
            analyzer = TextAnalyzer()
            structure = analyzer.analyze_text_structure(sample_text)
            print(f"Kelime sayısı: {structure['word_count']}")
            print(f"Cümle sayısı: {structure['sentence_count']}")

def demo_text_classification():
    """Metin sınıflandırma demo"""
    print("\n=== METİN SINIFLANDIRMA DEMO ===")
    
    # Basit sınıflandırma örneği
    categories = ['Teknoloji', 'Spor', 'Politika', 'Sanat']
    
    sample_texts = [
        ("Teknoloji", "Yapay zeka ve makine öğrenmesi alanında büyük gelişmeler yaşanıyor. Yeni algoritmalar ve derin öğrenme teknikleri sayesinde bilgisayarlar artık insan benzeri düşünme yeteneklerine sahip oluyor."),
        ("Spor", "Futbol maçında harika bir performans sergilendi. Oyuncular müthiş gol atışları yaptı ve seyirciler tribünlerde coşkuyla tezahürat yaptı."),
        ("Politika", "Hükümet yeni ekonomik reform paketini açıkladı. Bu paket vatandaşların yaşam standartlarını iyileştirmeyi hedefliyor."),
        ("Sanat", "Yeni açılan sanat galerisinde çağdaş sanat eserleri sergileniyor. Ressamlar modern teknikler kullanarak etkileyici tablolar yaratıyor.")
    ]
    
    print("Metin sınıflandırma örnekleri:")
    for category, text in sample_texts:
        print(f"\nKategori: {category}")
        print(f"Metin: {text[:100]}...")
        
        # Basit anahtar kelime tabanlı sınıflandırma
        keywords = {
            'Teknoloji': ['yapay zeka', 'teknoloji', 'bilgisayar', 'algoritma', 'makine'],
            'Spor': ['futbol', 'maç', 'gol', 'oyuncu', 'spor'],
            'Politika': ['hükümet', 'ekonomi', 'reform', 'politika', 'vatandaş'],
            'Sanat': ['sanat', 'galeri', 'ressam', 'tablo', 'çağdaş']
        }
        
        text_lower = text.lower()
        scores = {}
        for cat, words in keywords.items():
            score = sum(1 for word in words if word in text_lower)
            scores[cat] = score
        
        predicted_category = max(scores, key=scores.get)
        confidence = max(scores.values()) / len(keywords[predicted_category])
        
        print(f"Tahmin: {predicted_category}")
        print(f"Güven skoru: {confidence:.2f}")

def main():
    """Ana demo fonksiyonu"""
    print("UZUN METİN ANALİZİ DEMO")
    print("=" * 50)
    
    try:
        # Temel analiz
        demo_basic_text_analysis()
        
        # Gelişmiş analiz
        demo_advanced_text_analysis()
        
        # Sentetik veri
        demo_synthetic_data()
        
        # Sınıflandırma
        demo_text_classification()
        
        print("\n" + "=" * 50)
        print("DEMO TAMAMLANDI!")
        print("\nBu demo, mevcut isim analizi kodunuzu uzun metinler için nasıl kullanacağınızı gösterir.")
        print("Ana değişiklikler:")
        print("1. LSTM kullanımı (uzun metinler için daha iyi)")
        print("2. Metin ön işleme ve tokenization")
        print("3. Duygu analizi ve anahtar kelime çıkarma")
        print("4. Okunabilirlik hesaplama")
        print("5. Metin yapısı analizi")
        
    except Exception as e:
        print(f"Demo sırasında hata oluştu: {e}")

if __name__ == "__main__":
    main()