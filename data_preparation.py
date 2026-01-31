"""
نظام تحضير البيانات الاحترافي
يدعم مصادر متعددة: Wikipedia, Common Crawl, OSCAR, etc.
"""

import os
import re
import json
import bz2
import gzip
from typing import List, Dict, Optional
from tqdm.auto import tqdm
import multiprocessing as mp
from pathlib import Path

class ArabicDataPreparator:
    """محضر بيانات عربية احترافي"""
    
    def __init__(self, output_dir: str = "/content/arabic_data"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # إحصائيات
        self.stats = {
            'total_documents': 0,
            'total_tokens': 0,
            'total_chars': 0,
            'sources': {}
        }
    
    def extract_wikipedia(self, 
                         wiki_file: str,
                         max_documents: int = 100000) -> List[str]:
        """استخراج احترافي من ويكيبيديا"""
        
        print(f"📖 استخراج من ويكيبيديا: {wiki_file}")
        
        if not os.path.exists(wiki_file):
            raise FileNotFoundError(f"ملف ويكيبيديا غير موجود: {wiki_file}")
        
        documents = []
        
        with bz2.open(wiki_file, 'rt', encoding='utf-8', errors='ignore') as f:
            buffer = ""
            page_count = 0
            
            for line in tqdm(f, desc="قراءة ويكيبيديا"):
                buffer += line
                
                if '</page>' in buffer:
                    # استخراج الصفحة
                    page_match = re.search(
                        r'<page>(.*?)</page>', 
                        buffer, 
                        re.DOTALL
                    )
                    
                    if page_match:
                        page_content = page_match.group(1)
                        
                        # استخراج النص
                        text = self._extract_wiki_text(page_content)
                        
                        if text and len(text) > 200:
                            documents.append(text)
                            page_count += 1
                        
                        if page_count >= max_documents:
                            break
                    
                    buffer = buffer[buffer.find('</page>') + 7:]
        
        print(f"✅ تم استخراج {len(documents):,} مستند من ويكيبيديا")
        self.stats['sources']['wikipedia'] = len(documents)
        
        return documents
    
    def _extract_wiki_text(self, page_content: str) -> Optional[str]:
        """استخراج وتنظيف نص ويكيبيديا"""
        
        # استخراج النص
        text_match = re.search(
            r'<text[^>]*>(.*?)</text>', 
            page_content, 
            re.DOTALL
        )
        
        if not text_match:
            return None
        
        text = text_match.group(1)
        
        # تخطي التحويلات
        if any(marker in text[:100].lower() for marker in 
              ['#redirect', '#تحويل', '#re-direct']):
            return None
        
        # تنظيف شامل
        text = self._clean_wiki_markup(text)
        
        # فحص الجودة
        if not self._is_high_quality_arabic(text):
            return None
        
        return text
    
    def _clean_wiki_markup(self, text: str) -> str:
        """تنظيف متقدم لتنسيق ويكي"""
        
        # إزالة القوالب المتداخلة
        while '{{' in text:
            text = re.sub(r'\{\{[^{}]*\}\}', '', text)
            if text.count('{{') == text.count('}}'):
                break
        
        # معالجة الروابط
        text = re.sub(r'\[\[([^\[\]|]+)\|([^\[\]]+)\]\]', r'\2', text)
        text = re.sub(r'\[\[([^\[\]]+)\]\]', r'\1', text)
        
        # إزالة المراجع والوسوم
        text = re.sub(r'<ref[^>]*>.*?</ref>', '', text, flags=re.DOTALL)
        text = re.sub(r'<[^>]+>', '', text)
        text = re.sub(r'<!--.*?-->', '', text, flags=re.DOTALL)
        
        # إزالة العناوين
        text = re.sub(r'==+\s*[^=]+\s*==+', '', text)
        text = re.sub(r"'{2,}", '', text)
        
        # تنظيف المسافات
        text = re.sub(r'\s+', ' ', text)
        text = text.strip()
        
        return text
    
    def _is_high_quality_arabic(self, text: str, 
                                min_length: int = 200,
                                min_arabic_ratio: float = 0.7) -> bool:
        """فحص جودة النص العربي"""
        
        if len(text) < min_length:
            return False
        
        # حساب نسبة الحروف العربية
        arabic_chars = sum(1 for c in text if '\u0600' <= c <= '\u06FF')
        total_chars = len(text)
        
        if total_chars == 0:
            return False
        
        arabic_ratio = arabic_chars / total_chars
        
        if arabic_ratio < min_arabic_ratio:
            return False
        
        # فحص عدد الكلمات
        words = text.split()
        if len(words) < 30:
            return False
        
        # فحص التنوع (عدم التكرار المفرط)
        unique_words = len(set(words))
        if unique_words / len(words) < 0.3:
            return False
        
        return True
    
    def load_oscar_dataset(self, oscar_path: str, 
                          max_documents: int = 50000) -> List[str]:
        """تحميل من OSCAR dataset"""
        
        print(f"📚 تحميل من OSCAR: {oscar_path}")
        
        documents = []
        
        if oscar_path.endswith('.gz'):
            opener = gzip.open
        else:
            opener = open
        
        with opener(oscar_path, 'rt', encoding='utf-8') as f:
            for line in tqdm(f, desc="قراءة OSCAR", total=max_documents):
                try:
                    data = json.loads(line)
                    text = data.get('text', '')
                    
                    if self._is_high_quality_arabic(text):
                        documents.append(text)
                    
                    if len(documents) >= max_documents:
                        break
                
                except json.JSONDecodeError:
                    continue
        
        print(f"✅ تم تحميل {len(documents):,} مستند من OSCAR")
        self.stats['sources']['oscar'] = len(documents)
        
        return documents
    
    def prepare_training_data(self, 
                            documents: List[str],
                            train_ratio: float = 0.95,
                            shuffle: bool = True) -> Dict[str, List[str]]:
        """تحضير البيانات للتدريب"""
        
        print(f"\n📊 تحضير {len(documents):,} مستند للتدريب...")
        
        # خلط البيانات
        if shuffle:
            import random
            random.shuffle(documents)
        
        # تقسيم البيانات
        split_idx = int(len(documents) * train_ratio)
        train_docs = documents[:split_idx]
        val_docs = documents[split_idx:]
        
        # حفظ البيانات
        train_file = self.output_dir / "train.txt"
        val_file = self.output_dir / "validation.txt"
        
        self._save_documents(train_docs, train_file)
        self._save_documents(val_docs, val_file)
        
        # تحديث الإحصائيات
        self.stats['total_documents'] = len(documents)
        self.stats['train_documents'] = len(train_docs)
        self.stats['val_documents'] = len(val_docs)
        
        # حساب الرموز
        total_tokens = sum(len(doc.split()) for doc in documents)
        self.stats['total_tokens'] = total_tokens
        self.stats['total_chars'] = sum(len(doc) for doc in documents)
        
        print(f"\n✅ تم تحضير البيانات:")
        print(f"   • التدريب: {len(train_docs):,} مستند")
        print(f"   • التحقق: {len(val_docs):,} مستند")
        print(f"   • إجمالي الرموز: {total_tokens:,}")
        
        # حفظ الإحصائيات
        stats_file = self.output_dir / "data_stats.json"
        with open(stats_file, 'w', encoding='utf-8') as f:
            json.dump(self.stats, f, indent=2, ensure_ascii=False)
        
        return {
            'train': train_docs,
            'validation': val_docs
        }
    
    def _save_documents(self, documents: List[str], filepath: Path):
        """حفظ المستندات في ملف"""
        
        with open(filepath, 'w', encoding='utf-8') as f:
            for doc in documents:
                # حفظ كل مستند في سطر واحد
                doc_clean = doc.replace('\n', ' ').strip()
                f.write(doc_clean + '\n')
        
        print(f"💾 تم حفظ {len(documents):,} مستند في {filepath}")
