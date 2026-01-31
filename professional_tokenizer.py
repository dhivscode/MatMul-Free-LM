"""
نظام Tokenizer احترافي للغة العربية
يدعم BPE, WordPiece, SentencePiece
"""

import os
import json
from typing import List, Dict, Optional, Tuple
from pathlib import Path
from tqdm.auto import tqdm
from collections import Counter
import sentencepiece as spm

class ProfessionalArabicTokenizer:
    """Tokenizer عربي احترافي مع دعم متعدد"""
    
    def __init__(self, 
                 vocab_size: int = 50000,
                 model_type: str = "bpe",  # bpe, unigram, word, char
                 special_tokens: Optional[List[str]] = None):
        
        self.vocab_size = vocab_size
        self.model_type = model_type
        
        # الرموز الخاصة
        if special_tokens is None:
            self.special_tokens = [
                "<pad>", "<s>", "</s>", "<unk>", "<mask>",
                "<cls>", "<sep>", "<arabic>", "</arabic>"
            ]
        else:
            self.special_tokens = special_tokens
        
        self.vocab = {}
        self.inverse_vocab = {}
        self.sp_model = None
        
        # معرفات الرموز الخاصة
        self.pad_token_id = 0
        self.bos_token_id = 1
        self.eos_token_id = 2
        self.unk_token_id = 3
        self.mask_token_id = 4
    
    def train_sentencepiece(self, 
                           input_files: List[str],
                           model_prefix: str = "arabic_sp"):
        """تدريب SentencePiece tokenizer"""
        
        print(f"🔤 تدريب SentencePiece tokenizer...")
        print(f"   • حجم المفردات: {self.vocab_size}")
        print(f"   • نوع النموذج: {self.model_type}")
        
        # إعداد المعاملات
        train_args = {
            'input': ','.join(input_files),
            'model_prefix': model_prefix,
            'vocab_size': self.vocab_size,
            'model_type': self.model_type,
            'character_coverage': 0.9995,  # تغطية عالية للعربية
            'num_threads': os.cpu_count(),
            'split_by_unicode_script': True,
            'split_by_whitespace': True,
            'split_by_number': True,
            'remove_extra_whitespaces': True,
            'normalization_rule_name': 'nfkc',
            'user_defined_symbols': self.special_tokens,
            'unk_id': self.unk_token_id,
            'bos_id': self.bos_token_id,
            'eos_id': self.eos_token_id,
            'pad_id': self.pad_token_id,
        }
        
        # تدريب النموذج
        spm.SentencePieceTrainer.train(**train_args)
        
        # تحميل النموذج
        self.sp_model = spm.SentencePieceProcessor()
        self.sp_model.load(f"{model_prefix}.model")
        
        # بناء المفردات
        self._build_vocab_from_sp()
        
        print(f"✅ تم تدريب Tokenizer بنجاح!")
        print(f"   • حجم المفردات الفعلي: {len(self.vocab):,}")
        
        return self
    
    def _build_vocab_from_sp(self):
        """بناء المفردات من SentencePiece"""
        
        self.vocab = {}
        self.inverse_vocab = {}
        
        for idx in range(self.sp_model.get_piece_size()):
            piece = self.sp_model.id_to_piece(idx)
            self.vocab[piece] = idx
            self.inverse_vocab[idx] = piece
        
        print(f"📚 تم بناء مفردات بحجم {len(self.vocab):,}")
    
    def encode(self, 
              text: str,
              max_length: Optional[int] = None,
              add_special_tokens: bool = True,
              padding: bool = True,
              truncation: bool = True) -> Dict[str, List[int]]:
        """ترميز النص"""
        
        if self.sp_model is None:
            raise ValueError("يجب تدريب Tokenizer أولاً")
        
        # ترميز النص
        token_ids = self.sp_model.encode(text)
        
        # إضافة الرموز الخاصة
        if add_special_tokens:
            token_ids = [self.bos_token_id] + token_ids + [self.eos_token_id]
        
        # القطع
        if truncation and max_length and len(token_ids) > max_length:
            token_ids = token_ids[:max_length-1] + [self.eos_token_id]
        
        # الحشو
        attention_mask = [1] * len(token_ids)
        
        if padding and max_length:
            padding_length = max_length - len(token_ids)
            if padding_length > 0:
                token_ids = token_ids + [self.pad_token_id] * padding_length
                attention_mask = attention_mask + [0] * padding_length
        
        return {
            'input_ids': token_ids,
            'attention_mask': attention_mask
        }
    
    def decode(self, 
              token_ids: List[int],
              skip_special_tokens: bool = True) -> str:
        """فك ترميز الرموز"""
        
        if self.sp_model is None:
            raise ValueError("يجب تدريب Tokenizer أولاً")
        
        # إزالة الرموز الخاصة إذا لزم الأمر
        if skip_special_tokens:
            token_ids = [
                tid for tid in token_ids 
                if tid not in [self.pad_token_id, self.bos_token_id, 
                              self.eos_token_id, self.unk_token_id]
            ]
        
        # فك الترميز
        text = self.sp_model.decode(token_ids)
        
        return text
    
    def batch_encode(self,
                    texts: List[str],
                    max_length: Optional[int] = None,
                    **kwargs) -> Dict[str, List[List[int]]]:
        """ترميز دفعة من النصوص"""
        
        batch_encodings = {
            'input_ids': [],
            'attention_mask': []
        }
        
        for text in texts:
            encoding = self.encode(text, max_length=max_length, **kwargs)
            batch_encodings['input_ids'].append(encoding['input_ids'])
            batch_encodings['attention_mask'].append(encoding['attention_mask'])
        
        return batch_encodings
    
    def save_pretrained(self, save_directory: str):
        """حفظ Tokenizer"""
        
        save_path = Path(save_directory)
        save_path.mkdir(parents=True, exist_ok=True)
        
        # حفظ نموذج SentencePiece
        if self.sp_model:
            import shutil
            model_file = f"{save_directory}/sentencepiece.model"
            shutil.copy(f"arabic_sp.model", model_file)
        
        # حفظ التكوين
        config = {
            'vocab_size': self.vocab_size,
            'model_type': self.model_type,
            'special_tokens': self.special_tokens,
            'pad_token_id': self.pad_token_id,
            'bos_token_id': self.bos_token_id,
            'eos_token_id': self.eos_token_id,
            'unk_token_id': self.unk_token_id,
            'mask_token_id': self.mask_token_id,
        }
        
        config_file = save_path / "tokenizer_config.json"
        with open(config_file, 'w', encoding='utf-8') as f:
            json.dump(config, f, indent=2, ensure_ascii=False)
        
        # حفظ المفردات
        vocab_file = save_path / "vocab.json"
        with open(vocab_file, 'w', encoding='utf-8') as f:
            json.dump(self.vocab, f, indent=2, ensure_ascii=False)
        
        print(f"💾 تم حفظ Tokenizer في: {save_directory}")
    
    @classmethod
    def from_pretrained(cls, load_directory: str):
        """تحميل Tokenizer"""
        
        load_path = Path(load_directory)
        
        # تحميل التكوين
        config_file = load_path / "tokenizer_config.json"
        with open(config_file, 'r', encoding='utf-8') as f:
            config = json.load(f)
        
        # إنشاء Tokenizer
        tokenizer = cls(
            vocab_size=config['vocab_size'],
            model_type=config['model_type'],
            special_tokens=config['special_tokens']
        )
        
        # تحميل نموذج SentencePiece
        model_file = load_path / "sentencepiece.model"
        if model_file.exists():
            tokenizer.sp_model = spm.SentencePieceProcessor()
            tokenizer.sp_model.load(str(model_file))
            tokenizer._build_vocab_from_sp()
        
        # تحميل المفردات
        vocab_file = load_path / "vocab.json"
        with open(vocab_file, 'r', encoding='utf-8') as f:
            tokenizer.vocab = json.load(f)
            tokenizer.inverse_vocab = {int(v): k for k, v in tokenizer.vocab.items()}
        
        print(f"✅ تم تحميل Tokenizer من: {load_directory}")
        
        return tokenizer
    
    def get_vocab_size(self) -> int:
        """الحصول على حجم المفردات"""
        return len(self.vocab)
    
    def test_tokenizer(self, test_texts: Optional[List[str]] = None):
        """اختبار Tokenizer"""
        
        if test_texts is None:
            test_texts = [
                "اللغة العربية لغة جميلة وغنية بالمفردات",
                "الذكاء الاصطناعي يغير العالم بسرعة كبيرة",
                "التعلم العميق هو فرع من فروع الذكاء الاصطناعي"
            ]
        
        print("\n🧪 اختبار Tokenizer:")
        print("=" * 80)
        
        for i, text in enumerate(test_texts, 1):
            print(f"\nاختبار #{i}:")
            print(f"النص الأصلي: {text}")
            
            # الترميز
            encoding = self.encode(text, max_length=50)
            print(f"الرموز: {encoding['input_ids'][:20]}...")
            print(f"عدد الرموز: {len(encoding['input_ids'])}")
            
            # فك الترميز
            decoded = self.decode(encoding['input_ids'])
            print(f"فك الترميز: {decoded}")
            
            # التحقق من التطابق
            match = "✅" if text.strip() == decoded.strip() else "⚠️"
            print(f"التطابق: {match}")
        
        print("=" * 80)
