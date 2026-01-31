"""
السكريبت الرئيسي للتدريب الاحترافي
نظام تدريب كامل لنموذج MatMul-Free LM على بيانات عربية
"""

import os
import sys
import torch
import warnings
warnings.filterwarnings('ignore')

# إضافة المسارات
sys.path.append('/content/matmulfreellm')
sys.path.append('/content/google_colab')

from train_config import MatMulFreeTrainingConfig
from data_preparation import ArabicDataPreparator
from professional_tokenizer import ProfessionalArabicTokenizer
from matmulfree_trainer import MatMulFreeTrainer, ArabicTextDataset

def main():
    """الدالة الرئيسية للتدريب"""
    
    print("="*100)
    print("🚀 نظام تدريب احترافي لنموذج MatMul-Free LM على اللغة العربية")
    print("="*100)
    
    # ==========================================
    # المرحلة 1: إعداد البيئة
    # ==========================================
    
    print("\n📦 المرحلة 1: إعداد البيئة...")
    
    # تثبيت المكتبات المطلوبة
    print("🔧 تثبيت المكتبات...")
    os.system("pip install -q sentencepiece transformers datasets accelerate")
    
    # إعداد التكوين
    config = MatMulFreeTrainingConfig(
        # معمارية النموذج
        vocab_size=50000,
        hidden_size=1024,
        num_hidden_layers=24,
        num_attention_heads=16,
        intermediate_size=4096,
        max_position_embeddings=2048,
        
        # إعدادات التدريب
        learning_rate=3e-4,
        num_train_epochs=10,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=32,
        
        # تحسينات
        use_mixed_precision=True,
        use_gradient_checkpointing=True,
        
        # مسارات الحفظ
        output_dir="/content/matmulfree_arabic_trained",
        logging_dir="/content/logs"
    )
    
    print("✅ تم إعداد التكوين")
    
    # ==========================================
    # المرحلة 2: تحضير البيانات
    # ==========================================
    
    print("\n📚 المرحلة 2: تحضير البيانات...")
    
    # إنشاء محضر البيانات
    data_preparator = ArabicDataPreparator(
        output_dir="/content/arabic_data"
    )
    
    # استخراج من ويكيبيديا
    wiki_file = "/content/arwiki-latest-pages-articles.xml.bz2"
    
    if os.path.exists(wiki_file):
        print(f"📖 استخراج من ويكيبيديا...")
        documents = data_preparator.extract_wikipedia(
            wiki_file,
            max_documents=100000
        )
    else:
        print("⚠️ ملف ويكيبيديا غير موجود!")
        print("📥 يرجى تحميل ملف ويكيبيديا العربية:")
        print("   wget https://dumps.wikimedia.org/arwiki/latest/arwiki-latest-pages-articles.xml.bz2")
        return
    
    # تحضير البيانات للتدريب
    data_splits = data_preparator.prepare_training_data(
        documents,
        train_ratio=0.95,
        shuffle=True
    )
    
    train_texts = data_splits['train']
    val_texts = data_splits['validation']
    
    print(f"✅ تم تحضير البيانات:")
    print(f"   • التدريب: {len(train_texts):,} مستند")
    print(f"   • التحقق: {len(val_texts):,} مستند")
    
    # ==========================================
    # المرحلة 3: بناء Tokenizer
    # ==========================================
    
    print("\n🔤 المرحلة 3: بناء Tokenizer...")
    
    # إنشاء Tokenizer
    tokenizer = ProfessionalArabicTokenizer(
        vocab_size=config.vocab_size,
        model_type="bpe"
    )
    
    # تدريب Tokenizer
    train_file = "/content/arabic_data/train.txt"
    
    tokenizer.train_sentencepiece(
        input_files=[train_file],
        model_prefix="arabic_matmulfree"
    )
    
    # اختبار Tokenizer
    tokenizer.test_tokenizer()
    
    # حفظ Tokenizer
    tokenizer.save_pretrained("/content/arabic_tokenizer")
    
    print("✅ تم بناء وحفظ Tokenizer")
    
    # ==========================================
    # المرحلة 4: إنشاء مجموعات البيانات
    # ==========================================
    
    print("\n📊 المرحلة 4: إنشاء مجموعات البيانات...")
    
    # إنشاء مجموعة بيانات التدريب
    train_dataset = ArabicTextDataset(
        texts=train_texts[:50000],  # استخدام 50k للتدريب السريع
        tokenizer=tokenizer,
        max_length=config.max_seq_length,
        stride=512
    )
    
    # إنشاء مجموعة بيانات التحقق
    eval_dataset = ArabicTextDataset(
        texts=val_texts[:5000],  # استخدام 5k للتحقق
        tokenizer=tokenizer,
        max_length=config.max_seq_length,
        stride=512
    )
    
    print(f"✅ تم إنشاء مجموعات البيانات:")
    print(f"   • أمثلة التدريب: {len(train_dataset):,}")
    print(f"   • أمثلة التحقق: {len(eval_dataset):,}")
    
    # ==========================================
    # المرحلة 5: إنشاء المدرب
    # ==========================================
    
    print("\n🤖 المرحلة 5: إنشاء المدرب...")
    
    trainer = MatMulFreeTrainer(
        config=config,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        output_dir=config.output_dir
    )
    
    print("✅ المدرب جاهز للتدريب")
    
    # ==========================================
    # المرحلة 6: التدريب
    # ==========================================
    
    print("\n🔥 المرحلة 6: بدء التدريب...")
    
    # بدء التدريب
    trainer.train()
    
    # ==========================================
    # المرحلة 7: الاختبار
    # ==========================================
    
    print("\n🧪 المرحلة 7: اختبار النموذج...")
    
    test_prompts = [
        "اللغة العربية",
        "الذكاء الاصطناعي",
        "التعلم العميق",
        "التكنولوجيا الحديثة",
        "العلوم والمعرفة"
    ]
    
    print("\n📝 عينات من التوليد:")
    print("="*80)
    
    for prompt in test_prompts:
        generated = trainer.generate_sample(
            prompt=prompt,
            max_length=80,
            temperature=0.8,
            top_k=40
        )
        
        print(f"\n🔹 المطالبة: {prompt}")
        print(f"🤖 الناتج: {generated}")
        print("-"*80)
    
    # ==========================================
    # المرحلة 8: النتائج النهائية
    # ==========================================
    
    print("\n" + "="*100)
    print("🏆 اكتمل التدريب بنجاح!")
    print("="*100)
    
    print(f"\n📊 ملخص النتائج:")
    print(f"   • النموذج المحفوظ: {config.output_dir}/final_model")
    print(f"   • Tokenizer المحفوظ: /content/arabic_tokenizer")
    print(f"   • أفضل خسارة تحقق: {trainer.best_eval_loss:.4f}")
    print(f"   • إجمالي الخطوات: {trainer.global_step:,}")
    
    if trainer.training_history['perplexity']:
        final_perplexity = trainer.training_history['perplexity'][-1]
        print(f"   • Perplexity النهائي: {final_perplexity:.2f}")
    
    print(f"\n🚀 النموذج جاهز للاستخدام!")
    print(f"   يمكنك تحميله باستخدام:")
    print(f"   from mmfreelm.models import HGRNBitForCausalLM")
    print(f"   model = HGRNBitForCausalLM.from_pretrained('{config.output_dir}/final_model')")
    
    print("\n" + "="*100)

if __name__ == "__main__":
    main()
