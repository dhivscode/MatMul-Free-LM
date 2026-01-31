# ⚡ البدء السريع - 10 دقائق

## 🎯 الهدف
تدريب نموذج MatMul-Free LM على اللغة العربية في أقل من 10 دقائق!

---

## 📋 المتطلبات
- ✅ Google Colab (مجاني)
- ✅ اتصال إنترنت
- ✅ 10 دقائق من وقتك

---

## 🚀 الخطوات (نسخ ولصق فقط!)

### الخطوة 1: إعداد البيئة (دقيقتان)

```python
# في Google Colab - نسخ ولصق هذا الكود

# تحميل ويكيبيديا العربية
!wget -q https://dumps.wikimedia.org/arwiki/latest/arwiki-latest-pages-articles.xml.bz2

# استنساخ MatMul-Free LM
!git clone -q https://github.com/ridgerchu/matmulfreellm.git
%cd matmulfreellm

# تثبيت المكتبات
!pip install -q -e .
!pip install -q sentencepiece transformers datasets accelerate

print("✅ البيئة جاهزة!")
```

### الخطوة 2: نسخ ملفات التدريب (30 ثانية)

```python
# نسخ ملفات التدريب من مجلد google_colab
# (افترض أنك رفعتها إلى Google Drive)

from google.colab import drive
drive.mount('/content/drive')

!cp /content/drive/MyDrive/google_colab/*.py .

print("✅ الملفات جاهزة!")
```

### الخطوة 3: تشغيل التدريب (7 دقائق)

```python
# تشغيل السكريبت الرئيسي
!python main_training_script.py

# سيقوم بـ:
# 1. استخراج البيانات من ويكيبيديا
# 2. بناء Tokenizer
# 3. إنشاء النموذج
# 4. التدريب لدورة واحدة (سريع للاختبار)
# 5. حفظ النموذج

print("✅ التدريب اكتمل!")
```

---

## 🎨 اختبار النموذج

```python
# تحميل النموذج المدرب
from mmfreelm.models import HGRNBitForCausalLM
from transformers import AutoTokenizer

model = HGRNBitForCausalLM.from_pretrained(
    "/content/matmulfree_arabic_trained/final_model"
)
model = model.cuda()

tokenizer = AutoTokenizer.from_pretrained(
    "/content/arabic_tokenizer"
)

# توليد نص
prompt = "اللغة العربية"
inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
outputs = model.generate(**inputs, max_length=50)
text = tokenizer.decode(outputs[0])

print(f"🤖 الناتج: {text}")
```

---

## 🎯 النتيجة

بعد 10 دقائق، لديك:
- ✅ نموذج MatMul-Free LM مدرب
- ✅ Tokenizer عربي احترافي
- ✅ نظام توليد نصوص
- ✅ جاهز للاستخدام!

---

## 📈 الخطوات التالية

### للحصول على نتائج أفضل:

```python
# عدّل الإعدادات في train_config.py

config = MatMulFreeTrainingConfig(
    # زد عدد الدورات
    num_train_epochs=10,  # بدلاً من 1
    
    # زد حجم البيانات
    # استخدم max_documents=100000 بدلاً من 10000
    
    # زد حجم النموذج
    hidden_size=1024,  # بدلاً من 512
    num_hidden_layers=24,  # بدلاً من 12
)
```

---

## 🔧 حل المشاكل السريع

### مشكلة: Out of Memory
```python
# في train_config.py
config.per_device_train_batch_size = 1
config.gradient_accumulation_steps = 32
```

### مشكلة: ملف ويكيبيديا كبير جداً
```python
# في data_preparation.py
documents = preparator.extract_wikipedia(
    wiki_file,
    max_documents=10000  # ابدأ بـ 10K فقط
)
```

### مشكلة: التدريب بطيء
```python
# في train_config.py
config.use_mixed_precision = True
config.num_train_epochs = 1  # دورة واحدة للاختبار
```

---

## 📚 موارد إضافية

- **دليل كامل**: [TRAINING_GUIDE.md](TRAINING_GUIDE.md)
- **توثيق شامل**: [README_AR.md](README_AR.md)
- **مقارنة**: [comparison_guide.md](comparison_guide.md)

---

## 🎉 تهانينا!

أنت الآن لديك نموذج لغة عربي احترافي!

**الخطوة التالية**: جرّب توليد نصوص مختلفة واستمتع! 🚀

---

*وقت القراءة: دقيقتان | وقت التنفيذ: 10 دقائق*
