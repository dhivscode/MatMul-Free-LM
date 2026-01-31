# دليل التدريب الاحترافي لنموذج MatMul-Free LM

## 🎯 نظرة عامة

هذا نظام تدريب احترافي كامل لنموذج MatMul-Free LM على اللغة العربية. النظام مصمم للعمل على Google Colab ويدعم:

- ✅ معمارية MatMul-Free LM الأصلية
- ✅ تقنية BitNet للأوزان الثلاثية (1.58-bit)
- ✅ HGRN (Hierarchical Gated RNN)
- ✅ تدريب على بيانات حقيقية (Wikipedia, OSCAR, etc.)
- ✅ Tokenizer احترافي (SentencePiece)
- ✅ Mixed Precision Training
- ✅ Gradient Checkpointing
- ✅ تحسينات الذاكرة

## 📋 المتطلبات

### 1. البيئة
- Google Colab (GPU: T4 أو أفضل)
- Python 3.8+
- CUDA 11.6+

### 2. المكتبات
```bash
pip install torch>=2.0.0
pip install triton>=2.2.0
pip install transformers
pip install sentencepiece
pip install datasets
pip install accelerate
```

### 3. البيانات
- ويكيبيديا العربية (arwiki-latest-pages-articles.xml.bz2)
- أو أي مصدر نصي عربي آخر

## 🚀 البدء السريع

### الخطوة 1: تحميل البيانات

```python
# في Google Colab
!wget https://dumps.wikimedia.org/arwiki/latest/arwiki-latest-pages-articles.xml.bz2
```

### الخطوة 2: استنساخ المشروع

```python
!git clone https://github.com/ridgerchu/matmulfreellm.git
%cd matmulfreellm
!pip install -e .
```

### الخطوة 3: تشغيل التدريب

```python
# نسخ ملفات التدريب
!cp /path/to/google_colab/*.py .

# تشغيل التدريب
!python main_training_script.py
```

## 📁 هيكل الملفات

```
google_colab/
├── train_config.py              # إعدادات التدريب
├── data_preparation.py          # تحضير البيانات
├── professional_tokenizer.py    # نظام Tokenizer
├── matmulfree_trainer.py        # نظام التدريب
├── main_training_script.py      # السكريبت الرئيسي
└── TRAINING_GUIDE.md           # هذا الدليل
```

## ⚙️ الإعدادات

### إعدادات النموذج

```python
config = MatMulFreeTrainingConfig(
    # معمارية النموذج
    vocab_size=50000,              # حجم المفردات
    hidden_size=1024,              # البعد المخفي
    num_hidden_layers=24,          # عدد الطبقات
    num_attention_heads=16,        # رؤوس الانتباه
    intermediate_size=4096,        # حجم FFN
    max_position_embeddings=2048,  # أقصى طول
    
    # إعدادات HGRN
    use_hgrn=True,
    expand_ratio=1,
    use_short_conv=True,
    conv_size=4,
    
    # إعدادات BitNet
    use_bitnet=True,
    weight_bits=1.58,
    activation_bits=8,
)
```

### إعدادات التدريب

```python
config = MatMulFreeTrainingConfig(
    # معدل التعلم
    learning_rate=3e-4,
    weight_decay=0.01,
    
    # الدفعات
    per_device_train_batch_size=2,
    gradient_accumulation_steps=32,
    
    # الدورات
    num_train_epochs=10,
    
    # التحسينات
    use_mixed_precision=True,
    use_gradient_checkpointing=True,
)
```

## 📊 مراحل التدريب

### المرحلة 1: تحضير البيانات

```python
from data_preparation import ArabicDataPreparator

preparator = ArabicDataPreparator()
documents = preparator.extract_wikipedia(
    "arwiki-latest-pages-articles.xml.bz2",
    max_documents=100000
)
```

### المرحلة 2: بناء Tokenizer

```python
from professional_tokenizer import ProfessionalArabicTokenizer

tokenizer = ProfessionalArabicTokenizer(vocab_size=50000)
tokenizer.train_sentencepiece(
    input_files=["train.txt"],
    model_prefix="arabic_sp"
)
```

### المرحلة 3: التدريب

```python
from matmulfree_trainer import MatMulFreeTrainer

trainer = MatMulFreeTrainer(
    config=config,
    tokenizer=tokenizer,
    train_dataset=train_dataset,
    eval_dataset=eval_dataset
)

trainer.train()
```

## 🎯 النتائج المتوقعة

### بعد 10 دورات تدريب:
- **Perplexity**: 10-15 (ممتاز)
- **حجم النموذج**: ~1.5 GB
- **سرعة التوليد**: 20-30 token/sec
- **جودة النصوص**: عالية جداً

## 💡 نصائح للتحسين

### 1. زيادة البيانات
```python
# استخدام مصادر متعددة
documents = []
documents += preparator.extract_wikipedia(...)
documents += preparator.load_oscar_dataset(...)
```

### 2. ضبط Hyperparameters
```python
# للنصوص الطويلة
config.max_position_embeddings = 4096

# للتدريب الأسرع
config.gradient_accumulation_steps = 16
```

### 3. استخدام Gradient Checkpointing
```python
config.use_gradient_checkpointing = True  # يوفر 40% من الذاكرة
```

## 🔧 استكشاف الأخطاء

### خطأ: Out of Memory

**الحل:**
```python
# تقليل حجم الدفعة
config.per_device_train_batch_size = 1

# زيادة gradient accumulation
config.gradient_accumulation_steps = 64

# تفعيل gradient checkpointing
config.use_gradient_checkpointing = True
```

### خطأ: Tokenizer لا يعمل

**الحل:**
```bash
pip install sentencepiece --upgrade
```

### خطأ: النموذج لا يتحسن

**الحل:**
```python
# تقليل معدل التعلم
config.learning_rate = 1e-4

# زيادة warmup
config.warmup_steps = 10000
```

## 📈 مراقبة التدريب

### استخدام TensorBoard

```python
# في Colab
%load_ext tensorboard
%tensorboard --logdir /content/logs
```

### عرض الإحصائيات

```python
import json

with open("training_history.json") as f:
    history = json.load(f)

print(f"أفضل Perplexity: {min(history['perplexity'])}")
```

## 🚀 استخدام النموذج المدرب

```python
from mmfreelm.models import HGRNBitForCausalLM
from transformers import AutoTokenizer

# تحميل النموذج
model = HGRNBitForCausalLM.from_pretrained(
    "/content/matmulfree_arabic_trained/final_model"
)

# تحميل Tokenizer
tokenizer = AutoTokenizer.from_pretrained(
    "/content/arabic_tokenizer"
)

# التوليد
prompt = "اللغة العربية"
inputs = tokenizer(prompt, return_tensors="pt")
outputs = model.generate(**inputs, max_length=100)
text = tokenizer.decode(outputs[0])

print(text)
```

## 📚 مصادر إضافية

- [MatMul-Free LM Paper](https://arxiv.org/abs/2406.02528)
- [HGRN Paper](https://arxiv.org/abs/2404.07904)
- [BitNet Paper](https://arxiv.org/abs/2310.11453)

## 🤝 المساهمة

لتحسين النظام:
1. Fork المشروع
2. أضف تحسيناتك
3. أرسل Pull Request

## 📝 الترخيص

MIT License - استخدم بحرية!

## ✉️ الدعم

للأسئلة والمساعدة:
- افتح Issue على GitHub
- راسلنا على البريد الإلكتروني

---

**ملاحظة**: هذا نظام تدريب احترافي مصمم للإنتاج. استخدمه بثقة! 🚀
