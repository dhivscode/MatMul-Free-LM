# 🚀 نظام تدريب احترافي لنموذج MatMul-Free LM على اللغة العربية

## 📖 نظرة عامة

نظام تدريب عالمي المستوى لنموذج MatMul-Free Language Model على اللغة العربية. مصمم بمعايير احترافية للحصول على أفضل النتائج.

### ✨ الميزات الرئيسية

- 🎯 **متوافق 100%** مع معمارية MatMul-Free LM الأصلية
- 🔥 **تقنية BitNet** للأوزان الثلاثية (1.58-bit weights)
- ⚡ **HGRN** (Hierarchical Gated RNN) للكفاءة العالية
- 📚 **بيانات حقيقية** من Wikipedia, OSCAR, Common Crawl
- 🔤 **Tokenizer احترافي** باستخدام SentencePiece
- 💾 **تحسينات الذاكرة** (Mixed Precision + Gradient Checkpointing)
- 📊 **مراقبة شاملة** مع TensorBoard
- 🎨 **توليد نصوص عالي الجودة**

## 🏗️ المعمارية

```
MatMul-Free LM Architecture:
├── Token Embedding (50K vocab)
├── Position Embedding (2048 max)
├── HGRN Layers (24 layers)
│   ├── BitNet Linear (1.58-bit weights)
│   ├── Gated Recurrent Unit
│   ├── Short Convolution (optional)
│   └── RMSNorm
├── Final LayerNorm
└── LM Head (tied weights)

Total Parameters: ~370M-1.3B (configurable)
Memory Footprint: ~1.5-4GB (FP16)
```

## 📦 التثبيت

### 1. المتطلبات الأساسية

```bash
# Python 3.8+
python --version

# CUDA 11.6+
nvcc --version
```

### 2. تثبيت المكتبات

```bash
# PyTorch
pip install torch>=2.0.0 torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# Triton (للتسريع)
pip install triton>=2.2.0

# مكتبات أخرى
pip install transformers datasets sentencepiece accelerate tensorboard
```

### 3. تثبيت MatMul-Free LM

```bash
git clone https://github.com/ridgerchu/matmulfreellm.git
cd matmulfreellm
pip install -e .
```

## 🎯 البدء السريع (5 دقائق)

### في Google Colab:

```python
# 1. تحميل البيانات
!wget https://dumps.wikimedia.org/arwiki/latest/arwiki-latest-pages-articles.xml.bz2

# 2. استنساخ المشروع
!git clone https://github.com/ridgerchu/matmulfreellm.git
%cd matmulfreellm
!pip install -e .

# 3. نسخ ملفات التدريب
!git clone YOUR_TRAINING_REPO
!cp google_colab/*.py .

# 4. تشغيل التدريب
!python main_training_script.py
```

## 📚 الاستخدام التفصيلي

### 1. تحضير البيانات

```python
from data_preparation import ArabicDataPreparator

# إنشاء محضر البيانات
preparator = ArabicDataPreparator(output_dir="/content/arabic_data")

# استخراج من ويكيبيديا
documents = preparator.extract_wikipedia(
    wiki_file="arwiki-latest-pages-articles.xml.bz2",
    max_documents=100000  # 100K مستند
)

# تحضير للتدريب
data_splits = preparator.prepare_training_data(
    documents,
    train_ratio=0.95,
    shuffle=True
)

print(f"التدريب: {len(data_splits['train']):,} مستند")
print(f"التحقق: {len(data_splits['validation']):,} مستند")
```

### 2. بناء Tokenizer

```python
from professional_tokenizer import ProfessionalArabicTokenizer

# إنشاء Tokenizer
tokenizer = ProfessionalArabicTokenizer(
    vocab_size=50000,
    model_type="bpe"  # أو "unigram", "word", "char"
)

# تدريب على البيانات
tokenizer.train_sentencepiece(
    input_files=["train.txt"],
    model_prefix="arabic_matmulfree"
)

# اختبار
tokenizer.test_tokenizer([
    "اللغة العربية لغة جميلة",
    "الذكاء الاصطناعي يغير العالم"
])

# حفظ
tokenizer.save_pretrained("/content/arabic_tokenizer")
```

### 3. إعداد التكوين

```python
from train_config import MatMulFreeTrainingConfig

config = MatMulFreeTrainingConfig(
    # معمارية النموذج
    vocab_size=50000,
    hidden_size=1024,           # 512, 1024, 2048
    num_hidden_layers=24,       # 12, 24, 32
    num_attention_heads=16,     # 8, 16, 32
    intermediate_size=4096,     # 2048, 4096, 8192
    max_position_embeddings=2048,
    
    # إعدادات HGRN
    use_hgrn=True,
    expand_ratio=1,
    use_short_conv=True,
    conv_size=4,
    
    # إعدادات BitNet
    use_bitnet=True,
    weight_bits=1.58,
    activation_bits=8,
    
    # إعدادات التدريب
    learning_rate=3e-4,
    weight_decay=0.01,
    num_train_epochs=10,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=32,
    
    # تحسينات
    use_mixed_precision=True,
    use_gradient_checkpointing=True,
    
    # مسارات
    output_dir="/content/matmulfree_arabic",
    logging_dir="/content/logs"
)
```

### 4. إنشاء مجموعات البيانات

```python
from matmulfree_trainer import ArabicTextDataset

# مجموعة التدريب
train_dataset = ArabicTextDataset(
    texts=train_texts,
    tokenizer=tokenizer,
    max_length=1024,
    stride=512
)

# مجموعة التحقق
eval_dataset = ArabicTextDataset(
    texts=val_texts,
    tokenizer=tokenizer,
    max_length=1024,
    stride=512
)

print(f"أمثلة التدريب: {len(train_dataset):,}")
print(f"أمثلة التحقق: {len(eval_dataset):,}")
```

### 5. التدريب

```python
from matmulfree_trainer import MatMulFreeTrainer

# إنشاء المدرب
trainer = MatMulFreeTrainer(
    config=config,
    tokenizer=tokenizer,
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,
    output_dir=config.output_dir
)

# بدء التدريب
trainer.train()

# النتائج
print(f"أفضل خسارة: {trainer.best_eval_loss:.4f}")
print(f"Perplexity: {np.exp(trainer.best_eval_loss):.2f}")
```

### 6. التوليد

```python
# توليد نص
generated = trainer.generate_sample(
    prompt="اللغة العربية",
    max_length=100,
    temperature=0.8,
    top_k=40
)

print(f"الناتج: {generated}")
```

## 🎛️ الإعدادات المتقدمة

### للنماذج الكبيرة (1.3B parameters)

```python
config = MatMulFreeTrainingConfig(
    hidden_size=2048,
    num_hidden_layers=24,
    num_attention_heads=32,
    intermediate_size=8192,
    
    # تقليل حجم الدفعة
    per_device_train_batch_size=1,
    gradient_accumulation_steps=64,
    
    # تفعيل كل التحسينات
    use_mixed_precision=True,
    use_gradient_checkpointing=True,
    cpu_offload=True,  # إذا لزم الأمر
)
```

### للتدريب السريع

```python
config = MatMulFreeTrainingConfig(
    hidden_size=512,
    num_hidden_layers=12,
    num_attention_heads=8,
    
    per_device_train_batch_size=8,
    gradient_accumulation_steps=8,
    
    num_train_epochs=5,
)
```

## 📊 النتائج المتوقعة

### نموذج 370M (24 layers, 1024 hidden)

| المقياس | القيمة |
|---------|--------|
| Perplexity (بعد 10 دورات) | 10-12 |
| حجم النموذج | ~1.5 GB |
| سرعة التوليد | 25-30 token/sec |
| استهلاك الذاكرة | ~8 GB GPU |
| وقت التدريب | ~24 ساعة (100K docs) |

### نموذج 1.3B (24 layers, 2048 hidden)

| المقياس | القيمة |
|---------|--------|
| Perplexity (بعد 10 دورات) | 8-10 |
| حجم النموذج | ~5 GB |
| سرعة التوليد | 15-20 token/sec |
| استهلاك الذاكرة | ~15 GB GPU |
| وقت التدريب | ~72 ساعة (100K docs) |

## 🔧 استكشاف الأخطاء

### مشكلة: Out of Memory

```python
# الحل 1: تقليل حجم الدفعة
config.per_device_train_batch_size = 1
config.gradient_accumulation_steps = 64

# الحل 2: تفعيل gradient checkpointing
config.use_gradient_checkpointing = True

# الحل 3: تقليل طول التسلسل
config.max_seq_length = 512

# الحل 4: استخدام CPU offload
config.cpu_offload = True
```

### مشكلة: التدريب بطيء

```python
# الحل 1: زيادة حجم الدفعة
config.per_device_train_batch_size = 4

# الحل 2: تقليل gradient accumulation
config.gradient_accumulation_steps = 16

# الحل 3: استخدام DataLoader workers
config.dataloader_num_workers = 4

# الحل 4: تفعيل mixed precision
config.use_mixed_precision = True
```

### مشكلة: النموذج لا يتحسن

```python
# الحل 1: تقليل معدل التعلم
config.learning_rate = 1e-4

# الحل 2: زيادة warmup
config.warmup_steps = 10000

# الحل 3: تغيير جدول التعلم
config.lr_scheduler_type = "cosine"

# الحل 4: زيادة البيانات
# استخدم المزيد من المستندات
```

## 📈 مراقبة التدريب

### TensorBoard

```python
# في Colab
%load_ext tensorboard
%tensorboard --logdir /content/logs
```

### عرض الإحصائيات

```python
import json
import matplotlib.pyplot as plt

# تحميل السجل
with open("training_history.json") as f:
    history = json.load(f)

# رسم الخسارة
plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(history['train_loss'])
plt.title('Train Loss')
plt.xlabel('Step')
plt.ylabel('Loss')

plt.subplot(1, 2, 2)
plt.plot(history['perplexity'])
plt.title('Perplexity')
plt.xlabel('Epoch')
plt.ylabel('PPL')

plt.tight_layout()
plt.show()
```

## 🚀 استخدام النموذج المدرب

### التحميل

```python
from mmfreelm.models import HGRNBitForCausalLM
from transformers import AutoTokenizer

# تحميل النموذج
model = HGRNBitForCausalLM.from_pretrained(
    "/content/matmulfree_arabic/final_model"
)
model = model.cuda()
model.eval()

# تحميل Tokenizer
tokenizer = AutoTokenizer.from_pretrained(
    "/content/arabic_tokenizer"
)
```

### التوليد البسيط

```python
prompt = "اللغة العربية"
inputs = tokenizer(prompt, return_tensors="pt").to("cuda")

outputs = model.generate(
    **inputs,
    max_length=100,
    temperature=0.8,
    top_k=40,
    top_p=0.9,
    do_sample=True
)

text = tokenizer.decode(outputs[0], skip_special_tokens=True)
print(text)
```

### التوليد المتقدم

```python
from transformers import GenerationConfig

generation_config = GenerationConfig(
    max_length=200,
    min_length=50,
    temperature=0.8,
    top_k=40,
    top_p=0.9,
    repetition_penalty=1.2,
    do_sample=True,
    num_return_sequences=3,
    pad_token_id=tokenizer.pad_token_id,
    eos_token_id=tokenizer.eos_token_id,
)

outputs = model.generate(
    **inputs,
    generation_config=generation_config
)

for i, output in enumerate(outputs):
    text = tokenizer.decode(output, skip_special_tokens=True)
    print(f"\nالناتج {i+1}:")
    print(text)
```

## 📚 أمثلة عملية

### مثال 1: توليد مقال

```python
prompt = """
عنوان المقال: تأثير الذكاء الاصطناعي على المستقبل

المقدمة:
"""

generated = model.generate(
    tokenizer(prompt, return_tensors="pt").input_ids.cuda(),
    max_length=500,
    temperature=0.7,
    top_p=0.9
)

article = tokenizer.decode(generated[0])
print(article)
```

### مثال 2: إكمال قصة

```python
story_start = "كان يا ما كان في قديم الزمان، في قرية صغيرة"

generated = model.generate(
    tokenizer(story_start, return_tensors="pt").input_ids.cuda(),
    max_length=300,
    temperature=0.9,
    top_k=50
)

story = tokenizer.decode(generated[0])
print(story)
```

### مثال 3: الإجابة على سؤال

```python
question = "ما هي فوائد التعلم العميق؟\n\nالإجابة:"

generated = model.generate(
    tokenizer(question, return_tensors="pt").input_ids.cuda(),
    max_length=150,
    temperature=0.6,
    top_p=0.85
)

answer = tokenizer.decode(generated[0])
print(answer)
```

## 🎓 الموارد التعليمية

### الأوراق البحثية

1. [Scalable MatMul-free Language Modeling](https://arxiv.org/abs/2406.02528)
2. [HGRN2: Gated Linear RNNs with State Expansion](https://arxiv.org/abs/2404.07904)
3. [BitNet: Scaling 1-bit Transformers](https://arxiv.org/abs/2310.11453)

### الدروس التعليمية

- [دليل التدريب الكامل](TRAINING_GUIDE.md)
- [أمثلة الاستخدام](examples/)
- [الأسئلة الشائعة](FAQ.md)

## 🤝 المساهمة

نرحب بمساهماتكم! لتحسين النظام:

1. Fork المشروع
2. أنشئ branch جديد (`git checkout -b feature/amazing-feature`)
3. Commit تغييراتك (`git commit -m 'Add amazing feature'`)
4. Push إلى Branch (`git push origin feature/amazing-feature`)
5. افتح Pull Request

## 📝 الترخيص

MIT License - استخدم بحرية في مشاريعك!

## ✉️ التواصل

- **Issues**: [GitHub Issues](https://github.com/your-repo/issues)
- **Discussions**: [GitHub Discussions](https://github.com/your-repo/discussions)
- **Email**: your-email@example.com

## 🙏 شكر وتقدير

- فريق MatMul-Free LM الأصلي
- مجتمع Hugging Face
- مساهمي المشروع

---

**صُنع بـ ❤️ للمجتمع العربي**

🌟 إذا أعجبك المشروع، لا تنسَ إعطاءه نجمة على GitHub!
