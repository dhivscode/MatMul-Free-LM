# 📖 أمثلة استخدام النموذج المدرب

## 🎯 نظرة عامة

هذا الدليل يوضح كيفية استخدام نموذج MatMul-Free LM المدرب في تطبيقات مختلفة.

---

## 🚀 التحميل الأساسي

```python
from mmfreelm.models import HGRNBitForCausalLM
from transformers import AutoTokenizer
import torch

# تحميل النموذج
model = HGRNBitForCausalLM.from_pretrained(
    "/content/matmulfree_arabic_trained/final_model"
)
model = model.cuda() if torch.cuda.is_available() else model.cpu()
model.eval()

# تحميل Tokenizer
tokenizer = AutoTokenizer.from_pretrained(
    "/content/arabic_tokenizer"
)

print("✅ النموذج جاهز للاستخدام!")
```

---

## 📝 أمثلة التوليد

### 1. توليد نص بسيط

```python
def generate_text(prompt, max_length=100):
    """توليد نص بسيط"""
    
    inputs = tokenizer(prompt, return_tensors="pt")
    inputs = {k: v.cuda() for k, v in inputs.items()}
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_length=max_length,
            do_sample=True,
            temperature=0.8,
            top_k=40,
            top_p=0.9
        )
    
    text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return text

# استخدام
result = generate_text("اللغة العربية")
print(result)
```

### 2. توليد متعدد

```python
def generate_multiple(prompt, num_sequences=3):
    """توليد عدة نصوص"""
    
    inputs = tokenizer(prompt, return_tensors="pt")
    inputs = {k: v.cuda() for k, v in inputs.items()}
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_length=100,
            num_return_sequences=num_sequences,
            do_sample=True,
            temperature=0.8,
            top_k=40
        )
    
    texts = [tokenizer.decode(out, skip_special_tokens=True) 
             for out in outputs]
    return texts

# استخدام
results = generate_multiple("الذكاء الاصطناعي", num_sequences=3)
for i, text in enumerate(results, 1):
    print(f"\nالنص {i}:")
    print(text)
```

### 3. توليد مع تحكم دقيق

```python
from transformers import GenerationConfig

def generate_controlled(prompt, style="balanced"):
    """توليد مع تحكم في الأسلوب"""
    
    # إعدادات مختلفة حسب الأسلوب
    styles = {
        "creative": {
            "temperature": 1.0,
            "top_k": 60,
            "top_p": 0.95,
            "repetition_penalty": 1.1
        },
        "balanced": {
            "temperature": 0.8,
            "top_k": 40,
            "top_p": 0.9,
            "repetition_penalty": 1.15
        },
        "precise": {
            "temperature": 0.6,
            "top_k": 25,
            "top_p": 0.85,
            "repetition_penalty": 1.2
        }
    }
    
    config = GenerationConfig(
        max_length=150,
        do_sample=True,
        **styles[style]
    )
    
    inputs = tokenizer(prompt, return_tensors="pt")
    inputs = {k: v.cuda() for k, v in inputs.items()}
    
    with torch.no_grad():
        outputs = model.generate(**inputs, generation_config=config)
    
    return tokenizer.decode(outputs[0], skip_special_tokens=True)

# استخدام
print("🎨 إبداعي:")
print(generate_controlled("كان يا ما كان", style="creative"))

print("\n⚖️ متوازن:")
print(generate_controlled("التكنولوجيا الحديثة", style="balanced"))

print("\n🎯 دقيق:")
print(generate_controlled("التعليم هو", style="precise"))
```

---

## 📚 تطبيقات عملية

### 1. كتابة مقالات

```python
def write_article(title, introduction, max_length=500):
    """كتابة مقال كامل"""
    
    prompt = f"""
عنوان المقال: {title}

المقدمة:
{introduction}

المحتوى:
"""
    
    inputs = tokenizer(prompt, return_tensors="pt")
    inputs = {k: v.cuda() for k, v in inputs.items()}
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_length=max_length,
            temperature=0.7,
            top_p=0.9,
            repetition_penalty=1.15
        )
    
    article = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return article

# استخدام
article = write_article(
    title="تأثير الذكاء الاصطناعي على المستقبل",
    introduction="يشهد العالم ثورة تكنولوجية غير مسبوقة في مجال الذكاء الاصطناعي."
)
print(article)
```

### 2. إكمال قصص

```python
def continue_story(story_start, length="medium"):
    """إكمال قصة"""
    
    lengths = {
        "short": 150,
        "medium": 300,
        "long": 500
    }
    
    inputs = tokenizer(story_start, return_tensors="pt")
    inputs = {k: v.cuda() for k, v in inputs.items()}
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_length=lengths[length],
            temperature=0.9,
            top_k=50,
            top_p=0.95
        )
    
    story = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return story

# استخدام
story = continue_story(
    "في قرية صغيرة على ضفاف النهر، عاش صياد عجوز",
    length="medium"
)
print(story)
```

### 3. الإجابة على أسئلة

```python
def answer_question(question, context=""):
    """الإجابة على سؤال"""
    
    if context:
        prompt = f"""
السياق: {context}

السؤال: {question}

الإجابة:"""
    else:
        prompt = f"{question}\n\nالإجابة:"
    
    inputs = tokenizer(prompt, return_tensors="pt")
    inputs = {k: v.cuda() for k, v in inputs.items()}
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_length=200,
            temperature=0.6,
            top_p=0.85,
            repetition_penalty=1.2
        )
    
    answer = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return answer

# استخدام
answer = answer_question(
    "ما هي فوائد التعلم العميق؟",
    context="التعلم العميق هو فرع من فروع الذكاء الاصطناعي."
)
print(answer)
```

### 4. تلخيص نصوص

```python
def summarize_text(text, max_summary_length=100):
    """تلخيص نص"""
    
    prompt = f"""
النص الأصلي:
{text}

الملخص:"""
    
    inputs = tokenizer(prompt, return_tensors="pt")
    inputs = {k: v.cuda() for k, v in inputs.items()}
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_length=max_summary_length,
            temperature=0.5,
            top_p=0.8,
            repetition_penalty=1.3
        )
    
    summary = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return summary

# استخدام
long_text = """
الذكاء الاصطناعي هو محاكاة لعمليات الذكاء البشري بواسطة الآلات،
وخاصة أنظمة الكمبيوتر. تشمل هذه العمليات التعلم واكتساب المعلومات
والاستدلال والتصحيح الذاتي. يستخدم الذكاء الاصطناعي في العديد من
المجالات مثل الطب والتعليم والصناعة.
"""

summary = summarize_text(long_text)
print(summary)
```

### 5. توليد عناوين

```python
def generate_headlines(topic, num_headlines=5):
    """توليد عناوين"""
    
    prompt = f"عناوين مقترحة عن {topic}:\n1."
    
    inputs = tokenizer(prompt, return_tensors="pt")
    inputs = {k: v.cuda() for k, v in inputs.items()}
    
    headlines = []
    
    for i in range(num_headlines):
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_length=50,
                temperature=0.8,
                top_k=40,
                do_sample=True
            )
        
        text = tokenizer.decode(outputs[0], skip_special_tokens=True)
        # استخراج العنوان الأول
        headline = text.split('\n')[0].strip()
        headlines.append(headline)
    
    return headlines

# استخدام
headlines = generate_headlines("التكنولوجيا الحديثة")
for i, headline in enumerate(headlines, 1):
    print(f"{i}. {headline}")
```

---

## 🎨 تطبيقات متقدمة

### 1. Chatbot بسيط

```python
class ArabicChatbot:
    """Chatbot عربي بسيط"""
    
    def __init__(self, model, tokenizer):
        self.model = model
        self.tokenizer = tokenizer
        self.history = []
    
    def chat(self, user_input):
        """محادثة"""
        
        # بناء السياق
        context = "\n".join(self.history[-5:])  # آخر 5 رسائل
        prompt = f"{context}\nالمستخدم: {user_input}\nالمساعد:"
        
        # التوليد
        inputs = self.tokenizer(prompt, return_tensors="pt")
        inputs = {k: v.cuda() for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_length=len(inputs['input_ids'][0]) + 100,
                temperature=0.7,
                top_p=0.9
            )
        
        response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        response = response.split("المساعد:")[-1].strip()
        
        # تحديث السجل
        self.history.append(f"المستخدم: {user_input}")
        self.history.append(f"المساعد: {response}")
        
        return response

# استخدام
chatbot = ArabicChatbot(model, tokenizer)

print(chatbot.chat("مرحباً"))
print(chatbot.chat("ما هو الذكاء الاصطناعي؟"))
print(chatbot.chat("أخبرني المزيد"))
```

### 2. مولد محتوى تسويقي

```python
def generate_marketing_content(product, features):
    """توليد محتوى تسويقي"""
    
    features_text = "\n".join([f"- {f}" for f in features])
    
    prompt = f"""
المنتج: {product}

المميزات:
{features_text}

الوصف التسويقي:"""
    
    inputs = tokenizer(prompt, return_tensors="pt")
    inputs = {k: v.cuda() for k, v in inputs.items()}
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_length=300,
            temperature=0.8,
            top_p=0.9
        )
    
    content = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return content

# استخدام
content = generate_marketing_content(
    product="هاتف ذكي جديد",
    features=[
        "شاشة OLED عالية الدقة",
        "كاميرا 108 ميجابكسل",
        "بطارية تدوم يومين",
        "معالج سريع"
    ]
)
print(content)
```

### 3. مساعد كتابة

```python
class WritingAssistant:
    """مساعد كتابة"""
    
    def __init__(self, model, tokenizer):
        self.model = model
        self.tokenizer = tokenizer
    
    def improve_text(self, text):
        """تحسين نص"""
        prompt = f"النص الأصلي: {text}\n\nالنص المحسّن:"
        return self._generate(prompt)
    
    def expand_idea(self, idea):
        """توسيع فكرة"""
        prompt = f"الفكرة: {idea}\n\nالتوسع:"
        return self._generate(prompt)
    
    def rephrase(self, text):
        """إعادة صياغة"""
        prompt = f"النص: {text}\n\nإعادة الصياغة:"
        return self._generate(prompt)
    
    def _generate(self, prompt):
        """توليد داخلي"""
        inputs = self.tokenizer(prompt, return_tensors="pt")
        inputs = {k: v.cuda() for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_length=200,
                temperature=0.7,
                top_p=0.9
            )
        
        return self.tokenizer.decode(outputs[0], skip_special_tokens=True)

# استخدام
assistant = WritingAssistant(model, tokenizer)

print("تحسين:")
print(assistant.improve_text("الكتاب جيد"))

print("\nتوسيع:")
print(assistant.expand_idea("التعليم مهم"))

print("\nإعادة صياغة:")
print(assistant.rephrase("الذكاء الاصطناعي يغير العالم"))
```

---

## 🔧 نصائح للاستخدام الأمثل

### 1. ضبط Temperature

```python
# للنصوص الإبداعية
temperature = 0.9  # أكثر عشوائية

# للنصوص المتوازنة
temperature = 0.8  # متوازن

# للنصوص الدقيقة
temperature = 0.6  # أكثر تحديداً
```

### 2. استخدام Top-k و Top-p

```python
# للتنوع العالي
top_k = 60
top_p = 0.95

# للتوازن
top_k = 40
top_p = 0.9

# للدقة
top_k = 25
top_p = 0.85
```

### 3. التحكم في التكرار

```python
# لتقليل التكرار
repetition_penalty = 1.2  # أعلى = تكرار أقل

# للتوازن
repetition_penalty = 1.15

# للسماح بالتكرار
repetition_penalty = 1.1
```

---

## 📊 قياس الأداء

```python
import time

def benchmark_generation(prompt, num_runs=10):
    """قياس سرعة التوليد"""
    
    times = []
    
    for _ in range(num_runs):
        start = time.time()
        
        inputs = tokenizer(prompt, return_tensors="pt")
        inputs = {k: v.cuda() for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = model.generate(**inputs, max_length=100)
        
        end = time.time()
        times.append(end - start)
    
    avg_time = sum(times) / len(times)
    tokens_per_sec = 100 / avg_time
    
    print(f"متوسط الوقت: {avg_time:.2f} ثانية")
    print(f"السرعة: {tokens_per_sec:.1f} token/sec")

# استخدام
benchmark_generation("اللغة العربية")
```

---

## 🎓 الخلاصة

الآن لديك:
- ✅ أمثلة توليد متنوعة
- ✅ تطبيقات عملية
- ✅ نصائح تحسين
- ✅ أدوات قياس

**جرّب وابدع! 🚀**

---

*للمزيد من الأمثلة، راجع [TRAINING_GUIDE.md](TRAINING_GUIDE.md)*
