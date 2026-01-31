"""
نظام تدريب احترافي لنموذج MatMul-Free LM
متوافق مع المعمارية الأصلية من المشروع
"""

import sys
sys.path.append('/content/matmulfreellm')

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR, CosineAnnealingLR
import numpy as np
from tqdm.auto import tqdm
from pathlib import Path
import json
import time
from typing import Dict, List, Optional, Tuple

# استيراد النموذج الأصلي
from mmfreelm.models import HGRNBitConfig, HGRNBitForCausalLM

class ArabicTextDataset(Dataset):
    """مجموعة بيانات نصية عربية احترافية"""
    
    def __init__(self, 
                 texts: List[str],
                 tokenizer,
                 max_length: int = 1024,
                 stride: int = 512):
        
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.stride = stride
        
        print(f"🔧 إنشاء مجموعة البيانات...")
        print(f"   • عدد النصوص: {len(texts):,}")
        print(f"   • الطول الأقصى: {max_length}")
        
        # ترميز النصوص مع sliding window
        self.examples = []
        
        for text in tqdm(texts, desc="ترميز النصوص"):
            # ترميز النص الكامل
            encoding = tokenizer.encode(
                text,
                max_length=None,
                add_special_tokens=True,
                padding=False,
                truncation=False
            )
            
            input_ids = encoding['input_ids']
            
            # تقسيم إلى نوافذ متداخلة
            for i in range(0, len(input_ids), stride):
                chunk = input_ids[i:i + max_length]
                
                if len(chunk) >= 128:  # الحد الأدنى للطول
                    # حشو إذا لزم الأمر
                    if len(chunk) < max_length:
                        chunk = chunk + [tokenizer.pad_token_id] * (max_length - len(chunk))
                    
                    self.examples.append(chunk)
        
        print(f"✅ تم إنشاء {len(self.examples):,} مثال تدريبي")
    
    def __len__(self):
        return len(self.examples)
    
    def __getitem__(self, idx):
        input_ids = torch.tensor(self.examples[idx], dtype=torch.long)
        
        # إنشاء attention mask
        attention_mask = (input_ids != 0).long()
        
        # Labels للغة modeling (نفس input_ids)
        labels = input_ids.clone()
        
        return {
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'labels': labels
        }

class MatMulFreeTrainer:
    """مدرب احترافي لنموذج MatMul-Free LM"""
    
    def __init__(self,
                 config,
                 tokenizer,
                 train_dataset: Dataset,
                 eval_dataset: Optional[Dataset] = None,
                 output_dir: str = "/content/matmulfree_output"):
        
        self.config = config
        self.tokenizer = tokenizer
        self.train_dataset = train_dataset
        self.eval_dataset = eval_dataset
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # إعداد الجهاز
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"📍 الجهاز: {self.device}")
        
        # إنشاء النموذج
        self.model = self._create_model()
        
        # إعداد المُحسِّن
        self.optimizer = self._create_optimizer()
        
        # إعداد جدول معدل التعلم
        self.scheduler = self._create_scheduler()
        
        # Mixed Precision
        self.scaler = torch.cuda.amp.GradScaler(
            enabled=config.use_mixed_precision
        )
        
        # التسجيل
        self.global_step = 0
        self.epoch = 0
        self.best_eval_loss = float('inf')
        self.training_history = {
            'train_loss': [],
            'eval_loss': [],
            'learning_rate': [],
            'perplexity': []
        }
        
        print(f"✅ المدرب جاهز!")
    
    def _create_model(self) -> nn.Module:
        """إنشاء نموذج MatMul-Free"""
        
        print(f"\n🤖 إنشاء نموذج MatMul-Free LM...")
        
        # إعداد تكوين النموذج
        model_config = HGRNBitConfig(
            vocab_size=self.tokenizer.get_vocab_size(),
            hidden_size=self.config.hidden_size,
            num_hidden_layers=self.config.num_hidden_layers,
            num_attention_heads=self.config.num_attention_heads,
            intermediate_size=self.config.intermediate_size,
            max_position_embeddings=self.config.max_position_embeddings,
            
            # إعدادات HGRN
            expand_ratio=self.config.expand_ratio,
            use_short_conv=self.config.use_short_conv,
            conv_size=self.config.conv_size,
            
            # إعدادات أخرى
            attn_mode='fused_recurrent',
            use_cache=False,  # للتدريب
        )
        
        # إنشاء النموذج
        model = HGRNBitForCausalLM(model_config)
        model = model.to(self.device)
        
        # تفعيل gradient checkpointing
        if self.config.use_gradient_checkpointing:
            model.gradient_checkpointing_enable()
        
        # عرض معلومات النموذج
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        
        print(f"📊 معلومات النموذج:")
        print(f"   • إجمالي المعلمات: {total_params:,}")
        print(f"   • المعلمات القابلة للتدريب: {trainable_params:,}")
        print(f"   • الحجم التقريبي: {total_params * 4 / 1e9:.2f} GB (FP32)")
        
        return model
    
    def _create_optimizer(self) -> torch.optim.Optimizer:
        """إنشاء المُحسِّن"""
        
        # فصل المعلمات (weight decay فقط للأوزان)
        no_decay = ['bias', 'LayerNorm.weight', 'layernorm.weight']
        
        optimizer_grouped_parameters = [
            {
                'params': [p for n, p in self.model.named_parameters() 
                          if not any(nd in n for nd in no_decay)],
                'weight_decay': self.config.weight_decay
            },
            {
                'params': [p for n, p in self.model.named_parameters() 
                          if any(nd in n for nd in no_decay)],
                'weight_decay': 0.0
            }
        ]
        
        optimizer = AdamW(
            optimizer_grouped_parameters,
            lr=self.config.learning_rate,
            betas=(self.config.adam_beta1, self.config.adam_beta2),
            eps=self.config.adam_epsilon
        )
        
        print(f"✅ تم إنشاء المُحسِّن AdamW")
        
        return optimizer
    
    def _create_scheduler(self):
        """إنشاء جدول معدل التعلم"""
        
        # حساب عدد الخطوات
        num_training_steps = (
            len(self.train_dataset) // 
            (self.config.per_device_train_batch_size * 
             self.config.gradient_accumulation_steps)
        ) * self.config.num_train_epochs
        
        if self.config.lr_scheduler_type == "cosine":
            scheduler = CosineAnnealingLR(
                self.optimizer,
                T_max=num_training_steps,
                eta_min=self.config.learning_rate * 0.1
            )
        elif self.config.lr_scheduler_type == "onecycle":
            scheduler = OneCycleLR(
                self.optimizer,
                max_lr=self.config.learning_rate,
                total_steps=num_training_steps,
                pct_start=0.1,
                anneal_strategy='cos'
            )
        else:
            scheduler = None
        
        print(f"✅ جدول معدل التعلم: {self.config.lr_scheduler_type}")
        print(f"   • إجمالي الخطوات: {num_training_steps:,}")
        
        return scheduler
    
    def train(self):
        """التدريب الرئيسي"""
        
        print(f"\n{'='*80}")
        print(f"🔥 بدء التدريب")
        print(f"{'='*80}")
        
        # إعداد DataLoader
        train_loader = DataLoader(
            self.train_dataset,
            batch_size=self.config.per_device_train_batch_size,
            shuffle=True,
            num_workers=self.config.dataloader_num_workers,
            pin_memory=True,
            drop_last=True
        )
        
        # حلقة التدريب
        for epoch in range(self.config.num_train_epochs):
            self.epoch = epoch
            
            print(f"\n{'='*80}")
            print(f"📚 الدورة {epoch + 1}/{self.config.num_train_epochs}")
            print(f"{'='*80}")
            
            # تدريب دورة واحدة
            train_loss = self._train_epoch(train_loader)
            
            # التقييم
            if self.eval_dataset is not None:
                eval_loss, perplexity = self._evaluate()
                
                # حفظ أفضل نموذج
                if eval_loss < self.best_eval_loss:
                    self.best_eval_loss = eval_loss
                    self._save_checkpoint(is_best=True)
                    print(f"💾 حفظ أفضل نموذج (eval_loss: {eval_loss:.4f})")
            
            # حفظ نقطة تفتيش
            if (epoch + 1) % 2 == 0:
                self._save_checkpoint(is_best=False)
        
        print(f"\n{'='*80}")
        print(f"✅ اكتمل التدريب!")
        print(f"{'='*80}")
        
        # حفظ النموذج النهائي
        self._save_final_model()
    
    def _train_epoch(self, train_loader: DataLoader) -> float:
        """تدريب دورة واحدة"""
        
        self.model.train()
        total_loss = 0
        num_batches = 0
        
        progress_bar = tqdm(
            train_loader,
            desc=f"التدريب (الدورة {self.epoch + 1})"
        )
        
        for step, batch in enumerate(progress_bar):
            # نقل البيانات إلى الجهاز
            batch = {k: v.to(self.device) for k, v in batch.items()}
            
            # Forward pass مع mixed precision
            with torch.cuda.amp.autocast(enabled=self.config.use_mixed_precision):
                outputs = self.model(**batch)
                loss = outputs.loss / self.config.gradient_accumulation_steps
            
            # Backward pass
            self.scaler.scale(loss).backward()
            
            # تحديث الأوزان
            if (step + 1) % self.config.gradient_accumulation_steps == 0:
                # قص التدرج
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.config.max_grad_norm
                )
                
                # تحديث الأوزان
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad(set_to_none=True)
                
                # تحديث جدول معدل التعلم
                if self.scheduler is not None:
                    self.scheduler.step()
                
                self.global_step += 1
            
            # تسجيل
            current_loss = loss.item() * self.config.gradient_accumulation_steps
            total_loss += current_loss
            num_batches += 1
            
            # تحديث شريط التقدم
            progress_bar.set_postfix({
                'loss': f'{current_loss:.4f}',
                'lr': f'{self.optimizer.param_groups[0]["lr"]:.2e}'
            })
            
            # تسجيل دوري
            if self.global_step % self.config.logging_steps == 0:
                self.training_history['train_loss'].append(current_loss)
                self.training_history['learning_rate'].append(
                    self.optimizer.param_groups[0]['lr']
                )
            
            # تنظيف الذاكرة
            if step % 100 == 0:
                torch.cuda.empty_cache()
        
        avg_loss = total_loss / num_batches
        print(f"📉 متوسط خسارة التدريب: {avg_loss:.4f}")
        
        return avg_loss
    
    def _evaluate(self) -> Tuple[float, float]:
        """تقييم النموذج"""
        
        self.model.eval()
        
        eval_loader = DataLoader(
            self.eval_dataset,
            batch_size=self.config.per_device_eval_batch_size,
            shuffle=False,
            num_workers=self.config.dataloader_num_workers
        )
        
        total_loss = 0
        num_batches = 0
        
        with torch.no_grad():
            for batch in tqdm(eval_loader, desc="التقييم"):
                batch = {k: v.to(self.device) for k, v in batch.items()}
                
                outputs = self.model(**batch)
                loss = outputs.loss
                
                total_loss += loss.item()
                num_batches += 1
        
        avg_loss = total_loss / num_batches
        perplexity = np.exp(avg_loss)
        
        print(f"📊 نتائج التقييم:")
        print(f"   • الخسارة: {avg_loss:.4f}")
        print(f"   • Perplexity: {perplexity:.2f}")
        
        self.training_history['eval_loss'].append(avg_loss)
        self.training_history['perplexity'].append(perplexity)
        
        return avg_loss, perplexity
    
    def _save_checkpoint(self, is_best: bool = False):
        """حفظ نقطة تفتيش"""
        
        checkpoint = {
            'epoch': self.epoch,
            'global_step': self.global_step,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler else None,
            'best_eval_loss': self.best_eval_loss,
            'training_history': self.training_history,
            'config': self.config.__dict__,
        }
        
        if is_best:
            path = self.output_dir / "best_model.pt"
        else:
            path = self.output_dir / f"checkpoint_epoch_{self.epoch + 1}.pt"
        
        torch.save(checkpoint, path)
        print(f"💾 تم حفظ نقطة التفتيش: {path}")
    
    def _save_final_model(self):
        """حفظ النموذج النهائي"""
        
        # حفظ النموذج بتنسيق HuggingFace
        final_dir = self.output_dir / "final_model"
        final_dir.mkdir(parents=True, exist_ok=True)
        
        # حفظ النموذج
        self.model.save_pretrained(str(final_dir))
        
        # حفظ Tokenizer
        self.tokenizer.save_pretrained(str(final_dir))
        
        # حفظ سجل التدريب
        history_file = final_dir / "training_history.json"
        with open(history_file, 'w') as f:
            json.dump(self.training_history, f, indent=2)
        
        print(f"✅ تم حفظ النموذج النهائي في: {final_dir}")
    
    def generate_sample(self, 
                       prompt: str,
                       max_length: int = 100,
                       temperature: float = 0.8,
                       top_k: int = 40) -> str:
        """توليد نص تجريبي"""
        
        self.model.eval()
        
        # ترميز المطالبة
        encoding = self.tokenizer.encode(prompt, max_length=512)
        input_ids = torch.tensor([encoding['input_ids']]).to(self.device)
        
        # التوليد
        with torch.no_grad():
            generated_ids = input_ids.clone()
            
            for _ in range(max_length):
                outputs = self.model(input_ids=generated_ids)
                next_token_logits = outputs.logits[:, -1, :] / temperature
                
                # Top-k sampling
                if top_k > 0:
                    indices_to_remove = next_token_logits < torch.topk(
                        next_token_logits, top_k
                    )[0][..., -1, None]
                    next_token_logits[indices_to_remove] = float('-inf')
                
                # Sampling
                probs = torch.softmax(next_token_logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
                
                generated_ids = torch.cat([generated_ids, next_token], dim=1)
                
                # التوقف عند EOS
                if next_token.item() == self.tokenizer.eos_token_id:
                    break
        
        # فك الترميز
        generated_text = self.tokenizer.decode(
            generated_ids[0].tolist(),
            skip_special_tokens=True
        )
        
        return generated_text
