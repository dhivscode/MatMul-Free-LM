"""
إعدادات التدريب الاحترافية لنموذج MatMul-Free LM
مصمم للتدريب على بيانات حقيقية بجودة عالمية
"""

from dataclasses import dataclass
from typing import Optional
import torch

@dataclass
class MatMulFreeTrainingConfig:
    """إعدادات تدريب احترافية لنموذج MatMul-Free"""
    
    # معمارية النموذج (متوافقة مع MatMul-Free LM)
    vocab_size: int = 50000
    hidden_size: int = 1024  # d_model في MatMul-Free
    num_hidden_layers: int = 24
    num_attention_heads: int = 16
    intermediate_size: int = 4096
    max_position_embeddings: int = 2048
    
    # إعدادات HGRN (Hierarchical Gated RNN)
    use_hgrn: bool = True
    expand_ratio: int = 1
    use_short_conv: bool = True
    conv_size: int = 4
    
    # إعدادات BitNet
    use_bitnet: bool = True
    weight_bits: float = 1.58  # ternary weights
    activation_bits: int = 8
    
    # إعدادات التدريب
    learning_rate: float = 3e-4
    weight_decay: float = 0.01
    adam_beta1: float = 0.9
    adam_beta2: float = 0.98
    adam_epsilon: float = 1e-8
    max_grad_norm: float = 1.0
    
    # جدولة معدل التعلم
    warmup_steps: int = 4000
    lr_scheduler_type: str = "cosine"  # cosine, linear, constant
    
    # إعدادات الدفعات
    per_device_train_batch_size: int = 4
    per_device_eval_batch_size: int = 8
    gradient_accumulation_steps: int = 16
    
    # إعدادات التحسين
    use_mixed_precision: bool = True
    use_gradient_checkpointing: bool = True
    use_flash_attention: bool = False  # يتطلب flash-attn
    
    # إعدادات البيانات
    max_seq_length: int = 1024
    preprocessing_num_workers: int = 4
    dataloader_num_workers: int = 2
    
    # إعدادات التدريب
    num_train_epochs: int = 10
    max_steps: int = -1  # -1 = استخدام num_train_epochs
    save_steps: int = 1000
    eval_steps: int = 500
    logging_steps: int = 100
    
    # إعدادات الحفظ
    output_dir: str = "/content/matmulfree_arabic_model"
    save_total_limit: int = 3
    load_best_model_at_end: bool = True
    
    # إعدادات التقييم
    evaluation_strategy: str = "steps"
    metric_for_best_model: str = "eval_loss"
    greater_is_better: bool = False
    
    # إعدادات التوقف المبكر
    early_stopping_patience: int = 5
    early_stopping_threshold: float = 0.0001
    
    # إعدادات الذاكرة
    max_memory_mb: int = 15000  # 15GB GPU
    cpu_offload: bool = False
    
    # إعدادات التسجيل
    logging_dir: str = "/content/logs"
    report_to: str = "tensorboard"  # tensorboard, wandb, none
    
    # البذرة العشوائية
    seed: int = 42
    
    def __post_init__(self):
        """التحقق من صحة الإعدادات"""
        assert self.vocab_size > 0, "vocab_size يجب أن يكون موجباً"
        assert self.hidden_size > 0, "hidden_size يجب أن يكون موجباً"
        assert self.num_hidden_layers > 0, "num_hidden_layers يجب أن يكون موجباً"
        assert self.learning_rate > 0, "learning_rate يجب أن يكون موجباً"
        
        # حساب حجم الدفعة الفعلي
        self.effective_batch_size = (
            self.per_device_train_batch_size * 
            self.gradient_accumulation_steps
        )
        
        print(f"✅ إعدادات التدريب:")
        print(f"   • حجم الدفعة الفعلي: {self.effective_batch_size}")
        print(f"   • معدل التعلم: {self.learning_rate}")
        print(f"   • دورات التدريب: {self.num_train_epochs}")
