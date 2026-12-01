"""模型注册表：对比实验 = 配置里加一行，不改编排代码。"""

from nilm.pooled_runtime.common.registry import Registry
from nilm.pooled_runtime.models.base import BaseModel

MODEL_REGISTRY: Registry[BaseModel] = Registry("model")
