"""TG-ShipNet 的公开 Python 接口。导入时不读取权重或初始化 GPU。"""
from .model import TGShipNet

__all__ = ["TGShipNet"]
