# Ecosystem Sandbox V1

Python + Pygame 的二维生态系统模拟游戏（可观察、可调试、可扩展）。

## 快速开始

1. 安装依赖

```bash
pip install -r requirements.txt
```

2. 运行

```bash
python main.py --config config.yaml
```

## 操作

- 左键点击动物：追踪个体信息
- `R`：显示/隐藏感知和攻击范围
- `E`：导出当前统计到 `telemetry_export.csv`

## 结构

- `ecosim/config.py`：配置与签名
- `ecosim/genetics.py`：Genome、神经网络、物种标签
- `ecosim/entities.py`：Plant/Animal/Corpse
- `ecosim/sim.py`：仿真主逻辑（固定步长）
- `ecosim/analytics.py`：遥测采样与CSV导出
- `ecosim/render.py`：画面与调试面板
- `tests/`：基础规则测试
