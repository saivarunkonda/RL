# � START HERE - AI Trading System

You have a **production-ready AI trading system**. Pick one option below.

---

## ⚡ QUICKEST START

Open terminal in this folder and run:

```bash
python master.py
```

**That's it!** (2-3 hours total: trains + evaluates + signals + portfolio)

---

## 🎮 WHAT YOU CAN DO

### **Train the Agent** 
```bash
python master.py --mode train
```
⏱️ 2-3 hours (GPU) | Creates: `models_output/agent.pth`

### **Evaluate Performance**
```bash
python master.py --mode evaluate
```
⏱️ 2 minutes | Shows: Sharpe ratio, return %, drawdown

### **Get Live Signals**
```bash
python master.py --mode live
```
⏱️ 10 seconds | Shows: BUY/SELL/HOLD for each asset (needs trained model)

### **Optimize Portfolio**
```bash
python master.py --mode portfolio
```
⏱️ 5 seconds | Shows: Optimal asset allocation (needs trained model)

### **Everything At Once** (default)
```bash
python master.py
```
⏱️ 2-3 hours | Does all above in sequence

---

## � FILES & STRUCTURE

**Core Files (use these):**
- `master.py` - Main entry point (run this!)
- `config.py` - All settings/hyperparameters

**Core Algorithm:**
- `agent/ppo_agent.py` - PPO algorithm
- `env/trading_env.py` - Trading environment
- `data/preprocessor.py` - Data pipeline

**Advanced (optional):**
- `live_data_pipeline.py` - Live signals
- `portfolio_optimizer.py` - Asset allocation
- `train_stock_crypto_separate.py` - Separate agents

---

## ⚙️ QUICK CUSTOMIZATION

**Change learning rate:**
```python
# Edit config.py:
STOCK_LR = 1.5e-4    # Stocks
CRYPTO_LR = 5e-5     # Crypto
```

**Change training time:**
```python
# Edit config.py:
steps_per_asset = 1000000   # Default: 3 hours
# steps_per_asset = 50000   # Quick test: 10 min
```

**Change network type:**
```python
# Edit config.py:
MODEL_TYPE = 'lstm'        # Default
# MODEL_TYPE = 'attention'  # Optional
```

---

## 📊 EXPECTED OUTPUT

### After Training:
```
✅ Model saved: models_output/agent.pth
✅ Sharpe Ratio: ~1.5 (good!)
✅ Total Return: +25-35%
✅ Max Drawdown: -15-20%
```

### After Live Signals:
```
AAPL:      BUY   (+0.324)
MSFT:      HOLD  (-0.042)
BTC-USD:   BUY   (+0.456)
(etc for each asset)
```

### After Portfolio:
```
AAPL:      18.2%
BTC-USD:   28.4%
(etc - sums to 100%)
```

---

## 🆘 TROUBLESHOOTING

| Problem | Solution |
|---------|----------|
| Module import error | `pip install -r requirements.txt` |
| Model not found | Train first: `python master.py --mode train` |
| Out of memory | Reduce `BATCH_SIZE` in `config.py` |
| Very slow | Reduce `steps_per_asset` in `config.py` |

---

## 📚 DOCUMENTATION

**Quick references:**
- [QUICK_REFERENCE.md](QUICK_REFERENCE.md) - All commands
- [docs/archive/SYSTEM_STRUCTURE.md](docs/archive/SYSTEM_STRUCTURE.md) - File organization
- [docs/archive/TRAINING_FIXES_SUMMARY.md](docs/archive/TRAINING_FIXES_SUMMARY.md) - What bugs were fixed

**Archived detailed guides:**
- [docs/archive/BUG_ANALYSIS_AND_FIXES.md](docs/archive/BUG_ANALYSIS_AND_FIXES.md) - Technical analysis
- [docs/archive/ADVANCED_SYSTEM_GUIDE.md](docs/archive/ADVANCED_SYSTEM_GUIDE.md) - Deep dive
- [docs/archive/DEPLOYMENT_TO_KAGGLE.md](docs/archive/DEPLOYMENT_TO_KAGGLE.md) - Kaggle deployment

---

## 🚀 TYPICAL WORKFLOW

### Day 1
```bash
pip install -r requirements.txt
python master.py                # Full training
```

### Daily
```bash
python master.py --mode live    # Get signals
```

### Weekly
```bash
python master.py --mode portfolio  # Rebalance
```

### Monthly
```bash
python master.py --mode train   # Retrain
```

---

## ✅ NEXT STEP

Run this:
```bash
python master.py
```

Done! 🎉

