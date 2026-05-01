# QUICK REFERENCE: Command Cheat Sheet

## Directory Structure
```
project3_stock_ppo/
├── train.py                              # Original historical training
├── live_signal_poll.py                   # [LIVE] Polling wrapper
├── live_signal.py                        # [LIVE] One-shot inference
├── live_data_pipeline.py                 # [LIVE] Data download + features
├── continual_train_live.py               # [CONTINUAL] Fine-tune on new data
├── train_stock_crypto_separate.py        # [SEPARATE] Dual-agent training ⭐
├── ensemble_portfolio_inference.py       # [ENSEMBLE] Final portfolio recommendation ⭐
├── multi_factor_data.py                  # [ENSEMBLE] Fundamentals + macro + sentiment
├── attention_actor_critic.py             # [ENSEMBLE] Multi-head attention network
├── portfolio_optimizer.py                # [ENSEMBLE] Risk parity, Sharpe, HRP
├── models_separate/                      # [OUTPUT] Separate agent checkpoints
│   ├── ppo_stocks_agent.pth
│   ├── ppo_crypto_agent.pth
│   ├── ppo_stocks_agent_best.pth
│   └── ppo_crypto_agent_best.pth
└── models/                               # [LEGACY] Original agent checkpoint
    └── ppo_agent.pth
```

---

## QUICK START (5 minutes)

```bash
# Terminal 1: Change to project directory
cd project3_stock_ppo

# Train separate agents (10 mins, or use --steps-per-asset 50000 for demo)
python train_stock_crypto_separate.py \
  --steps-per-asset 100000 \
  --save-dir models_separate \
  --n-epochs 10 \
  --batch-size 32

# Terminal 2: Run ensemble inference (1 min)
python ensemble_portfolio_inference.py \
  --stock-checkpoint models_separate/ppo_stocks_agent.pth \
  --crypto-checkpoint models_separate/ppo_crypto_agent.pth \
  --history-days 730 \
  --method risk_parity

# Output: Portfolio allocation recommendation
```

---

## TRAINING COMMANDS

### 1️⃣ Original Historical Training (Unchanged)
```bash
# Standard dual-branch training (no separate agents)
python train.py \
  --epochs 500 \
  --steps-per-epoch 10000
```

### 2️⃣ Separate Stock/Crypto Training (NEW - RECOMMENDED)
```bash
# Full training (500k steps each agent, ~2 hours GPU)
python train_stock_crypto_separate.py \
  --steps-per-asset 500000 \
  --episodes-stock 1000 \
  --episodes-crypto 1000 \
  --n-epochs 10 \
  --batch-size 32 \
  --save-dir models_separate

# Quick demo (50k steps each, ~5 mins GPU)
python train_stock_crypto_separate.py \
  --steps-per-asset 50000 \
  --episodes-stock 100 \
  --episodes-crypto 100 \
  --save-dir models_separate
```

**Output:**
- `models_separate/ppo_stocks_agent.pth`
- `models_separate/ppo_crypto_agent.pth`
- `models_separate/training_logs/` (TensorBoard)

### 3️⃣ Continual Training on Live Data
```bash
# Fine-tune existing checkpoint on new market data
python continual_train_live.py \
  --checkpoint models_separate/ppo_stocks_agent.pth \
  --fine-tune-steps 50000 \
  --val-window 30 \
  --save-best
```

---

## INFERENCE COMMANDS

### 1️⃣ Live Trading Signals (One-Shot)
```bash
# Get single set of BUY/SELL/HOLD signals
python live_signal.py \
  --checkpoint models_separate/ppo_stocks_agent.pth \
  --history-days 180
```

### 2️⃣ Live Trading Signals (Polling)
```bash
# Run inference every 5 minutes, 100 times (833 min ≈ 14 hours)
python live_signal_poll.py \
  --checkpoint models_separate/ppo_stocks_agent.pth \
  --interval 300 \ 
  --max-runs 100 \
  --history-days 180
```

### 3️⃣ Ensemble Portfolio Recommendation
```bash
# Risk Parity (balanced risk)
python ensemble_portfolio_inference.py \
  --stock-checkpoint models_separate/ppo_stocks_agent.pth \
  --crypto-checkpoint models_separate/ppo_crypto_agent.pth \
  --history-days 730 \
  --method risk_parity

# Sharpe Optimal (maximize return/risk ratio)
python ensemble_portfolio_inference.py \
  --stock-checkpoint models_separate/ppo_stocks_agent.pth \
  --crypto-checkpoint models_separate/ppo_crypto_agent.pth \
  --history-days 730 \
  --method sharpe

# Hierarchical Risk Parity (cluster-aware)
python ensemble_portfolio_inference.py \
  --stock-checkpoint models_separate/ppo_stocks_agent.pth \
  --crypto-checkpoint models_separate/ppo_crypto_agent.pth \
  --history-days 730 \
  --method hierarchical_risk_parity
```

---

## PORTFOLIO OPTIMIZATION METHODS

| Method | Command | Best For |
|--------|---------|----------|
| **Risk Parity** | `--method risk_parity` | Balanced, diversified portfolio |
| **Sharpe Optimal** | `--method sharpe` | Performance-focused, active trading |
| **HRP** | `--method hierarchical_risk_parity` | Stable, low-turnover |

---

## ADVANCED USAGE

### Multi-Checkpoint Backtesting
```bash
# Test ensemble with different checkpoints
for ckpt in models_separate/ppo_*_agent*.pth; do
  echo "Testing: $ckpt"
  python ensemble_portfolio_inference.py \
    --stock-checkpoint "$ckpt" \
    --crypto-checkpoint "$ckpt" \
    --method risk_parity
done
```

### Continuous Rebalancing (Daily)
```bash
# Loop: Run inference → log allocation → update portfolio
while true; do
  timestamp=$(date +"%Y-%m-%d %H:%M:%S")
  echo "[$timestamp] Running portfolio inference..."
  
  python ensemble_portfolio_inference.py \
    --stock-checkpoint models_separate/ppo_stocks_agent_best.pth \
    --crypto-checkpoint models_separate/ppo_crypto_agent_best.pth \
    --method risk_parity >> portfolio_log.txt
  
  # Run once per 86400 seconds (24 hours)
  sleep 86400
done
```

### GPU Monitoring
```bash
# Monitor GPU usage during training
watch -n 1 nvidia-smi

# Or use gpustat
pip install gpustat
gpustat --watch
```

---

## TROUBLESHOOTING

### Issue: "CUDA out of memory"
```bash
# Reduce batch size
python train_stock_crypto_separate.py \
  --batch-size 16  # default 32
```

### Issue: "ModuleNotFoundError"
```bash
# Ensure all files in project3_stock_ppo/
ls -la *.py | wc -l  # Should be >= 15

# Python path issue:
export PYTHONPATH="${PYTHONPATH}:$(pwd)"
```

### Issue: "FileNotFoundError: ppo_stocks_agent.pth"
```bash
# Train first!
python train_stock_crypto_separate.py --steps-per-asset 50000
```

### Issue: "yfinance download failed"
```bash
# Check internet connection
ping -c 1 google.com

# Retry with different history window
python ensemble_portfolio_inference.py --history-days 365  # try shorter window
```

### Issue: "Portfolio weights sum ≠ 1.0"
```bash
# This should NOT happen (auto-normalized), but if it does:
# Check file: portfolio_optimizer.py line ~150
# Verify covariance matrix is positive definite
```

---

## MONITORING & LOGGING

### Training Progress
```bash
# TensorBoard logs during training
tensorboard --logdir models_separate/training_logs
# Open: http://localhost:6006
```

### Portfolio Allocations
```bash
# All recommendations logged to stdout
# Redirect to file:
python ensemble_portfolio_inference.py ... >> portfolio_history.log

# View allocations
tail -100 portfolio_history.log | grep -A 10 "Asset Allocation"
```

### Performance Metrics
```bash
# Training metrics
grep "Sharpe\|Return\|Volatility" models_separate/training_logs/*.log

# Inference metrics
grep "Expected" portfolio_history.log
```

---

## WORKFLOW TEMPLATES

### Daily Trading System
```bash
# 08:00 UTC: Download latest data + run inference
python live_signal_poll.py \
  --checkpoint models_separate/ppo_stocks_agent.pth \
  --interval 60 \
  --max-runs 1

# 20:00 UTC: Update portfolio allocation
python ensemble_portfolio_inference.py \
  --stock-checkpoint models_separate/ppo_stocks_agent.pth \
  --crypto-checkpoint models_separate/ppo_crypto_agent.pth \
  --method risk_parity

# Cron job example:
# 8 * * * * cd ~/RL/project3_stock_ppo && python live_signal_poll.py ... >> trade.log 2>&1
# 20 * * * * cd ~/RL/project3_stock_ppo && python ensemble_portfolio_inference.py ... >> portfolio.log 2>&1
```

### Weekly Retraining
```bash
# Retrain on latest data every Sunday
# Cron: 0 0 * * 0 (Sundays at 00:00)
python continual_train_live.py \
  --checkpoint models_separate/ppo_stocks_agent_best.pth \
  --fine-tune-steps 100000 \
  --val-window 60 \
  --save-best
```

### Monthly Full Training
```bash
# First Sunday of month: Full retraining from scratch
python train_stock_crypto_separate.py \
  --steps-per-asset 300000 \
  --save-dir models_separate_v2
```

---

## FILE SIZES & TIMING

| Operation | Duration | Output Size |
|-----------|----------|-------------|
| Train separate (100k steps) | 10-15 min (GPU) | ~100 MB × 2 |
| Train separate (500k steps) | 60-90 min (GPU) | ~100 MB × 2 |
| Ensemble inference | <1 sec | ~5 KB log |
| Live signal poll (100 runs) | ~30 sec | ~1 MB |
| Continual train (50k steps) | 5-10 min | ~50 MB |

---

## QUICK VALIDATION

### Check System is Ready
```bash
# All 10 new files present
ls -1 *.py | grep -E "(multi_factor|attention|portfolio|train_stock|ensemble)" | wc -l
# Should output: 5

# All dependencies installed
python -c "import torch, gymnasium, numpy, pandas, scipy; print('✓ All deps OK')"

# GPU available (or fallback to CPU)
python -c "import torch; print('GPU:', torch.cuda.is_available())"

# Can load config
python -c "from config import ALL_TICKERS; print('Tickers:', len(ALL_TICKERS))"
```

### Test Ensemble Inference (Demo)
```bash
# This works even without trained checkpoints (uses fallback)
python ensemble_portfolio_inference.py \
  --history-days 180 \
  --method risk_parity 2>&1 | head -20
```

---

## SUCCESS INDICATORS

✅ **Training Success:**
- Loss converges (decreasing trend)
- Entropy increases then decreases (exploration then exploitation)
- Validation Sharpe improves

✅ **Inference Success:**
- Portfolio weights sum to 1.0
- Expected Sharpe > 0.4
- Volatility 15-25% (reasonable for stocks+crypto)

✅ **System Health:**
- All files created (16 files in project3_stock_ppo/)
- No CUDA errors (uses CPU fallback)
- <1 sec inference time

---

## GETTING HELP

### Print all available arguments
```bash
python train_stock_crypto_separate.py --help
python ensemble_portfolio_inference.py --help
python live_signal_poll.py --help
```

### Check Python version
```bash
python --version  # Should be 3.8+
```

### Verify CUDA
```bash
python -c "import torch; print(torch.__version__); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU only')"
```

---

*Quick Reference Sheet — Last Updated: Phase 5*
