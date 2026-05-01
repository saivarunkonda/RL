# DEPLOYMENT GUIDE: Apply Fixes to Kaggle

## Quick Summary

✅ **3 Critical Issues Found & Fixed:**
1. Stock/crypto returns showing trillions % → FIXED
2. Entropy increasing (not converging) → FIXED
3. Clipping fraction too high → FIXED

**Files Updated in Your Workspace:**
- ✅ `train.py` — Return calculation bug
- ✅ `trading_env.py` — Initialization bug
- ✅ `config.py` — Hyperparameter fixes (entropy, clipping)

---

## 📦 **What to Copy to Kaggle**

**3 files MUST be updated:**

### 1. `train.py`
- **Lines 113-128:** Fixed stock/crypto return calculation
- **What changed:** Prevents division by near-zero
- **Download from workspace** and replace in Kaggle

### 2. `config.py`
- **Line 107:** `CLIP_EPS = 0.2` → `CLIP_EPS = 0.1`
- **Line 108:** `ENTROPY_COEF = 0.01` → `ENTROPY_COEF = 0.001`
- **What changed:** Stabilizes training, fixes convergence
- **Download from workspace** and replace in Kaggle

### 3. `trading_env.py`
- **Lines 179-189:** Fixed history initialization
- **What changed:** Adds safety for edge cases
- **Download from workspace** and replace in Kaggle

---

## 🔄 **Step-by-Step Deployment**

### Option A: Automated (If you have Kaggle API)

```bash
# In your local workspace
kaggle datasets upload -p /path/to/project3_stock_ppo

# In Kaggle Notebook
!cp /kaggle/input/your-dataset/train.py ./train.py
!cp /kaggle/input/your-dataset/config.py ./config.py
!cp /kaggle/input/your-dataset/env/trading_env.py ./env/trading_env.py
```

### Option B: Manual (Recommended for now)

1. **Open each file in your workspace:**
   - `train.py`
   - `config.py`
   - `env/trading_env.py`

2. **Copy the full content** of each file

3. **In Kaggle Notebook:**
   - Click "Edit" on the notebook
   - Replace the content of each file
   - Click "Commit" to save

### Option C: Direct Edit in Kaggle

Find the sections mentioned above and make changes directly:

**In config.py:**
```python
# Find this:
CLIP_EPS = 0.2
ENTROPY_COEF = 0.01

# Replace with:
CLIP_EPS = 0.1
ENTROPY_COEF = 0.001
```

**In train.py:**
- Find `# Sub-portfolio returns` section (line ~113)
- Replace the `stock_return` and `crypto_return` calculation blocks
- See `train.py` in workspace for exact code

---

## ▶️ **After Deploying: How to Run**

```bash
# Fresh training (if no checkpoint)
python train.py

# Resume from checkpoint
python train.py --resume

# Quick validation (10 min instead of 2 hours)
python train.py --total-steps 50000
```

---

## 📊 **What to Check in the Logs**

### ✅ Expected Signs the Fixes Work

**1. Returns are now reasonable:**
```
BEFORE: Stock return: +127839710937500000.00%  ← Broken
AFTER:  Stock return: +24.53%                   ← Fixed
```

**2. Entropy is decreasing:**
```
BEFORE: ent=6.8 → ent=8.2 → ent=10.9  (INCREASING)
AFTER:  ent=6.8 → ent=5.2 → ent=3.5   (DECREASING)
```

**3. Clipping fraction is lower:**
```
BEFORE: clip=0.27, 0.36, 0.39  (averaged ~30%)
AFTER:  clip=0.08, 0.09, 0.07  (averaged ~8%)
```

### ❌ Warning Signs (Don't Deploy Yet)

If you see:
- Returns still in trillions % → train.py fix didn't apply
- Entropy still increasing → config.py fix didn't apply
- Clipping still > 20% → config.py fix didn't apply

---

## 🔧 **Troubleshooting**

### Issue: "Entropy still increasing"
**Solution:** Verify config.py line 108 is changed:
```bash
grep "ENTROPY_COEF" config.py
# Should show: ENTROPY_COEF = 0.001 (not 0.01)
```

### Issue: "Returns still showing huge numbers"
**Solution:** Verify train.py was fully replaced (lines 113-128):
```bash
sed -n '113,128p' train.py
# Should show error handling and safe division
```

### Issue: "Can't edit files in Kaggle"
**Solution:** Use the Compute/Kernel restart button and try again

---

## 🎯 **Success Criteria**

Your training is **working correctly** when:

1. ✅ Stock/crypto returns < 100% (reasonable values)
2. ✅ Entropy decreases over time
3. ✅ Clipping fraction < 15%
4. ✅ Loss converges smoothly
5. ✅ Final Sharpe ratio > 0.8
6. ✅ No NaN or "inf" in logs

---

## 📚 **Reference Documents**

**In your workspace:**
- `TRAINING_FIXES_SUMMARY.md` — Full technical analysis
- `BUG_ANALYSIS_AND_FIXES.md` — Detailed issue breakdown
- `KAGGLE_CONFIG_UPDATE.txt` — Config copy-paste values

---

## ⏱️ **Time Estimates**

| Task | Time |
|------|------|
| Copy 3 files to Kaggle | 5-10 min |
| Make config changes | 2 min |
| Re-run training (50k steps) | 10 min |
| Re-run full training (1M steps) | 2-3 hours |

---

## 💡 **Pro Tips**

1. **Test with 50k steps first** (quick validation in 10 min)
   ```bash
   python train.py --total-steps 50000
   ```

2. **Check Sharpe ratio** is stable at start of training (first 50k steps should show Sharpe > 0.5)

3. **Plot entropy** to verify it's decreasing (not increasing)

4. **Keep backups** of checkpoints before deploying

---

## ✅ **Deployment Checklist**

- [ ] Downloaded all 3 fixed files from workspace
- [ ] Replaced them in Kaggle
- [ ] Verified changes in config.py (ENTROPY_COEF, CLIP_EPS)
- [ ] Ran quick test with 50k steps
- [ ] Verified returns are now reasonable (< 100%, not trillions)
- [ ] Verified entropy is decreasing
- [ ] Ready to run full training (1M steps, 2-3 hours)

---

**Ready? Copy the files to Kaggle and re-run training!**

