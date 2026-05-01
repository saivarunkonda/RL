#!/usr/bin/env python3
"""
realistic_paper_trading.py - Realistic Paper Trading Launcher

Features:
- Realistic price movements (small gradual changes)
- Separate tabs for Stocks and Crypto
- Accurate base prices close to real values
- Professional trading interface
"""

import os
import sys

# Add project root to path
sys.path.insert(0, os.path.dirname(__file__))

from interface.realistic_gui_trading import main

if __name__ == "__main__":
    print("🚀 Starting REALISTIC Paper Trading Interface...")
    print("📈 Realistic price movements (0.1-3% for stocks, 0.5-8% for crypto)")
    print("📊 Separate tabs for Stocks and Crypto")
    print("💰 $100,000 virtual portfolio")
    print("🤖 AI trading suggestions")
    print("📈 Real-time charts")
    print("⚡ Updates every 5 seconds")
    print()
    
    try:
        main()
    except KeyboardInterrupt:
        print("\n👋 Realistic Paper Trading closed by user")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        print("Please install required packages:")
        print("   pip install matplotlib")
