#!/usr/bin/env python3
"""
paper_trade_improved.py - Improved Paper Trading Launcher

Fixed version with working menu options and clear data source information.
"""

import os
import sys

# Add project root to path
sys.path.insert(0, os.path.dirname(__file__))

from interface.improved_paper_trading import main

if __name__ == "__main__":
    print("🚀 Starting IMPROVED Paper Trading Interface...")
    print("✅ Fixed menu options (3, 4, 5 now work)")
    print("📊 Uses SIMULATED data (not live data)")
    print("💰 $100,000 virtual portfolio")
    print("🤖 AI trading suggestions")
    print()
    
    try:
        main()
    except KeyboardInterrupt:
        print("\n👋 Paper trading interface closed by user")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        print("Please check your setup and try again")
