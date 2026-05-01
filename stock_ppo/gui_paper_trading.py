#!/usr/bin/env python3
"""
gui_paper_trading.py - GUI Paper Trading Launcher

Beautiful graphical interface with charts, real-time data, and AI suggestions.
"""

import os
import sys

# Add project root to path
sys.path.insert(0, os.path.dirname(__file__))

from interface.gui_paper_trading import main

if __name__ == "__main__":
    print("🚀 Starting GUI Paper Trading Interface...")
    print("📊 Beautiful graphical interface with charts")
    print("💰 $100,000 virtual portfolio")
    print("🤖 AI trading suggestions")
    print("📈 Real-time market data (stocks + crypto)")
    print("📋 Interactive trading with charts")
    print()
    
    try:
        main()
    except KeyboardInterrupt:
        print("\n👋 GUI Paper Trading closed by user")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        print("Please install required packages:")
        print("   pip install matplotlib")
