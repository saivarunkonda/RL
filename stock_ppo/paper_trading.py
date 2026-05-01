#!/usr/bin/env python3
"""
paper_trading.py - Paper Trading Launcher

Simple launcher for the paper trading interface.
"""

import os
import sys

# Add project root to path
sys.path.insert(0, os.path.dirname(__file__))

from interface.paper_trading_interface import main

if __name__ == "__main__":
    print("🚀 Starting Paper Trading Interface...")
    print("💰 Starting with $100,000 virtual portfolio")
    print("🤖 AI-powered trading suggestions")
    print("📊 Real-time market data simulation")
    print()
    
    try:
        main()
    except KeyboardInterrupt:
        print("\n👋 Paper trading interface closed by user")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        print("Please check your setup and try again")
