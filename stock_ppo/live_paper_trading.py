#!/usr/bin/env python3
"""
live_paper_trading.py - Live Data Paper Trading Launcher

Features:
- REAL Yahoo Finance live market data
- Actual stock and crypto prices
- Professional trading interface
- Real-time updates every 30 seconds
"""

import os
import sys

# Add project root to path
sys.path.insert(0, os.path.dirname(__file__))

from interface.live_data_gui_trading import main

if __name__ == "__main__":
    print("🚀 Starting LIVE DATA Paper Trading Interface...")
    print("📈 REAL Yahoo Finance data - NO SIMULATION")
    print("📊 Live market prices from real exchanges")
    print("💰 $100,000 virtual portfolio")
    print("🤖 AI trading suggestions based on real data")
    print("📈 Real-time charts with live updates")
    print("⚡ Updates every 30 seconds")
    print()
    print("📋 REQUIREMENTS:")
    print("   • Internet connection")
    print("   • yfinance library (pip install yfinance)")
    print("   • matplotlib library (pip install matplotlib)")
    print()
    
    try:
        main()
    except KeyboardInterrupt:
        print("\n👋 Live Paper Trading closed by user")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        print("Please install required packages:")
        print("   pip install matplotlib yfinance")
