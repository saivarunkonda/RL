#!/usr/bin/env python3
"""
coingecko_trading.py - CoinGecko Live Trading Launcher

Features:
- Yahoo Finance for stocks
- CoinGecko API for crypto (more reliable)
- Real live market data
- Professional trading interface
"""

import os
import sys

# Add project root to path
sys.path.insert(0, os.path.dirname(__file__))

from interface.coingecko_live_trading import main

if __name__ == "__main__":
    print("🚀 Starting CoinGecko LIVE Trading Interface...")
    print("📈 Yahoo Finance Stocks • CoinGecko Crypto API")
    print("📊 Dual data sources for maximum reliability")
    print("💰 $100,000 virtual portfolio")
    print("🤖 AI trading suggestions based on real data")
    print("📈 Real-time charts with live updates")
    print("⚡ Updates every 60 seconds (API rate limits)")
    print()
    print("📋 ADVANTAGES:")
    print("   • CoinGecko: More reliable crypto data")
    print("   • Yahoo Finance: Comprehensive stock data")
    print("   • No API key required (free tier)")
    print("   • Real-time market prices")
    print()
    print("📋 REQUIREMENTS:")
    print("   • Internet connection")
    print("   • requests library (pip install requests)")
    print("   • yfinance library (pip install yfinance)")
    print("   • matplotlib library (pip install matplotlib)")
    print()
    
    try:
        main()
    except KeyboardInterrupt:
        print("\n👋 CoinGecko Live Trading closed by user")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        print("Please install required packages:")
        print("   pip install matplotlib yfinance requests")
