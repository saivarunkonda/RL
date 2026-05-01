#!/usr/bin/env python3
"""
test_coingecko.py - Test CoinGecko API and dependencies
"""

import sys
import traceback

def test_imports():
    """Test if all required libraries are available."""
    print("🔍 Testing imports...")
    
    try:
        import requests
        print("✅ requests library available")
    except ImportError as e:
        print(f"❌ requests library missing: {e}")
        return False
    
    try:
        import yfinance as yf
        print("✅ yfinance library available")
    except ImportError as e:
        print(f"❌ yfinance library missing: {e}")
        return False
    
    try:
        import matplotlib.pyplot as plt
        print("✅ matplotlib library available")
    except ImportError as e:
        print(f"❌ matplotlib library missing: {e}")
        return False
    
    try:
        import tkinter as tk
        print("✅ tkinter library available")
    except ImportError as e:
        print(f"❌ tkinter library missing: {e}")
        return False
    
    return True

def test_coingecko_api():
    """Test CoinGecko API connection."""
    print("\n🔍 Testing CoinGecko API...")
    
    try:
        import requests
        
        # Test basic API call
        url = "https://api.coingecko.com/api/v3/ping"
        response = requests.get(url, timeout=10)
        
        if response.status_code == 200:
            print("✅ CoinGecko API is reachable")
            print(f"   Response: {response.json()}")
        else:
            print(f"❌ CoinGecko API error: {response.status_code}")
            return False
        
        # Test crypto data
        crypto_url = "https://api.coingecko.com/api/v3/coins/markets"
        params = {
            'vs_currency': 'usd',
            'ids': 'bitcoin,ethereum',
            'order': 'market_cap_desc',
            'per_page': 10,
            'page': 1,
            'sparkline': False
        }
        
        response = requests.get(crypto_url, params=params, timeout=10)
        
        if response.status_code == 200:
            data = response.json()
            print("✅ CoinGecko crypto data working")
            for coin in data:
                print(f"   {coin['symbol']}: ${coin['current_price']:,.2f}")
        else:
            print(f"❌ CoinGecko crypto data error: {response.status_code}")
            return False
        
        return True
        
    except requests.exceptions.RequestException as e:
        print(f"❌ CoinGecko API connection error: {e}")
        return False
    except Exception as e:
        print(f"❌ CoinGecko API error: {e}")
        return False

def test_yahoo_finance():
    """Test Yahoo Finance connection."""
    print("\n🔍 Testing Yahoo Finance...")
    
    try:
        import yfinance as yf
        
        # Test stock data
        ticker = yf.Ticker("AAPL")
        data = ticker.history(period="1d")
        
        if not data.empty:
            latest_price = data['Close'].iloc[-1]
            print("✅ Yahoo Finance working")
            print(f"   AAPL: ${latest_price:.2f}")
        else:
            print("❌ Yahoo Finance returned empty data")
            return False
        
        return True
        
    except Exception as e:
        print(f"❌ Yahoo Finance error: {e}")
        return False

def test_gui():
    """Test GUI components."""
    print("\n🔍 Testing GUI components...")
    
    try:
        import tkinter as tk
        
        # Create a simple test window
        root = tk.Tk()
        root.withdraw()  # Hide the window
        
        # Test matplotlib integration
        import matplotlib.pyplot as plt
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
        
        fig = plt.Figure(figsize=(5, 3), facecolor='white')
        ax = fig.add_subplot(111)
        ax.plot([1, 2, 3], [1, 4, 2])
        
        canvas = FigureCanvasTkAgg(fig, master=root)
        canvas.draw()
        
        root.destroy()
        
        print("✅ GUI components working")
        return True
        
    except Exception as e:
        print(f"❌ GUI error: {e}")
        return False

def main():
    """Main test function."""
    print("🚀 CoinGecko Trading Interface - Diagnostic Tool")
    print("=" * 60)
    
    # Test imports
    if not test_imports():
        print("\n❌ Missing required libraries. Please install:")
        print("   pip install requests yfinance matplotlib")
        return False
    
    # Test API connections
    coingecko_ok = test_coingecko_api()
    yahoo_ok = test_yahoo_finance()
    
    # Test GUI
    gui_ok = test_gui()
    
    # Summary
    print("\n" + "=" * 60)
    print("📊 TEST SUMMARY:")
    print(f"   Imports: ✅")
    print(f"   CoinGecko API: {'✅' if coingecko_ok else '❌'}")
    print(f"   Yahoo Finance: {'✅' if yahoo_ok else '❌'}")
    print(f"   GUI Components: {'✅' if gui_ok else '❌'}")
    
    if coingecko_ok and yahoo_ok and gui_ok:
        print("\n🎉 All tests passed! The interface should work correctly.")
        print("   Run: python coingecko_trading.py")
    else:
        print("\n⚠️  Some tests failed. Check the errors above.")
        print("   You may need to fix network issues or install missing packages.")
    
    return coingecko_ok and yahoo_ok and gui_ok

if __name__ == "__main__":
    try:
        success = main()
        if not success:
            sys.exit(1)
    except KeyboardInterrupt:
        print("\n👋 Test interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ Unexpected error: {e}")
        print("\nFull traceback:")
        traceback.print_exc()
        sys.exit(1)
