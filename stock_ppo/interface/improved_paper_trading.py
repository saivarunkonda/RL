"""
improved_paper_trading.py - Fixed Paper Trading Interface

Fixed issues with menu options and clarified data sources.
Uses simulated data that can be easily replaced with live data.
"""

import os
import sys
import time
import json
from datetime import datetime
from typing import Dict, List, Any, Optional
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from config import MODEL_DIR, ALL_TICKERS, TICKERS_STOCKS, TICKERS_CRYPTO


class ImprovedPaperTrading:
    """Improved paper trading interface with fixed menu options."""
    
    def __init__(self):
        self.portfolio = {
            "cash": 100000.0,
            "positions": {},
            "total_value": 100000.0,
            "pnl": 0.0,
            "pnl_percent": 0.0
        }
        
        self.trades = []
        self.market_data = {}
        self.suggestions = {}
        self.running = True
        
        print("🚀 IMPROVED PAPER TRADING INTERFACE")
        print("=" * 80)
        print("💰 Starting Portfolio: $100,000")
        print("📊 Simulated market data (can be replaced with live data)")
        print("🤖 AI trading suggestions")
        print("=" * 80)
        print("⚠️  NOTE: This uses SIMULATED data, not live market data")
        print("     To use live data, you would need API keys from Yahoo Finance, Alpha Vantage, etc.")
        print("=" * 80)
    
    def clear_screen(self):
        """Clear the terminal screen."""
        os.system('cls' if os.name == 'nt' else 'clear')
    
    def get_simulated_market_data(self) -> Dict[str, Any]:
        """Get simulated market data (replace with live API calls)."""
        data = {}
        
        # Simulate realistic prices for major stocks/crypto
        base_prices = {
            "AAPL": 150.0, "GOOGL": 2800.0, "MSFT": 380.0, "TSLA": 250.0, "AMZN": 3400.0,
            "BTC": 45000.0, "ETH": 3000.0, "BNB": 300.0, "SOL": 100.0, "ADA": 0.5
        }
        
        for ticker, base_price in base_prices.items():
            # Simulate price movement with realistic volatility
            change_percent = np.random.normal(0, 2)  # 2% standard deviation
            current_price = base_price * (1 + change_percent / 100)
            price_change = current_price - base_price
            
            data[ticker] = {
                "price": round(current_price, 2),
                "change": round(price_change, 2),
                "change_percent": round(change_percent, 2),
                "volume": np.random.randint(100000, 5000000),
                "timestamp": datetime.now().strftime("%H:%M:%S")
            }
        
        return data
    
    def generate_ai_suggestions(self, market_data: Dict[str, Any]) -> Dict[str, Any]:
        """Generate AI trading suggestions."""
        suggestions = {}
        
        for ticker, data in market_data.items():
            change_percent = data["change_percent"]
            
            # AI decision logic
            if change_percent > 1.5:
                action = "BUY"
                confidence = min(0.95, abs(change_percent) / 3)
                reason = f"Strong upward momentum ({change_percent:+.2f}%)"
            elif change_percent < -1.5:
                action = "SELL"
                confidence = min(0.95, abs(change_percent) / 3)
                reason = f"Strong downward momentum ({change_percent:+.2f}%)"
            else:
                action = "HOLD"
                confidence = 0.5
                reason = "Neutral market conditions"
            
            # Calculate position size
            if action == "BUY":
                max_position_value = self.portfolio["cash"] * 0.1  # Max 10% per position
                suggested_size = int(max_position_value / data["price"])
            elif action == "SELL":
                current_position = self.portfolio["positions"].get(ticker, {}).get("quantity", 0)
                suggested_size = min(current_position, int(self.portfolio["cash"] * 0.1 / data["price"]))
            else:
                suggested_size = 0
            
            suggestions[ticker] = {
                "action": action,
                "confidence": round(confidence, 2),
                "reason": reason,
                "suggested_size": suggested_size,
                "estimated_cost": round(suggested_size * data["price"], 2),
                "risk_level": "HIGH" if confidence > 0.7 else "MEDIUM" if confidence > 0.5 else "LOW"
            }
        
        return suggestions
    
    def display_main_screen(self):
        """Display the main trading screen."""
        self.clear_screen()
        
        print("🎯 " + "="*78)
        print("🎯 AI PAPER TRADING INTERFACE - SIMULATED DATA")
        print("🎯 " + "="*78)
        
        # Portfolio summary
        print(f"\n💰 PORTFOLIO:")
        print(f"   Cash: ${self.portfolio['cash']:,.2f}")
        print(f"   Total Value: ${self.portfolio['total_value']:,.2f}")
        print(f"   P&L: ${self.portfolio['pnl']:,.2f} ({self.portfolio['pnl_percent']:+.2f}%)")
        
        status = "✅ PROFITABLE" if self.portfolio['pnl'] >= 0 else "❌ LOSS"
        print(f"   Status: {status}")
        
        # Market data
        print(f"\n📊 MARKET DATA ({datetime.now().strftime('%H:%M:%S')}) - SIMULATED")
        print("-" * 80)
        print(f"{'TICKER':<8} {'PRICE':<10} {'CHANGE':<10} {'%CHG':<8} {'VOLUME':<10} {'SIGNAL':<10}")
        print("-" * 80)
        
        for ticker, data in list(self.market_data.items())[:8]:  # Show first 8
            signal = "🟢 BUY" if data["change_percent"] > 1.5 else "🔴 SELL" if data["change_percent"] < -1.5 else "🟡 HOLD"
            change_str = f"+{data['change']:.2f}" if data['change'] >= 0 else f"{data['change']:.2f}"
            
            print(f"{ticker:<8} ${data['price']:<9.2f} {change_str:<10} {data['change_percent']:+.2f}%{'':<3} "
                  f"{data['volume']:<10,} {signal:<10}")
        
        # AI suggestions
        print(f"\n🤖 AI SUGGESTIONS:")
        print("-" * 80)
        print(f"{'TICKER':<8} {'ACTION':<8} {'CONF':<6} {'SIZE':<6} {'COST':<10} {'RISK':<8} {'REASON'}")
        print("-" * 80)
        
        for ticker, suggestion in list(self.suggestions.items())[:5]:  # Show first 5
            action_emoji = {"BUY": "🟢", "SELL": "🔴", "HOLD": "🟡"}[suggestion["action"]]
            
            print(f"{ticker:<8} {action_emoji} {suggestion['action']:<7} {suggestion['confidence']:<6.2f} "
                  f"{suggestion['suggested_size']:<6} ${suggestion['estimated_cost']:<9.2f} "
                  f"{suggestion['risk_level']:<8} {suggestion['reason']}")
    
    def display_positions(self):
        """Display current positions - FIXED VERSION."""
        self.clear_screen()
        
        print("📋 CURRENT POSITIONS")
        print("=" * 80)
        
        if not self.portfolio["positions"]:
            print("❌ No open positions")
            print("\n💡 Execute some trades to see positions here!")
            input("\nPress Enter to return to main menu...")
            return
        
        print(f"{'TICKER':<8} {'QUANTITY':<10} {'AVG_PRICE':<12} {'CURRENT_PRICE':<14} {'P&L':<12} {'%P&L':<8}")
        print("-" * 80)
        
        for ticker, position in self.portfolio["positions"].items():
            avg_price = position["avg_price"]
            quantity = position["quantity"]
            current_price = self.market_data.get(ticker, {}).get("price", avg_price)
            
            pnl = (current_price - avg_price) * quantity
            pnl_percent = ((current_price - avg_price) / avg_price) * 100
            
            pnl_str = f"+${pnl:,.2f}" if pnl >= 0 else f"-${abs(pnl):,.2f}"
            pnl_pct_str = f"+{pnl_percent:+.2f}%" if pnl_percent >= 0 else f"{pnl_percent:+.2f}%"
            
            print(f"{ticker:<8} {quantity:<10} ${avg_price:<11.2f} ${current_price:<13.2f} "
                  f"{pnl_str:<12} {pnl_pct_str:<8}")
        
        input("\nPress Enter to return to main menu...")
    
    def display_recent_trades(self):
        """Display recent trades - FIXED VERSION."""
        self.clear_screen()
        
        print("📈 RECENT TRADES")
        print("=" * 80)
        
        if not self.trades:
            print("❌ No trades executed yet")
            print("\n💡 Execute some trades to see your trading history here!")
            input("\nPress Enter to return to main menu...")
            return
        
        # Show last 15 trades
        recent_trades = self.trades[-15:]
        
        print(f"{'TIME':<10} {'TICKER':<8} {'ACTION':<8} {'QUANTITY':<10} {'PRICE':<10} {'TOTAL':<12}")
        print("-" * 80)
        
        for trade in recent_trades:
            time_str = trade["timestamp"].strftime("%H:%M:%S")
            action_emoji = {"BUY": "🟢", "SELL": "🔴"}[trade["action"]]
            
            print(f"{time_str:<10} {trade['ticker']:<8} {action_emoji} {trade['action']:<7} "
                  f"{trade['quantity']:<10} ${trade['price']:<9.2f} ${trade['total']:<11.2f}")
        
        print(f"\n📊 Total Trades: {len(self.trades)}")
        input("\nPress Enter to return to main menu...")
    
    def execute_trade_menu(self):
        """Execute trade menu - FIXED VERSION."""
        self.clear_screen()
        
        print("💼 EXECUTE TRADE")
        print("=" * 80)
        
        if not self.market_data:
            print("❌ No market data available!")
            input("\nPress Enter to return to main menu...")
            return
        
        print("Available tickers:")
        for i, (ticker, data) in enumerate(list(self.market_data.items())[:10], 1):
            print(f"  {i}. {ticker} - ${data['price']:.2f} ({data['change_percent']:+.2f}%)")
        
        try:
            print("\n" + "-"*40)
            ticker_choice = input("Select ticker (1-10) or 'back': ").strip().lower()
            
            if ticker_choice == 'back':
                return
            
            ticker_idx = int(ticker_choice) - 1
            ticker = list(self.market_data.keys())[ticker_idx]
            
            print(f"\nSelected: {ticker} - ${self.market_data[ticker]['price']:.2f}")
            
            action = input("Action (BUY/SELL) or 'back': ").strip().upper()
            if action == 'BACK':
                return
            if action not in ["BUY", "SELL"]:
                print("❌ Invalid action!")
                time.sleep(1)
                return
            
            quantity = input("Quantity (or 'back'): ").strip()
            if quantity.lower() == 'back':
                return
            
            quantity = int(quantity)
            price = self.market_data[ticker]["price"]
            
            # Execute trade
            if action == "BUY":
                cost = quantity * price
                if cost <= self.portfolio["cash"]:
                    self.portfolio["cash"] -= cost
                    
                    if ticker in self.portfolio["positions"]:
                        current_pos = self.portfolio["positions"][ticker]
                        total_cost = current_pos["avg_price"] * current_pos["quantity"] + cost
                        total_quantity = current_pos["quantity"] + quantity
                        self.portfolio["positions"][ticker]["avg_price"] = total_cost / total_quantity
                        self.portfolio["positions"][ticker]["quantity"] = total_quantity
                    else:
                        self.portfolio["positions"][ticker] = {
                            "quantity": quantity,
                            "avg_price": price
                        }
                    
                    trade = {
                        "timestamp": datetime.now(),
                        "ticker": ticker,
                        "action": "BUY",
                        "quantity": quantity,
                        "price": price,
                        "total": cost
                    }
                    self.trades.append(trade)
                    
                    print(f"✅ BOUGHT {quantity} shares of {ticker} at ${price:.2f} (${cost:,.2f})")
                    
                else:
                    print(f"❌ INSUFFICIENT FUNDS: Need ${cost:,.2f}, have ${self.portfolio['cash']:,.2f}")
            
            elif action == "SELL":
                if ticker in self.portfolio["positions"] and self.portfolio["positions"][ticker]["quantity"] >= quantity:
                    proceeds = quantity * price
                    self.portfolio["cash"] += proceeds
                    
                    self.portfolio["positions"][ticker]["quantity"] -= quantity
                    if self.portfolio["positions"][ticker]["quantity"] == 0:
                        del self.portfolio["positions"][ticker]
                    
                    trade = {
                        "timestamp": datetime.now(),
                        "ticker": ticker,
                        "action": "SELL",
                        "quantity": quantity,
                        "price": price,
                        "total": proceeds
                    }
                    self.trades.append(trade)
                    
                    print(f"✅ SOLD {quantity} shares of {ticker} at ${price:.2f} (${proceeds:,.2f})")
                    
                else:
                    current_qty = self.portfolio["positions"].get(ticker, {}).get("quantity", 0)
                    print(f"❌ INSUFFICIENT POSITION: Have {current_qty} shares")
            
            time.sleep(2)
            
        except (ValueError, IndexError):
            print("❌ Invalid selection!")
            time.sleep(1)
    
    def update_portfolio_value(self):
        """Update portfolio value based on current market prices."""
        total_value = self.portfolio["cash"]
        
        for ticker, position in self.portfolio["positions"].items():
            if ticker in self.market_data:
                current_price = self.market_data[ticker]["price"]
                position_value = current_price * position["quantity"]
                total_value += position_value
        
        self.portfolio["total_value"] = total_value
        self.portfolio["pnl"] = total_value - 100000.0
        self.portfolio["pnl_percent"] = (self.portfolio["pnl"] / 100000.0) * 100
    
    def show_performance_summary(self):
        """Show performance summary."""
        self.clear_screen()
        
        print("📊 PERFORMANCE SUMMARY")
        print("=" * 80)
        
        print(f"💰 Portfolio Performance:")
        print(f"   Starting Value: $100,000.00")
        print(f"   Current Value: ${self.portfolio['total_value']:,.2f}")
        print(f"   Total P&L: ${self.portfolio['pnl']:,.2f} ({self.portfolio['pnl_percent']:+.2f}%)")
        
        if self.trades:
            buy_trades = [t for t in self.trades if t["action"] == "BUY"]
            sell_trades = [t for t in self.trades if t["action"] == "SELL"]
            
            print(f"\n📈 Trading Statistics:")
            print(f"   Total Trades: {len(self.trades)}")
            print(f"   Buy Trades: {len(buy_trades)}")
            print(f"   Sell Trades: {len(sell_trades)}")
            print(f"   Total Volume: ${sum(t['total'] for t in self.trades):,.2f}")
        
        if self.portfolio["positions"]:
            print(f"\n📋 Current Positions: {len(self.portfolio['positions'])}")
        
        input("\nPress Enter to return to main menu...")
    
    def show_data_info(self):
        """Show information about data sources."""
        self.clear_screen()
        
        print("📊 DATA SOURCE INFORMATION")
        print("=" * 80)
        print("⚠️  CURRENTLY USING SIMULATED DATA")
        print("=" * 80)
        
        print("\n📈 What this means:")
        print("   • Prices are randomly generated around realistic values")
        print("   • Movements simulate real market volatility")
        print("   • No actual market data is being used")
        print("   • Perfect for testing and learning")
        
        print("\n🔗 To use LIVE data, you would need:")
        print("   • Yahoo Finance API (yfinance library)")
        print("   • Alpha Vantage API key")
        print("   • Binance API (for crypto)")
        print("   • Or other market data providers")
        
        print("\n💡 Benefits of simulated data:")
        print("   • No API costs")
        print("   • Available 24/7")
        print("   • No rate limits")
        print("   • Safe for testing strategies")
        
        input("\nPress Enter to return to main menu...")
    
    def run(self):
        """Main interface loop."""
        while self.running:
            try:
                # Update data
                self.market_data = self.get_simulated_market_data()
                self.suggestions = self.generate_ai_suggestions(self.market_data)
                self.update_portfolio_value()
                
                # Display main screen
                self.display_main_screen()
                
                # Show menu
                print(f"\n🎛️  MENU OPTIONS:")
                print("-" * 40)
                print("1. 🔄 Refresh market data")
                print("2. 🤖 Show AI suggestions details")
                print("3. 📋 Show current positions")
                print("4. 📈 Show recent trades")
                print("5. 💼 Execute trade")
                print("6. 📊 Performance summary")
                print("7. ℹ️  About data sources")
                print("8. ❌ Exit")
                print("-" * 40)
                
                choice = input("\nSelect option (1-8): ").strip()
                
                if choice == "1":
                    print("🔄 Refreshing data...")
                    time.sleep(1)
                
                elif choice == "2":
                    self.clear_screen()
                    print("🤖 DETAILED AI SUGGESTIONS")
                    print("=" * 80)
                    for ticker, suggestion in self.suggestions.items():
                        print(f"\n{ticker}:")
                        print(f"   Action: {suggestion['action']}")
                        print(f"   Confidence: {suggestion['confidence']:.2f}")
                        print(f"   Reason: {suggestion['reason']}")
                        print(f"   Risk Level: {suggestion['risk_level']}")
                        print(f"   Suggested Size: {suggestion['suggested_size']} shares")
                        print(f"   Estimated Cost: ${suggestion['estimated_cost']:,.2f}")
                    input("\nPress Enter to return to main menu...")
                
                elif choice == "3":
                    self.display_positions()
                
                elif choice == "4":
                    self.display_recent_trades()
                
                elif choice == "5":
                    self.execute_trade_menu()
                
                elif choice == "6":
                    self.show_performance_summary()
                
                elif choice == "7":
                    self.show_data_info()
                
                elif choice == "8":
                    print("👋 Saving session and exiting...")
                    self.save_session()
                    self.running = False
                
                else:
                    print("❌ Invalid choice!")
                    time.sleep(1)
                
            except KeyboardInterrupt:
                print("\n\n👋 Exiting...")
                self.save_session()
                self.running = False
            
            except Exception as e:
                print(f"\n❌ Error: {e}")
                time.sleep(2)
    
    def save_session(self):
        """Save trading session."""
        session_data = {
            "timestamp": datetime.now().isoformat(),
            "portfolio": self.portfolio,
            "trades": [
                {
                    "timestamp": trade["timestamp"].isoformat(),
                    "ticker": trade["ticker"],
                    "action": trade["action"],
                    "quantity": trade["quantity"],
                    "price": trade["price"],
                    "total": trade["total"]
                }
                for trade in self.trades
            ]
        }
        
        session_file = os.path.join(MODEL_DIR, "paper_trading_session.json")
        with open(session_file, 'w') as f:
            json.dump(session_data, f, indent=2)
        
        print(f"💾 Session saved to: {session_file}")


def main():
    """Main function."""
    print("🚀 Starting Improved Paper Trading Interface...")
    print("📊 Using simulated market data")
    print("💰 Starting with $100,000 virtual portfolio")
    print()
    
    trader = ImprovedPaperTrading()
    trader.run()


if __name__ == "__main__":
    main()
