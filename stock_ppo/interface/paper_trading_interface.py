"""
paper_trading_interface.py - Interactive Paper Trading Interface

Provides a comprehensive interface for:
- Live market data display
- Agent trading suggestions
- Real-time portfolio tracking
- Performance visualization
- Decision explanation
"""

import os
import sys
import time
import json
import threading
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from config import MODEL_DIR, ALL_TICKERS, TICKERS_STOCKS, TICKERS_CRYPTO


class PaperTradingInterface:
    """Interactive paper trading interface."""
    
    def __init__(self):
        self.portfolio = {
            "cash": 100000.0,  # Starting cash
            "positions": {},
            "total_value": 100000.0,
            "pnl": 0.0,
            "pnl_percent": 0.0
        }
        
        self.trades = []
        self.signals = []
        self.market_data = {}
        self.agent_suggestions = {}
        self.running = False
        
        # Initialize data feed (simulated)
        self.data_feed = None
        
        print("🚀 PAPER TRADING INTERFACE")
        print("=" * 80)
        print("💰 Starting Portfolio: $100,000")
        print("📊 Real-time market data & AI suggestions")
        print("=" * 80)
    
    def display_header(self):
        """Display the main interface header."""
        os.system('cls' if os.name == 'nt' else 'clear')
        
        print("🎯 " + "="*78)
        print("🎯 AI PAPER TRADING INTERFACE - REAL-TIME MARKET ANALYSIS")
        print("🎯 " + "="*78)
        
        # Portfolio summary
        print(f"\n💰 PORTFOLIO SUMMARY:")
        print(f"   Cash: ${self.portfolio['cash']:,.2f}")
        print(f"   Total Value: ${self.portfolio['total_value']:,.2f}")
        print(f"   P&L: ${self.portfolio['pnl']:,.2f} ({self.portfolio['pnl_percent']:+.2f}%)")
        
        # Performance color coding
        if self.portfolio['pnl'] >= 0:
            print(f"   Status: ✅ PROFITABLE")
        else:
            print(f"   Status: ❌ LOSS")
    
    def get_live_market_data(self) -> Dict[str, Any]:
        """Get live market data for all tickers."""
        try:
            data = {}
            for ticker in ALL_TICKERS[:5]:  # Show first 5 for demo
                try:
                    # Simulate live data (replace with actual API call)
                    price = 100 + np.random.randn() * 10
                    change = np.random.randn() * 2
                    volume = np.random.randint(100000, 1000000)
                    
                    data[ticker] = {
                        "price": round(price, 2),
                        "change": round(change, 2),
                        "change_percent": round((change / price) * 100, 2),
                        "volume": volume,
                        "timestamp": datetime.now().strftime("%H:%M:%S")
                    }
                except Exception as e:
                    print(f"⚠️  Error fetching {ticker}: {e}")
                    continue
            
            return data
            
        except Exception as e:
            print(f"❌ Error getting market data: {e}")
            return {}
    
    def generate_agent_suggestions(self, market_data: Dict[str, Any]) -> Dict[str, Any]:
        """Generate AI trading suggestions based on market data."""
        suggestions = {}
        
        for ticker, data in market_data.items():
            try:
                # Simulate AI decision making
                price = data["price"]
                change_percent = data["change_percent"]
                
                # Simple AI logic (replace with actual model inference)
                if change_percent > 2.0:
                    action = "BUY"
                    confidence = min(0.9, abs(change_percent) / 5)
                    reason = f"Strong upward momentum ({change_percent:+.2f}%)"
                elif change_percent < -2.0:
                    action = "SELL"
                    confidence = min(0.9, abs(change_percent) / 5)
                    reason = f"Strong downward momentum ({change_percent:+.2f}%)"
                else:
                    action = "HOLD"
                    confidence = 0.5
                    reason = "Neutral market conditions"
                
                # Calculate suggested position size
                if action == "BUY":
                    suggested_size = min(1000, self.portfolio["cash"] * 0.1 / price)
                elif action == "SELL":
                    current_position = self.portfolio["positions"].get(ticker, 0)
                    suggested_size = min(current_position, 1000)
                else:
                    suggested_size = 0
                
                suggestions[ticker] = {
                    "action": action,
                    "confidence": round(confidence, 2),
                    "reason": reason,
                    "suggested_size": int(suggested_size),
                    "estimated_cost": round(suggested_size * price, 2),
                    "risk_level": "HIGH" if confidence > 0.7 else "MEDIUM" if confidence > 0.5 else "LOW"
                }
                
            except Exception as e:
                print(f"⚠️  Error generating suggestion for {ticker}: {e}")
                continue
        
        return suggestions
    
    def display_market_data(self, market_data: Dict[str, Any]):
        """Display live market data in a formatted table."""
        print(f"\n📊 LIVE MARKET DATA ({datetime.now().strftime('%H:%M:%S')})")
        print("-" * 80)
        print(f"{'TICKER':<10} {'PRICE':<10} {'CHANGE':<10} {'%CHG':<8} {'VOLUME':<12} {'SIGNAL':<10}")
        print("-" * 80)
        
        for ticker, data in market_data.items():
            change_color = ""
            if data["change"] > 0:
                change_color = f"+{data['change']:.2f}"
            else:
                change_color = f"{data['change']:.2f}"
            
            print(f"{ticker:<10} ${data['price']:<9.2f} {change_color:<10} {data['change_percent']:+.2f}%{'':<3} {data['volume']:<12,} {self.get_signal_emoji(data['change_percent']):<10}")
    
    def get_signal_emoji(self, change_percent: float) -> str:
        """Get signal emoji based on price change."""
        if change_percent > 2.0:
            return "🟢 BUY"
        elif change_percent < -2.0:
            return "🔴 SELL"
        else:
            return "🟡 HOLD"
    
    def display_ai_suggestions(self, suggestions: Dict[str, Any]):
        """Display AI trading suggestions."""
        print(f"\n🤖 AI TRADING SUGGESTIONS")
        print("-" * 80)
        print(f"{'TICKER':<10} {'ACTION':<8} {'CONF':<6} {'SIZE':<8} {'COST':<10} {'RISK':<8} {'REASON'}")
        print("-" * 80)
        
        for ticker, suggestion in suggestions.items():
            action_emoji = {"BUY": "🟢", "SELL": "🔴", "HOLD": "🟡"}[suggestion["action"]]
            
            print(f"{ticker:<10} {action_emoji} {suggestion['action']:<7} {suggestion['confidence']:<6.2f} "
                  f"{suggestion['suggested_size']:<8} ${suggestion['estimated_cost']:<9.2f} "
                  f"{suggestion['risk_level']:<8} {suggestion['reason']}")
    
    def display_positions(self):
        """Display current portfolio positions."""
        print(f"\n📋 CURRENT POSITIONS")
        print("-" * 80)
        print(f"{'TICKER':<10} {'QUANTITY':<10} {'AVG_PRICE':<12} {'CURRENT_PRICE':<14} {'P&L':<12} {'%P&L':<8}")
        print("-" * 80)
        
        if not self.portfolio["positions"]:
            print("No open positions")
            return
        
        for ticker, position in self.portfolio["positions"].items():
            avg_price = position["avg_price"]
            quantity = position["quantity"]
            current_price = position.get("current_price", avg_price)
            pnl = (current_price - avg_price) * quantity
            pnl_percent = ((current_price - avg_price) / avg_price) * 100
            
            pnl_color = f"+${pnl:,.2f}" if pnl >= 0 else f"-${abs(pnl):,.2f}"
            pnl_pct_color = f"+{pnl_percent:+.2f}%" if pnl_percent >= 0 else f"{pnl_percent:+.2f}%"
            
            print(f"{ticker:<10} {quantity:<10} ${avg_price:<11.2f} ${current_price:<13.2f} "
                  f"{pnl_color:<12} {pnl_pct_color:<8}")
    
    def display_recent_trades(self):
        """Display recent trading activity."""
        print(f"\n📈 RECENT TRADES")
        print("-" * 80)
        print(f"{'TIME':<10} {'TICKER':<10} {'ACTION':<8} {'QUANTITY':<10} {'PRICE':<10} {'TOTAL':<12}")
        print("-" * 80)
        
        recent_trades = self.trades[-10:]  # Show last 10 trades
        if not recent_trades:
            print("No trades executed yet")
            return
        
        for trade in recent_trades:
            time_str = trade["timestamp"].strftime("%H:%M:%S")
            action_emoji = {"BUY": "🟢", "SELL": "🔴"}[trade["action"]]
            
            print(f"{time_str:<10} {trade['ticker']:<10} {action_emoji} {trade['action']:<7} "
                  f"{trade['quantity']:<10} ${trade['price']:<9.2f} ${trade['total']:<11.2f}")
    
    def execute_trade(self, ticker: str, action: str, quantity: int, price: float):
        """Execute a paper trade."""
        if action == "BUY":
            cost = quantity * price
            if cost <= self.portfolio["cash"]:
                # Update cash
                self.portfolio["cash"] -= cost
                
                # Update positions
                if ticker in self.portfolio["positions"]:
                    current_pos = self.portfolio["positions"][ticker]
                    total_cost = current_pos["avg_price"] * current_pos["quantity"] + cost
                    total_quantity = current_pos["quantity"] + quantity
                    self.portfolio["positions"][ticker]["avg_price"] = total_cost / total_quantity
                    self.portfolio["positions"][ticker]["quantity"] = total_quantity
                else:
                    self.portfolio["positions"][ticker] = {
                        "quantity": quantity,
                        "avg_price": price,
                        "current_price": price
                    }
                
                # Record trade
                trade = {
                    "timestamp": datetime.now(),
                    "ticker": ticker,
                    "action": "BUY",
                    "quantity": quantity,
                    "price": price,
                    "total": cost
                }
                self.trades.append(trade)
                
                print(f"✅ EXECUTED: BUY {quantity} shares of {ticker} at ${price:.2f}")
                
            else:
                print(f"❌ INSUFFICIENT FUNDS: Need ${cost:.2f}, have ${self.portfolio['cash']:.2f}")
        
        elif action == "SELL":
            if ticker in self.portfolio["positions"] and self.portfolio["positions"][ticker]["quantity"] >= quantity:
                proceeds = quantity * price
                
                # Update cash
                self.portfolio["cash"] += proceeds
                
                # Update positions
                self.portfolio["positions"][ticker]["quantity"] -= quantity
                if self.portfolio["positions"][ticker]["quantity"] == 0:
                    del self.portfolio["positions"][ticker]
                
                # Record trade
                trade = {
                    "timestamp": datetime.now(),
                    "ticker": ticker,
                    "action": "SELL",
                    "quantity": quantity,
                    "price": price,
                    "total": proceeds
                }
                self.trades.append(trade)
                
                print(f"✅ EXECUTED: SELL {quantity} shares of {ticker} at ${price:.2f}")
                
            else:
                print(f"❌ INSUFFICIENT POSITION: Have {self.portfolio['positions'].get(ticker, {'quantity': 0})['quantity']} shares")
    
    def update_portfolio_value(self, market_data: Dict[str, Any]):
        """Update portfolio value based on current market prices."""
        total_value = self.portfolio["cash"]
        
        for ticker, position in self.portfolio["positions"].items():
            if ticker in market_data:
                current_price = market_data[ticker]["price"]
                position["current_price"] = current_price
                position_value = current_price * position["quantity"]
                total_value += position_value
        
        # Update portfolio metrics
        self.portfolio["total_value"] = total_value
        self.portfolio["pnl"] = total_value - 100000.0
        self.portfolio["pnl_percent"] = (self.portfolio["pnl"] / 100000.0) * 100
    
    def show_menu(self):
        """Show interactive menu."""
        print(f"\n🎛️  TRADING CONTROLS")
        print("-" * 40)
        print("1. 🔄 Refresh market data")
        print("2. 🤖 Show AI suggestions")
        print("3. 📋 Show positions")
        print("4. 📈 Show recent trades")
        print("5. 💼 Execute trade")
        print("6. 📊 Show performance summary")
        print("7. ❌ Exit")
        print("-" * 40)
    
    def execute_trade_menu(self, market_data: Dict[str, Any]):
        """Interactive trade execution menu."""
        print(f"\n💼 EXECUTE TRADE")
        print("-" * 40)
        
        # Show available tickers
        print("Available tickers:")
        for i, ticker in enumerate(market_data.keys(), 1):
            data = market_data[ticker]
            print(f"  {i}. {ticker} - ${data['price']:.2f} ({data['change_percent']:+.2f}%)")
        
        try:
            ticker_choice = int(input("\nSelect ticker (number): ")) - 1
            ticker = list(market_data.keys())[ticker_choice]
            
            action = input("Action (BUY/SELL): ").upper()
            if action not in ["BUY", "SELL"]:
                print("❌ Invalid action")
                return
            
            quantity = int(input("Quantity: "))
            price = market_data[ticker]["price"]
            
            self.execute_trade(ticker, action, quantity, price)
            
        except (ValueError, IndexError):
            print("❌ Invalid selection")
    
    def show_performance_summary(self):
        """Show detailed performance summary."""
        print(f"\n📊 PERFORMANCE SUMMARY")
        print("-" * 60)
        
        # Portfolio metrics
        print(f"💰 Portfolio Performance:")
        print(f"   Starting Value: $100,000.00")
        print(f"   Current Value: ${self.portfolio['total_value']:,.2f}")
        print(f"   Total P&L: ${self.portfolio['pnl']:,.2f} ({self.portfolio['pnl_percent']:+.2f}%)")
        
        # Trade statistics
        if self.trades:
            buy_trades = [t for t in self.trades if t["action"] == "BUY"]
            sell_trades = [t for t in self.trades if t["action"] == "SELL"]
            
            print(f"\n📈 Trading Statistics:")
            print(f"   Total Trades: {len(self.trades)}")
            print(f"   Buy Trades: {len(buy_trades)}")
            print(f"   Sell Trades: {len(sell_trades)}")
            print(f"   Total Volume: ${sum(t['total'] for t in self.trades):,.2f}")
        
        # Position analysis
        if self.portfolio["positions"]:
            print(f"\n📋 Position Analysis:")
            winning_positions = 0
            losing_positions = 0
            
            for ticker, position in self.portfolio["positions"].items():
                pnl = (position["current_price"] - position["avg_price"]) * position["quantity"]
                if pnl > 0:
                    winning_positions += 1
                else:
                    losing_positions += 1
            
            print(f"   Open Positions: {len(self.portfolio['positions'])}")
            print(f"   Winning Positions: {winning_positions}")
            print(f"   Losing Positions: {losing_positions}")
    
    def run_interface(self):
        """Run the interactive paper trading interface."""
        self.running = True
        
        while self.running:
            try:
                # Get fresh data
                market_data = self.get_live_market_data()
                suggestions = self.generate_agent_suggestions(market_data)
                
                # Update portfolio value
                self.update_portfolio_value(market_data)
                
                # Display main interface
                self.display_header()
                self.display_market_data(market_data)
                self.display_ai_suggestions(suggestions)
                self.display_positions()
                self.display_recent_trades()
                
                # Show menu
                self.show_menu()
                
                # Get user input
                choice = input("\nSelect option (1-7): ").strip()
                
                if choice == "1":
                    print("🔄 Refreshing market data...")
                    time.sleep(1)
                
                elif choice == "2":
                    print("🤖 AI Analysis:")
                    for ticker, suggestion in suggestions.items():
                        print(f"   {ticker}: {suggestion['action']} (Confidence: {suggestion['confidence']:.2f})")
                        print(f"   Reason: {suggestion['reason']}")
                    input("\nPress Enter to continue...")
                
                elif choice == "3":
                    input("\nPress Enter to continue...")
                
                elif choice == "4":
                    input("\nPress Enter to continue...")
                
                elif choice == "5":
                    self.execute_trade_menu(market_data)
                    input("\nPress Enter to continue...")
                
                elif choice == "6":
                    self.show_performance_summary()
                    input("\nPress Enter to continue...")
                
                elif choice == "7":
                    print("👋 Exiting paper trading interface...")
                    self.running = False
                
                else:
                    print("❌ Invalid choice")
                    time.sleep(1)
                
            except KeyboardInterrupt:
                print("\n\n👋 Exiting paper trading interface...")
                self.running = False
            
            except Exception as e:
                print(f"\n❌ Error: {e}")
                time.sleep(2)
        
        # Save session data
        self.save_session()
    
    def save_session(self):
        """Save trading session data."""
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
    """Main function to run the paper trading interface."""
    interface = PaperTradingInterface()
    interface.run_interface()


if __name__ == "__main__":
    main()
