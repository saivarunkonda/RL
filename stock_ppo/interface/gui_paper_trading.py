"""
gui_paper_trading.py - GUI Paper Trading Interface

Beautiful graphical interface for paper trading with:
- Real-time market data display
- AI trading suggestions
- Interactive charts
- Portfolio visualization
- Trade execution buttons
"""

import os
import sys
import time
import json
import threading
from datetime import datetime
from typing import Dict, List, Any, Optional
import numpy as np

try:
    import tkinter as tk
    from tkinter import ttk, messagebox, scrolledtext
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
    from matplotlib.figure import Figure
    GUI_AVAILABLE = True
except ImportError:
    GUI_AVAILABLE = False

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from config import MODEL_DIR, ALL_TICKERS, TICKERS_STOCKS, TICKERS_CRYPTO


class GUIPaperTrading:
    """GUI Paper Trading Interface."""
    
    def __init__(self):
        if not GUI_AVAILABLE:
            print("❌ GUI libraries not available. Please install:")
            print("   pip install matplotlib")
            return
        
        self.root = tk.Tk()
        self.root.title("🚀 AI Paper Trading Interface")
        self.root.geometry("1400x800")
        self.root.configure(bg='#1e1e1e')
        
        # Portfolio data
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
        
        # Colors
        self.bg_color = '#1e1e1e'
        self.fg_color = '#ffffff'
        self.green_color = '#00ff41'
        self.red_color = '#ff4141'
        self.yellow_color = '#ffff00'
        self.blue_color = '#4169e1'
        
        self.setup_gui()
        self.start_data_updates()
        
    def setup_gui(self):
        """Setup the GUI components."""
        # Main container
        main_frame = tk.Frame(self.root, bg=self.bg_color)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Title
        title_label = tk.Label(main_frame, text="🚀 AI PAPER TRADING INTERFACE", 
                               font=('Arial', 20, 'bold'), fg=self.fg_color, bg=self.bg_color)
        title_label.pack(pady=(0, 10))
        
        subtitle_label = tk.Label(main_frame, text="Simulated Market Data • AI-Powered Suggestions • $100,000 Portfolio", 
                                font=('Arial', 10), fg='#888888', bg=self.bg_color)
        subtitle_label.pack(pady=(0, 20))
        
        # Create notebook for tabs
        self.notebook = ttk.Notebook(main_frame)
        self.notebook.pack(fill=tk.BOTH, expand=True)
        
        # Style the notebook
        style = ttk.Style()
        style.theme_use('clam')
        style.configure('TNotebook', background=self.bg_color)
        style.configure('TNotebook.Tab', padding=[20, 10])
        
        # Create tabs
        self.create_dashboard_tab()
        self.create_trading_tab()
        self.create_portfolio_tab()
        self.create_chart_tab()
        
    def create_dashboard_tab(self):
        """Create the main dashboard tab."""
        dashboard_frame = tk.Frame(self.notebook, bg=self.bg_color)
        self.notebook.add(dashboard_frame, text="📊 Dashboard")
        
        # Portfolio Summary Frame
        portfolio_frame = tk.LabelFrame(dashboard_frame, text="💰 Portfolio Summary", 
                                       font=('Arial', 12, 'bold'), fg=self.fg_color, bg=self.bg_color)
        portfolio_frame.pack(fill=tk.X, padx=10, pady=10)
        
        # Portfolio metrics
        self.cash_label = tk.Label(portfolio_frame, text="Cash: $100,000.00", 
                                  font=('Arial', 14), fg=self.green_color, bg=self.bg_color)
        self.cash_label.grid(row=0, column=0, padx=20, pady=10, sticky='w')
        
        self.total_label = tk.Label(portfolio_frame, text="Total Value: $100,000.00", 
                                   font=('Arial', 14), fg=self.fg_color, bg=self.bg_color)
        self.total_label.grid(row=0, column=1, padx=20, pady=10, sticky='w')
        
        self.pnl_label = tk.Label(portfolio_frame, text="P&L: $0.00 (0.00%)", 
                                 font=('Arial', 14, 'bold'), fg=self.green_color, bg=self.bg_color)
        self.pnl_label.grid(row=0, column=2, padx=20, pady=10, sticky='w')
        
        # Market Data Frame
        market_frame = tk.LabelFrame(dashboard_frame, text="📈 Market Data", 
                                    font=('Arial', 12, 'bold'), fg=self.fg_color, bg=self.bg_color)
        market_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Create treeview for market data
        columns = ('Ticker', 'Price', 'Change', '%Change', 'Volume', 'Signal')
        self.market_tree = ttk.Treeview(market_frame, columns=columns, show='headings', height=12)
        
        # Define headings
        self.market_tree.heading('Ticker', text='TICKER')
        self.market_tree.heading('Price', text='PRICE')
        self.market_tree.heading('Change', text='CHANGE')
        self.market_tree.heading('%Change', text='%CHANGE')
        self.market_tree.heading('Volume', text='VOLUME')
        self.market_tree.heading('Signal', text='SIGNAL')
        
        # Configure columns
        self.market_tree.column('Ticker', width=100, anchor='center')
        self.market_tree.column('Price', width=120, anchor='center')
        self.market_tree.column('Change', width=100, anchor='center')
        self.market_tree.column('%Change', width=100, anchor='center')
        self.market_tree.column('Volume', width=120, anchor='center')
        self.market_tree.column('Signal', width=100, anchor='center')
        
        # Scrollbar
        market_scrollbar = ttk.Scrollbar(market_frame, orient=tk.VERTICAL, command=self.market_tree.yview)
        self.market_tree.configure(yscrollcommand=market_scrollbar.set)
        
        self.market_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        market_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        # AI Suggestions Frame
        ai_frame = tk.LabelFrame(dashboard_frame, text="🤖 AI Suggestions", 
                                 font=('Arial', 12, 'bold'), fg=self.fg_color, bg=self.bg_color)
        ai_frame.pack(fill=tk.X, padx=10, pady=10)
        
        self.ai_text = scrolledtext.ScrolledText(ai_frame, height=6, wrap=tk.WORD,
                                                bg='#2d2d2d', fg=self.fg_color, font=('Courier', 9))
        self.ai_text.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
    def create_trading_tab(self):
        """Create the trading tab."""
        trading_frame = tk.Frame(self.notebook, bg=self.bg_color)
        self.notebook.add(trading_frame, text="💼 Trading")
        
        # Trade Execution Frame
        trade_frame = tk.LabelFrame(trading_frame, text="Execute Trade", 
                                    font=('Arial', 12, 'bold'), fg=self.fg_color, bg=self.bg_color)
        trade_frame.pack(fill=tk.X, padx=10, pady=10)
        
        # Ticker selection
        tk.Label(trade_frame, text="Ticker:", font=('Arial', 11), fg=self.fg_color, bg=self.bg_color).grid(row=0, column=0, padx=10, pady=10, sticky='w')
        self.ticker_var = tk.StringVar()
        self.ticker_combo = ttk.Combobox(trade_frame, textvariable=self.ticker_var, width=15, state='readonly')
        self.ticker_combo.grid(row=0, column=1, padx=10, pady=10)
        
        # Action selection
        tk.Label(trade_frame, text="Action:", font=('Arial', 11), fg=self.fg_color, bg=self.bg_color).grid(row=0, column=2, padx=10, pady=10, sticky='w')
        self.action_var = tk.StringVar(value="BUY")
        action_frame = tk.Frame(trade_frame, bg=self.bg_color)
        action_frame.grid(row=0, column=3, padx=10, pady=10)
        tk.Radiobutton(action_frame, text="BUY", variable=self.action_var, value="BUY", 
                      fg=self.green_color, bg=self.bg_color, selectcolor=self.bg_color).pack(side=tk.LEFT)
        tk.Radiobutton(action_frame, text="SELL", variable=self.action_var, value="SELL", 
                      fg=self.red_color, bg=self.bg_color, selectcolor=self.bg_color).pack(side=tk.LEFT)
        
        # Quantity input
        tk.Label(trade_frame, text="Quantity:", font=('Arial', 11), fg=self.fg_color, bg=self.bg_color).grid(row=1, column=0, padx=10, pady=10, sticky='w')
        self.quantity_var = tk.StringVar()
        quantity_entry = tk.Entry(trade_frame, textvariable=self.quantity_var, width=15, bg='#2d2d2d', fg=self.fg_color)
        quantity_entry.grid(row=1, column=1, padx=10, pady=10, sticky='w')
        
        # Execute button
        execute_btn = tk.Button(trade_frame, text="🚀 EXECUTE TRADE", command=self.execute_trade,
                               bg=self.blue_color, fg=self.fg_color, font=('Arial', 11, 'bold'),
                               padx=20, pady=10)
        execute_btn.grid(row=1, column=2, columnspan=2, padx=10, pady=10)
        
        # Recent Trades Frame
        trades_frame = tk.LabelFrame(trading_frame, text="📈 Recent Trades", 
                                     font=('Arial', 12, 'bold'), fg=self.fg_color, bg=self.bg_color)
        trades_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Trades treeview
        trade_columns = ('Time', 'Ticker', 'Action', 'Quantity', 'Price', 'Total')
        self.trades_tree = ttk.Treeview(trades_frame, columns=trade_columns, show='headings', height=15)
        
        for col in trade_columns:
            self.trades_tree.heading(col, text=col.upper())
            self.trades_tree.column(col, width=100, anchor='center')
        
        trades_scrollbar = ttk.Scrollbar(trades_frame, orient=tk.VERTICAL, command=self.trades_tree.yview)
        self.trades_tree.configure(yscrollcommand=trades_scrollbar.set)
        
        self.trades_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        trades_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
    def create_portfolio_tab(self):
        """Create the portfolio tab."""
        portfolio_frame = tk.Frame(self.notebook, bg=self.bg_color)
        self.notebook.add(portfolio_frame, text="📋 Portfolio")
        
        # Positions Frame
        positions_frame = tk.LabelFrame(portfolio_frame, text="Current Positions", 
                                       font=('Arial', 12, 'bold'), fg=self.fg_color, bg=self.bg_color)
        positions_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Positions treeview
        position_columns = ('Ticker', 'Quantity', 'Avg Price', 'Current Price', 'P&L', '%P&L')
        self.positions_tree = ttk.Treeview(positions_frame, columns=position_columns, show='headings', height=15)
        
        for col in position_columns:
            self.positions_tree.heading(col, text=col.upper())
            self.positions_tree.column(col, width=120, anchor='center')
        
        positions_scrollbar = ttk.Scrollbar(positions_frame, orient=tk.VERTICAL, command=self.positions_tree.yview)
        self.positions_tree.configure(yscrollcommand=positions_scrollbar.set)
        
        self.positions_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        positions_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        # Performance Summary Frame
        perf_frame = tk.LabelFrame(portfolio_frame, text="Performance Summary", 
                                   font=('Arial', 12, 'bold'), fg=self.fg_color, bg=self.bg_color)
        perf_frame.pack(fill=tk.X, padx=10, pady=10)
        
        self.perf_text = scrolledtext.ScrolledText(perf_frame, height=8, wrap=tk.WORD,
                                                  bg='#2d2d2d', fg=self.fg_color, font=('Courier', 9))
        self.perf_text.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
    def create_chart_tab(self):
        """Create the chart tab."""
        chart_frame = tk.Frame(self.notebook, bg=self.bg_color)
        self.notebook.add(chart_frame, text="📊 Charts")
        
        # Create matplotlib figure
        self.fig = Figure(figsize=(12, 8), facecolor=self.bg_color)
        
        # Portfolio value chart
        self.ax1 = self.fig.add_subplot(221, facecolor='#2d2d2d')
        self.ax1.set_title('Portfolio Value', color=self.fg_color)
        self.ax1.set_xlabel('Time', color=self.fg_color)
        self.ax1.set_ylabel('Value ($)', color=self.fg_color)
        self.ax1.tick_params(colors=self.fg_color)
        
        # P&L chart
        self.ax2 = self.fig.add_subplot(222, facecolor='#2d2d2d')
        self.ax2.set_title('Profit & Loss', color=self.fg_color)
        self.ax2.set_xlabel('Time', color=self.fg_color)
        self.ax2.set_ylabel('P&L ($)', color=self.fg_color)
        self.ax2.tick_params(colors=self.fg_color)
        
        # Asset allocation pie chart
        self.ax3 = self.fig.add_subplot(223, facecolor='#2d2d2d')
        self.ax3.set_title('Asset Allocation', color=self.fg_color)
        
        # Trade volume chart
        self.ax4 = self.fig.add_subplot(224, facecolor='#2d2d2d')
        self.ax4.set_title('Trade Volume', color=self.fg_color)
        self.ax4.set_xlabel('Time', color=self.fg_color)
        self.ax4.set_ylabel('Volume ($)', color=self.fg_color)
        self.ax4.tick_params(colors=self.fg_color)
        
        self.fig.tight_layout()
        
        # Embed in tkinter
        self.canvas = FigureCanvasTkAgg(self.fig, chart_frame)
        self.canvas.draw()
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        
        # Initialize chart data
        self.portfolio_history = []
        self.pnl_history = []
        self.time_history = []
        
    def get_market_data(self) -> Dict[str, Any]:
        """Get simulated market data including both stocks and crypto."""
        data = {}
        
        # Stock prices
        stock_prices = {
            "AAPL": 150.0, "GOOGL": 2800.0, "MSFT": 380.0, "TSLA": 250.0, "AMZN": 3400.0
        }
        
        # Crypto prices
        crypto_prices = {
            "BTC": 45000.0, "ETH": 3000.0, "BNB": 300.0, "SOL": 100.0, "ADA": 0.5
        }
        
        all_prices = {**stock_prices, **crypto_prices}
        
        for ticker, base_price in all_prices.items():
            # Different volatility for stocks vs crypto
            if ticker in crypto_prices:
                volatility = 4.0  # Higher volatility for crypto
            else:
                volatility = 2.0  # Lower volatility for stocks
            
            change_percent = np.random.normal(0, volatility)
            current_price = base_price * (1 + change_percent / 100)
            price_change = current_price - base_price
            
            data[ticker] = {
                "price": round(current_price, 2 if ticker not in crypto_prices else 4),
                "change": round(price_change, 2 if ticker not in crypto_prices else 4),
                "change_percent": round(change_percent, 2),
                "volume": np.random.randint(100000, 5000000),
                "type": "crypto" if ticker in crypto_prices else "stock"
            }
        
        return data
    
    def generate_ai_suggestions(self, market_data: Dict[str, Any]) -> Dict[str, Any]:
        """Generate AI trading suggestions."""
        suggestions = {}
        
        for ticker, data in market_data.items():
            change_percent = data["change_percent"]
            
            # Different thresholds for crypto vs stocks
            if data["type"] == "crypto":
                threshold = 3.0  # Higher threshold for crypto
            else:
                threshold = 1.5  # Lower threshold for stocks
            
            if change_percent > threshold:
                action = "BUY"
                confidence = min(0.95, abs(change_percent) / 4)
                reason = f"Strong upward momentum ({change_percent:+.2f}%)"
            elif change_percent < -threshold:
                action = "SELL"
                confidence = min(0.95, abs(change_percent) / 4)
                reason = f"Strong downward momentum ({change_percent:+.2f}%)"
            else:
                action = "HOLD"
                confidence = 0.5
                reason = "Neutral market conditions"
            
            # Calculate position size
            if action == "BUY":
                max_position_value = self.portfolio["cash"] * 0.1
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
    
    def update_display(self):
        """Update all display elements."""
        try:
            # Update portfolio labels
            pnl_color = self.green_color if self.portfolio['pnl'] >= 0 else self.red_color
            self.cash_label.config(text=f"Cash: ${self.portfolio['cash']:,.2f}")
            self.total_label.config(text=f"Total Value: ${self.portfolio['total_value']:,.2f}")
            self.pnl_label.config(text=f"P&L: ${self.portfolio['pnl']:,.2f} ({self.portfolio['pnl_percent']:+.2f}%)", 
                                 fg=pnl_color)
            
            # Update market data tree
            # Clear existing items
            for item in self.market_tree.get_children():
                self.market_tree.delete(item)
            
            # Add new data
            for ticker, data in self.market_data.items():
                signal = "🟢 BUY" if data["change_percent"] > 1.5 else "🔴 SELL" if data["change_percent"] < -1.5 else "🟡 HOLD"
                change_str = f"+{data['change']}" if data['change'] >= 0 else f"{data['change']}"
                
                # Determine tag for coloring
                if data["change_percent"] > 0:
                    tag = 'green'
                elif data["change_percent"] < 0:
                    tag = 'red'
                else:
                    tag = 'neutral'
                
                self.market_tree.insert('', 'end', values=(
                    ticker,
                    f"${data['price']}",
                    change_str,
                    f"{data['change_percent']:+.2f}%",
                    f"{data['volume']:,}",
                    signal
                ), tags=(tag,))
            
            # Configure tags
            self.market_tree.tag_configure('green', foreground=self.green_color)
            self.market_tree.tag_configure('red', foreground=self.red_color)
            self.market_tree.tag_configure('neutral', foreground=self.fg_color)
            
            # Update AI suggestions
            self.ai_text.delete(1.0, tk.END)
            for ticker, suggestion in list(self.suggestions.items())[:8]:
                action_emoji = {"BUY": "🟢", "SELL": "🔴", "HOLD": "🟡"}[suggestion["action"]]
                self.ai_text.insert(tk.END, f"{action_emoji} {ticker}: {suggestion['action']} ")
                self.ai_text.insert(tk.END, f"(Conf: {suggestion['confidence']:.2f}, ")
                self.ai_text.insert(tk.END, f"Size: {suggestion['suggested_size']}, ")
                self.ai_text.insert(tk.END, f"Risk: {suggestion['risk_level']})\n")
                self.ai_text.insert(tk.END, f"    Reason: {suggestion['reason']}\n\n")
            
            # Update positions tree
            for item in self.positions_tree.get_children():
                self.positions_tree.delete(item)
            
            for ticker, position in self.portfolio["positions"].items():
                avg_price = position["avg_price"]
                quantity = position["quantity"]
                current_price = self.market_data.get(ticker, {}).get("price", avg_price)
                
                pnl = (current_price - avg_price) * quantity
                pnl_percent = ((current_price - avg_price) / avg_price) * 100
                
                pnl_str = f"+${pnl:,.2f}" if pnl >= 0 else f"-${abs(pnl):,.2f}"
                pnl_pct_str = f"+{pnl_percent:+.2f}%" if pnl_percent >= 0 else f"{pnl_percent:+.2f}%"
                
                tag = 'green' if pnl >= 0 else 'red'
                
                self.positions_tree.insert('', 'end', values=(
                    ticker,
                    quantity,
                    f"${avg_price:.2f}",
                    f"${current_price:.2f}",
                    pnl_str,
                    pnl_pct_str
                ), tags=(tag,))
            
            self.positions_tree.tag_configure('green', foreground=self.green_color)
            self.positions_tree.tag_configure('red', foreground=self.red_color)
            
            # Update trades tree
            for item in self.trades_tree.get_children():
                self.trades_tree.delete(item)
            
            for trade in self.trades[-20:]:  # Show last 20 trades
                time_str = trade["timestamp"].strftime("%H:%M:%S")
                action_emoji = {"BUY": "🟢", "SELL": "🔴"}[trade["action"]]
                
                self.trades_tree.insert('', 'end', values=(
                    time_str,
                    trade["ticker"],
                    f"{action_emoji} {trade['action']}",
                    trade["quantity"],
                    f"${trade['price']:.2f}",
                    f"${trade['total']:.2f}"
                ))
            
            # Update performance summary
            self.update_performance_summary()
            
            # Update charts
            self.update_charts()
            
        except Exception as e:
            print(f"Error updating display: {e}")
    
    def update_performance_summary(self):
        """Update performance summary text."""
        self.perf_text.delete(1.0, tk.END)
        
        self.perf_text.insert(tk.END, "💰 PORTFOLIO PERFORMANCE\n")
        self.perf_text.insert(tk.END, "=" * 50 + "\n")
        self.perf_text.insert(tk.END, f"Starting Value: $100,000.00\n")
        self.perf_text.insert(tk.END, f"Current Value: ${self.portfolio['total_value']:,.2f}\n")
        self.perf_text.insert(tk.END, f"Total P&L: ${self.portfolio['pnl']:,.2f} ({self.portfolio['pnl_percent']:+.2f}%)\n\n")
        
        if self.trades:
            buy_trades = [t for t in self.trades if t["action"] == "BUY"]
            sell_trades = [t for t in self.trades if t["action"] == "SELL"]
            
            self.perf_text.insert(tk.END, "📈 TRADING STATISTICS\n")
            self.perf_text.insert(tk.END, "=" * 50 + "\n")
            self.perf_text.insert(tk.END, f"Total Trades: {len(self.trades)}\n")
            self.perf_text.insert(tk.END, f"Buy Trades: {len(buy_trades)}\n")
            self.perf_text.insert(tk.END, f"Sell Trades: {len(sell_trades)}\n")
            self.perf_text.insert(tk.END, f"Total Volume: ${sum(t['total'] for t in self.trades):,.2f}\n\n")
        
        if self.portfolio["positions"]:
            self.perf_text.insert(tk.END, "📋 POSITION ANALYSIS\n")
            self.perf_text.insert(tk.END, "=" * 50 + "\n")
            self.perf_text.insert(tk.END, f"Open Positions: {len(self.portfolio['positions'])}\n")
            
            winning_positions = 0
            losing_positions = 0
            
            for ticker, position in self.portfolio["positions"].items():
                if ticker in self.market_data:
                    current_price = self.market_data[ticker]["price"]
                    pnl = (current_price - position["avg_price"]) * position["quantity"]
                    if pnl > 0:
                        winning_positions += 1
                    else:
                        losing_positions += 1
            
            self.perf_text.insert(tk.END, f"Winning Positions: {winning_positions}\n")
            self.perf_text.insert(tk.END, f"Losing Positions: {losing_positions}\n")
    
    def update_charts(self):
        """Update charts with current data."""
        try:
            # Update history
            self.time_history.append(datetime.now())
            self.portfolio_history.append(self.portfolio['total_value'])
            self.pnl_history.append(self.portfolio['pnl'])
            
            # Keep only last 50 data points
            if len(self.time_history) > 50:
                self.time_history = self.time_history[-50:]
                self.portfolio_history = self.portfolio_history[-50:]
                self.pnl_history = self.pnl_history[-50:]
            
            # Clear and update portfolio value chart
            self.ax1.clear()
            self.ax1.plot(self.time_history, self.portfolio_history, color=self.green_color, linewidth=2)
            self.ax1.set_title('Portfolio Value', color=self.fg_color)
            self.ax1.set_ylabel('Value ($)', color=self.fg_color)
            self.ax1.grid(True, alpha=0.3)
            self.ax1.set_facecolor('#2d2d2d')
            
            # Clear and update P&L chart
            self.ax2.clear()
            colors = [self.green_color if pnl >= 0 else self.red_color for pnl in self.pnl_history]
            self.ax2.plot(self.time_history, self.pnl_history, color=self.blue_color, linewidth=2)
            self.ax2.axhline(y=0, color=self.fg_color, linestyle='--', alpha=0.5)
            self.ax2.set_title('Profit & Loss', color=self.fg_color)
            self.ax2.set_ylabel('P&L ($)', color=self.fg_color)
            self.ax2.grid(True, alpha=0.3)
            self.ax2.set_facecolor('#2d2d2d')
            
            # Update asset allocation pie chart
            self.ax3.clear()
            if self.portfolio["positions"]:
                labels = []
                sizes = []
                colors = []
                
                for ticker, position in self.portfolio["positions"].items():
                    if ticker in self.market_data:
                        value = position["quantity"] * self.market_data[ticker]["price"]
                        labels.append(ticker)
                        sizes.append(value)
                        colors.append(self.green_color if self.market_data[ticker]["change_percent"] > 0 else self.red_color)
                
                if labels:
                    self.ax3.pie(sizes, labels=labels, colors=colors, autopct='%1.1f%%', startangle=90)
                else:
                    self.ax3.text(0.5, 0.5, 'No Positions', ha='center', va='center', color=self.fg_color, transform=self.ax3.transAxes)
            else:
                self.ax3.text(0.5, 0.5, 'No Positions', ha='center', va='center', color=self.fg_color, transform=self.ax3.transAxes)
            
            self.ax3.set_title('Asset Allocation', color=self.fg_color)
            
            # Update trade volume chart
            self.ax4.clear()
            if len(self.trades) > 1:
                trade_times = [trade["timestamp"] for trade in self.trades[-20:]]
                trade_volumes = [trade["total"] for trade in self.trades[-20:]]
                
                self.ax4.bar(trade_times, trade_volumes, color=self.blue_color, alpha=0.7)
            else:
                self.ax4.text(0.5, 0.5, 'No Trades Yet', ha='center', va='center', color=self.fg_color, transform=self.ax4.transAxes)
            
            self.ax4.set_title('Trade Volume', color=self.fg_color)
            self.ax4.set_ylabel('Volume ($)', color=self.fg_color)
            self.ax4.grid(True, alpha=0.3)
            self.ax4.set_facecolor('#2d2d2d')
            
            # Format all axes
            for ax in [self.ax1, self.ax2, self.ax4]:
                ax.tick_params(colors=self.fg_color)
                for spine in ax.spines.values():
                    spine.set_color(self.fg_color)
            
            self.ax3.tick_params(colors=self.fg_color)
            
            self.fig.tight_layout()
            self.canvas.draw()
            
        except Exception as e:
            print(f"Error updating charts: {e}")
    
    def execute_trade(self):
        """Execute a trade from GUI input."""
        try:
            ticker = self.ticker_var.get()
            action = self.action_var.get()
            quantity_str = self.quantity_var.get()
            
            if not ticker or not quantity_str:
                messagebox.showerror("Error", "Please select ticker and enter quantity")
                return
            
            quantity = int(quantity_str)
            
            if ticker not in self.market_data:
                messagebox.showerror("Error", f"Ticker {ticker} not found in market data")
                return
            
            price = self.market_data[ticker]["price"]
            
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
                    
                    messagebox.showinfo("Success", f"✅ BOUGHT {quantity} shares of {ticker} at ${price:.2f}")
                    
                else:
                    messagebox.showerror("Error", f"Insufficient funds: Need ${cost:,.2f}, have ${self.portfolio['cash']:,.2f}")
            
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
                    
                    messagebox.showinfo("Success", f"✅ SOLD {quantity} shares of {ticker} at ${price:.2f}")
                    
                else:
                    current_qty = self.portfolio["positions"].get(ticker, {}).get("quantity", 0)
                    messagebox.showerror("Error", f"Insufficient position: Have {current_qty} shares")
            
            # Clear inputs
            self.quantity_var.set("")
            
        except ValueError:
            messagebox.showerror("Error", "Please enter a valid quantity")
        except Exception as e:
            messagebox.showerror("Error", f"Trade execution failed: {e}")
    
    def update_ticker_combo(self):
        """Update ticker combobox with current market data."""
        tickers = list(self.market_data.keys())
        self.ticker_combo['values'] = tickers
        if tickers and not self.ticker_var.get():
            self.ticker_combo.set(tickers[0])
    
    def data_update_loop(self):
        """Background thread for updating data."""
        while self.running:
            try:
                # Update market data and suggestions
                self.market_data = self.get_market_data()
                self.suggestions = self.generate_ai_suggestions(self.market_data)
                
                # Update portfolio value
                total_value = self.portfolio["cash"]
                for ticker, position in self.portfolio["positions"].items():
                    if ticker in self.market_data:
                        current_price = self.market_data[ticker]["price"]
                        position_value = current_price * position["quantity"]
                        total_value += position_value
                
                self.portfolio["total_value"] = total_value
                self.portfolio["pnl"] = total_value - 100000.0
                self.portfolio["pnl_percent"] = (self.portfolio["pnl"] / 100000.0) * 100
                
                # Update GUI in main thread
                self.root.after(0, self.update_display)
                self.root.after(0, self.update_ticker_combo)
                
                time.sleep(3)  # Update every 3 seconds
                
            except Exception as e:
                print(f"Error in data update: {e}")
                time.sleep(3)
    
    def start_data_updates(self):
        """Start the background data update thread."""
        update_thread = threading.Thread(target=self.data_update_loop, daemon=True)
        update_thread.start()
    
    def run(self):
        """Run the GUI application."""
        if not GUI_AVAILABLE:
            print("❌ GUI not available. Please install matplotlib:")
            print("   pip install matplotlib")
            return
        
        # Handle window closing
        def on_closing():
            self.running = False
            self.save_session()
            self.root.destroy()
        
        self.root.protocol("WM_DELETE_WINDOW", on_closing)
        
        # Start the GUI
        self.root.mainloop()
    
    def save_session(self):
        """Save trading session."""
        try:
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
            
            session_file = os.path.join(MODEL_DIR, "gui_paper_trading_session.json")
            with open(session_file, 'w') as f:
                json.dump(session_data, f, indent=2)
            
            print(f"💾 Session saved to: {session_file}")
        except Exception as e:
            print(f"Error saving session: {e}")


def main():
    """Main function."""
    if not GUI_AVAILABLE:
        print("❌ GUI libraries not available. Please install:")
        print("   pip install matplotlib")
        return
    
    print("🚀 Starting GUI Paper Trading Interface...")
    print("📊 Beautiful graphical interface")
    print("💰 $100,000 virtual portfolio")
    print("🤖 AI trading suggestions")
    print("📈 Real-time charts")
    print()
    
    app = GUIPaperTrading()
    app.run()


if __name__ == "__main__":
    main()
