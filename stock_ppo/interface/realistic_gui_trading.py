"""
realistic_gui_trading.py - Realistic GUI Paper Trading Interface

Features:
- Realistic price movements (small gradual changes)
- Separate tabs for Stocks and Crypto
- Accurate base prices close to real values
- Professional trading interface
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

from config import MODEL_DIR


class RealisticGUITrading:
    """Realistic GUI Paper Trading Interface."""
    
    def __init__(self):
        if not GUI_AVAILABLE:
            print("❌ GUI libraries not available. Please install:")
            print("   pip install matplotlib")
            return
        
        self.root = tk.Tk()
        self.root.title("📈 Realistic Paper Trading Interface")
        self.root.geometry("1500x900")
        self.root.configure(bg='#0d1117')
        
        # Portfolio data
        self.portfolio = {
            "cash": 100000.0,
            "positions": {},
            "total_value": 100000.0,
            "pnl": 0.0,
            "pnl_percent": 0.0
        }
        
        self.trades = []
        self.stock_data = {}
        self.crypto_data = {}
        self.suggestions = {}
        self.running = True
        
        # Realistic base prices (as of recent market data)
        self.stock_base_prices = {
            "AAPL": 175.50,   # Apple
            "GOOGL": 2850.25, # Google
            "MSFT": 420.75,   # Microsoft
            "TSLA": 245.80,   # Tesla
            "AMZN": 3550.60,  # Amazon
            "NVDA": 875.30,   # NVIDIA
            "META": 485.20,   # Meta
            "NFLX": 485.50    # Netflix
        }
        
        self.crypto_base_prices = {
            "BTC": 67500.00,  # Bitcoin
            "ETH": 3450.75,   # Ethereum
            "BNB": 595.25,    # Binance Coin
            "SOL": 185.60,    # Solana
            "ADA": 0.625,     # Cardano
            "XRP": 0.525,     # Ripple
            "DOT": 7.85,      # Polkadot
            "MATIC": 0.925    # Polygon
        }
        
        # Current prices (will fluctuate around base)
        self.current_stock_prices = self.stock_base_prices.copy()
        self.current_crypto_prices = self.crypto_base_prices.copy()
        
        # Colors
        self.bg_color = '#0d1117'
        self.fg_color = '#c9d1d9'
        self.green_color = '#238636'
        self.red_color = '#da3633'
        self.yellow_color = '#d29922'
        self.blue_color = '#0969da'
        
        self.setup_gui()
        self.start_data_updates()
        
    def setup_gui(self):
        """Setup the GUI components."""
        # Main container
        main_frame = tk.Frame(self.root, bg=self.bg_color)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Title
        title_label = tk.Label(main_frame, text="📈 REALISTIC PAPER TRADING INTERFACE", 
                               font=('Arial', 22, 'bold'), fg=self.fg_color, bg=self.bg_color)
        title_label.pack(pady=(0, 5))
        
        subtitle_label = tk.Label(main_frame, text="Realistic Market Simulation • Separate Stock & Crypto Markets • $100,000 Portfolio", 
                                font=('Arial', 11), fg='#8b949e', bg=self.bg_color)
        subtitle_label.pack(pady=(0, 15))
        
        # Portfolio Summary Bar
        self.create_portfolio_bar(main_frame)
        
        # Create notebook for tabs
        self.notebook = ttk.Notebook(main_frame)
        self.notebook.pack(fill=tk.BOTH, expand=True)
        
        # Style the notebook
        style = ttk.Style()
        style.theme_use('clam')
        style.configure('TNotebook', background=self.bg_color)
        style.configure('TNotebook.Tab', padding=[25, 12], font=('Arial', 10, 'bold'))
        
        # Create tabs
        self.create_stocks_tab()
        self.create_crypto_tab()
        self.create_trading_tab()
        self.create_portfolio_tab()
        self.create_charts_tab()
        
    def create_portfolio_bar(self, parent):
        """Create portfolio summary bar."""
        portfolio_frame = tk.Frame(parent, bg='#161b22', relief=tk.RAISED, bd=1)
        portfolio_frame.pack(fill=tk.X, pady=(0, 10))
        
        # Portfolio metrics
        self.cash_label = tk.Label(portfolio_frame, text="💰 Cash: $100,000.00", 
                                  font=('Arial', 13, 'bold'), fg=self.green_color, bg='#161b22')
        self.cash_label.pack(side=tk.LEFT, padx=30, pady=15)
        
        self.total_label = tk.Label(portfolio_frame, text="📊 Total Value: $100,000.00", 
                                   font=('Arial', 13, 'bold'), fg=self.fg_color, bg='#161b22')
        self.total_label.pack(side=tk.LEFT, padx=30, pady=15)
        
        self.pnl_label = tk.Label(portfolio_frame, text="📈 P&L: $0.00 (0.00%)", 
                                 font=('Arial', 13, 'bold'), fg=self.green_color, bg='#161b22')
        self.pnl_label.pack(side=tk.LEFT, padx=30, pady=15)
        
        self.positions_label = tk.Label(portfolio_frame, text="📋 Positions: 0", 
                                       font=('Arial', 13, 'bold'), fg=self.fg_color, bg='#161b22')
        self.positions_label.pack(side=tk.LEFT, padx=30, pady=15)
        
    def create_stocks_tab(self):
        """Create the stocks tab."""
        stocks_frame = tk.Frame(self.notebook, bg=self.bg_color)
        self.notebook.add(stocks_frame, text="📈 STOCKS")
        
        # Stocks market data
        stocks_market_frame = tk.LabelFrame(stocks_frame, text="📊 Stock Market Data", 
                                           font=('Arial', 12, 'bold'), fg=self.fg_color, bg=self.bg_color)
        stocks_market_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Create treeview for stock data
        columns = ('Ticker', 'Company', 'Price', 'Change', '%Change', 'Volume', 'Signal')
        self.stocks_tree = ttk.Treeview(stocks_market_frame, columns=columns, show='headings', height=12)
        
        # Define headings
        self.stocks_tree.heading('Ticker', text='TICKER')
        self.stocks_tree.heading('Company', text='COMPANY')
        self.stocks_tree.heading('Price', text='PRICE')
        self.stocks_tree.heading('Change', text='CHANGE')
        self.stocks_tree.heading('%Change', text='%CHANGE')
        self.stocks_tree.heading('Volume', text='VOLUME')
        self.stocks_tree.heading('Signal', text='SIGNAL')
        
        # Configure columns
        self.stocks_tree.column('Ticker', width=80, anchor='center')
        self.stocks_tree.column('Company', width=120, anchor='w')
        self.stocks_tree.column('Price', width=100, anchor='center')
        self.stocks_tree.column('Change', width=90, anchor='center')
        self.stocks_tree.column('%Change', width=90, anchor='center')
        self.stocks_tree.column('Volume', width=100, anchor='center')
        self.stocks_tree.column('Signal', width=90, anchor='center')
        
        # Scrollbar
        stocks_scrollbar = ttk.Scrollbar(stocks_market_frame, orient=tk.VERTICAL, command=self.stocks_tree.yview)
        self.stocks_tree.configure(yscrollcommand=stocks_scrollbar.set)
        
        self.stocks_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        stocks_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        # Stock AI suggestions
        stock_ai_frame = tk.LabelFrame(stocks_frame, text="🤖 Stock AI Suggestions", 
                                       font=('Arial', 12, 'bold'), fg=self.fg_color, bg=self.bg_color)
        stock_ai_frame.pack(fill=tk.X, padx=10, pady=10)
        
        self.stock_ai_text = scrolledtext.ScrolledText(stock_ai_frame, height=5, wrap=tk.WORD,
                                                     bg='#161b22', fg=self.fg_color, font=('Courier', 9))
        self.stock_ai_text.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
    def create_crypto_tab(self):
        """Create the crypto tab."""
        crypto_frame = tk.Frame(self.notebook, bg=self.bg_color)
        self.notebook.add(crypto_frame, text="₿ CRYPTO")
        
        # Crypto market data
        crypto_market_frame = tk.LabelFrame(crypto_frame, text="📊 Cryptocurrency Market Data", 
                                           font=('Arial', 12, 'bold'), fg=self.fg_color, bg=self.bg_color)
        crypto_market_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Create treeview for crypto data
        columns = ('Ticker', 'Name', 'Price', 'Change', '%Change', 'Volume', 'Signal')
        self.crypto_tree = ttk.Treeview(crypto_market_frame, columns=columns, show='headings', height=12)
        
        # Define headings
        self.crypto_tree.heading('Ticker', text='TICKER')
        self.crypto_tree.heading('Name', text='NAME')
        self.crypto_tree.heading('Price', text='PRICE')
        self.crypto_tree.heading('Change', text='CHANGE')
        self.crypto_tree.heading('%Change', text='%CHANGE')
        self.crypto_tree.heading('Volume', text='VOLUME (24H)')
        self.crypto_tree.heading('Signal', text='SIGNAL')
        
        # Configure columns
        self.crypto_tree.column('Ticker', width=80, anchor='center')
        self.crypto_tree.column('Name', width=120, anchor='w')
        self.crypto_tree.column('Price', width=100, anchor='center')
        self.crypto_tree.column('Change', width=90, anchor='center')
        self.crypto_tree.column('%Change', width=90, anchor='center')
        self.crypto_tree.column('Volume', width=120, anchor='center')
        self.crypto_tree.column('Signal', width=90, anchor='center')
        
        # Scrollbar
        crypto_scrollbar = ttk.Scrollbar(crypto_market_frame, orient=tk.VERTICAL, command=self.crypto_tree.yview)
        self.crypto_tree.configure(yscrollcommand=crypto_scrollbar.set)
        
        self.crypto_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        crypto_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        # Crypto AI suggestions
        crypto_ai_frame = tk.LabelFrame(crypto_frame, text="🤖 Crypto AI Suggestions", 
                                        font=('Arial', 12, 'bold'), fg=self.fg_color, bg=self.bg_color)
        crypto_ai_frame.pack(fill=tk.X, padx=10, pady=10)
        
        self.crypto_ai_text = scrolledtext.ScrolledText(crypto_ai_frame, height=5, wrap=tk.WORD,
                                                      bg='#161b22', fg=self.fg_color, font=('Courier', 9))
        self.crypto_ai_text.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
    def create_trading_tab(self):
        """Create the trading tab."""
        trading_frame = tk.Frame(self.notebook, bg=self.bg_color)
        self.notebook.add(trading_frame, text="💼 TRADING")
        
        # Trade Execution Frame
        trade_frame = tk.LabelFrame(trading_frame, text="Execute Trade", 
                                    font=('Arial', 12, 'bold'), fg=self.fg_color, bg=self.bg_color)
        trade_frame.pack(fill=tk.X, padx=10, pady=10)
        
        # Market type selection
        tk.Label(trade_frame, text="Market:", font=('Arial', 11), fg=self.fg_color, bg=self.bg_color).grid(row=0, column=0, padx=10, pady=10, sticky='w')
        self.market_var = tk.StringVar(value="Stocks")
        market_frame = tk.Frame(trade_frame, bg=self.bg_color)
        market_frame.grid(row=0, column=1, padx=10, pady=10, sticky='w')
        tk.Radiobutton(market_frame, text="Stocks", variable=self.market_var, value="Stocks", 
                      command=self.update_ticker_combo, fg=self.fg_color, bg=self.bg_color, selectcolor=self.bg_color).pack(side=tk.LEFT)
        tk.Radiobutton(market_frame, text="Crypto", variable=self.market_var, value="Crypto", 
                      command=self.update_ticker_combo, fg=self.fg_color, bg=self.bg_color, selectcolor=self.bg_color).pack(side=tk.LEFT)
        
        # Ticker selection
        tk.Label(trade_frame, text="Ticker:", font=('Arial', 11), fg=self.fg_color, bg=self.bg_color).grid(row=1, column=0, padx=10, pady=10, sticky='w')
        self.ticker_var = tk.StringVar()
        self.ticker_combo = ttk.Combobox(trade_frame, textvariable=self.ticker_var, width=15, state='readonly')
        self.ticker_combo.grid(row=1, column=1, padx=10, pady=10, sticky='w')
        
        # Action selection
        tk.Label(trade_frame, text="Action:", font=('Arial', 11), fg=self.fg_color, bg=self.bg_color).grid(row=1, column=2, padx=10, pady=10, sticky='w')
        self.action_var = tk.StringVar(value="BUY")
        action_frame = tk.Frame(trade_frame, bg=self.bg_color)
        action_frame.grid(row=1, column=3, padx=10, pady=10, sticky='w')
        tk.Radiobutton(action_frame, text="BUY", variable=self.action_var, value="BUY", 
                      fg=self.green_color, bg=self.bg_color, selectcolor=self.bg_color).pack(side=tk.LEFT)
        tk.Radiobutton(action_frame, text="SELL", variable=self.action_var, value="SELL", 
                      fg=self.red_color, bg=self.bg_color, selectcolor=self.bg_color).pack(side=tk.LEFT)
        
        # Quantity input
        tk.Label(trade_frame, text="Quantity:", font=('Arial', 11), fg=self.fg_color, bg=self.bg_color).grid(row=2, column=0, padx=10, pady=10, sticky='w')
        self.quantity_var = tk.StringVar()
        quantity_entry = tk.Entry(trade_frame, textvariable=self.quantity_var, width=15, bg='#21262d', fg=self.fg_color)
        quantity_entry.grid(row=2, column=1, padx=10, pady=10, sticky='w')
        
        # Current price display
        self.current_price_label = tk.Label(trade_frame, text="Current Price: $---", 
                                           font=('Arial', 11), fg=self.fg_color, bg=self.bg_color)
        self.current_price_label.grid(row=2, column=2, padx=10, pady=10, sticky='w')
        
        # Execute button
        execute_btn = tk.Button(trade_frame, text="🚀 EXECUTE TRADE", command=self.execute_trade,
                               bg=self.blue_color, fg=self.fg_color, font=('Arial', 11, 'bold'),
                               padx=20, pady=10)
        execute_btn.grid(row=2, column=3, padx=10, pady=10)
        
        # Recent Trades Frame
        trades_frame = tk.LabelFrame(trading_frame, text="📈 Recent Trades", 
                                     font=('Arial', 12, 'bold'), fg=self.fg_color, bg=self.bg_color)
        trades_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Trades treeview
        trade_columns = ('Time', 'Market', 'Ticker', 'Action', 'Quantity', 'Price', 'Total')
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
        self.notebook.add(portfolio_frame, text="📋 PORTFOLIO")
        
        # Positions Frame
        positions_frame = tk.LabelFrame(portfolio_frame, text="Current Positions", 
                                       font=('Arial', 12, 'bold'), fg=self.fg_color, bg=self.bg_color)
        positions_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Positions treeview
        position_columns = ('Market', 'Ticker', 'Quantity', 'Avg Price', 'Current Price', 'P&L', '%P&L')
        self.positions_tree = ttk.Treeview(positions_frame, columns=position_columns, show='headings', height=15)
        
        for col in position_columns:
            self.positions_tree.heading(col, text=col.upper())
            self.positions_tree.column(col, width=110, anchor='center')
        
        positions_scrollbar = ttk.Scrollbar(positions_frame, orient=tk.VERTICAL, command=self.positions_tree.yview)
        self.positions_tree.configure(yscrollcommand=positions_scrollbar.set)
        
        self.positions_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        positions_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        # Performance Summary Frame
        perf_frame = tk.LabelFrame(portfolio_frame, text="Performance Summary", 
                                   font=('Arial', 12, 'bold'), fg=self.fg_color, bg=self.bg_color)
        perf_frame.pack(fill=tk.X, padx=10, pady=10)
        
        self.perf_text = scrolledtext.ScrolledText(perf_frame, height=8, wrap=tk.WORD,
                                                  bg='#161b22', fg=self.fg_color, font=('Courier', 9))
        self.perf_text.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
    def create_charts_tab(self):
        """Create the chart tab."""
        chart_frame = tk.Frame(self.notebook, bg=self.bg_color)
        self.notebook.add(chart_frame, text="📊 CHARTS")
        
        # Create matplotlib figure
        self.fig = Figure(figsize=(14, 8), facecolor=self.bg_color)
        
        # Portfolio value chart
        self.ax1 = self.fig.add_subplot(221, facecolor='#161b22')
        self.ax1.set_title('Portfolio Value Over Time', color=self.fg_color, fontsize=12)
        self.ax1.set_ylabel('Value ($)', color=self.fg_color)
        self.ax1.tick_params(colors=self.fg_color)
        
        # P&L chart
        self.ax2 = self.fig.add_subplot(222, facecolor='#161b22')
        self.ax2.set_title('Profit & Loss', color=self.fg_color, fontsize=12)
        self.ax2.set_ylabel('P&L ($)', color=self.fg_color)
        self.ax2.tick_params(colors=self.fg_color)
        
        # Asset allocation pie chart
        self.ax3 = self.fig.add_subplot(223, facecolor='#161b22')
        self.ax3.set_title('Asset Allocation', color=self.fg_color, fontsize=12)
        
        # Market performance comparison
        self.ax4 = self.fig.add_subplot(224, facecolor='#161b22')
        self.ax4.set_title('Market Performance', color=self.fg_color, fontsize=12)
        self.ax4.set_ylabel('Return %', color=self.fg_color)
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
        
    def get_realistic_market_data(self):
        """Generate realistic market data with small gradual changes."""
        # Update stock prices with realistic movements
        for ticker in self.current_stock_prices:
            # Small random walk with mean reversion
            base_price = self.stock_base_prices[ticker]
            current_price = self.current_stock_prices[ticker]
            
            # Realistic stock movement: 0.1% to 3% daily volatility
            change_percent = np.random.normal(0, 0.8)  # 0.8% standard deviation
            change_percent = max(-3, min(3, change_percent))  # Clamp to ±3%
            
            # Apply change with slight mean reversion
            new_price = current_price * (1 + change_percent / 100)
            mean_reversion_factor = 0.02
            new_price = new_price * (1 - mean_reversion_factor) + base_price * mean_reversion_factor
            
            self.current_stock_prices[ticker] = round(new_price, 2)
        
        # Update crypto prices with realistic movements
        for ticker in self.current_crypto_prices:
            # Crypto is more volatile but still realistic
            base_price = self.crypto_base_prices[ticker]
            current_price = self.current_crypto_prices[ticker]
            
            # Crypto movement: 0.5% to 8% daily volatility
            change_percent = np.random.normal(0, 2.5)  # 2.5% standard deviation
            change_percent = max(-8, min(8, change_percent))  # Clamp to ±8%
            
            # Apply change with mean reversion
            new_price = current_price * (1 + change_percent / 100)
            mean_reversion_factor = 0.01
            new_price = new_price * (1 - mean_reversion_factor) + base_price * mean_reversion_factor
            
            # Format crypto prices appropriately
            if ticker in ["BTC", "ETH"]:
                self.current_crypto_prices[ticker] = round(new_price, 2)
            else:
                self.current_crypto_prices[ticker] = round(new_price, 4)
        
        # Create data dictionaries
        stock_names = {
            "AAPL": "Apple Inc.", "GOOGL": "Alphabet Inc.", "MSFT": "Microsoft Corp.",
            "TSLA": "Tesla Inc.", "AMZN": "Amazon.com Inc.", "NVDA": "NVIDIA Corp.",
            "META": "Meta Platforms", "NFLX": "Netflix Inc."
        }
        
        crypto_names = {
            "BTC": "Bitcoin", "ETH": "Ethereum", "BNB": "Binance Coin", "SOL": "Solana",
            "ADA": "Cardano", "XRP": "Ripple", "DOT": "Polkadot", "MATIC": "Polygon"
        }
        
        self.stock_data = {}
        for ticker, price in self.current_stock_prices.items():
            base_price = self.stock_base_prices[ticker]
            change = price - base_price
            change_percent = (change / base_price) * 100
            
            self.stock_data[ticker] = {
                "price": price,
                "change": round(change, 2),
                "change_percent": round(change_percent, 2),
                "volume": np.random.randint(1000000, 50000000),  # Realistic volumes
                "company": stock_names[ticker]
            }
        
        self.crypto_data = {}
        for ticker, price in self.current_crypto_prices.items():
            base_price = self.crypto_base_prices[ticker]
            change = price - base_price
            change_percent = (change / base_price) * 100
            
            self.crypto_data[ticker] = {
                "price": price,
                "change": round(change, 4 if price < 10 else 2),
                "change_percent": round(change_percent, 2),
                "volume": np.random.randint(100000000, 5000000000),  # Crypto volumes
                "name": crypto_names[ticker]
            }
    
    def generate_ai_suggestions(self):
        """Generate realistic AI trading suggestions."""
        self.suggestions = {}
        
        # Stock suggestions (more conservative)
        for ticker, data in self.stock_data.items():
            change_percent = data["change_percent"]
            
            if change_percent > 1.5:
                action = "BUY"
                confidence = min(0.85, abs(change_percent) / 3)
                reason = f"Stock showing upward momentum ({change_percent:+.2f}%)"
            elif change_percent < -1.5:
                action = "SELL"
                confidence = min(0.85, abs(change_percent) / 3)
                reason = f"Stock showing downward pressure ({change_percent:+.2f}%)"
            else:
                action = "HOLD"
                confidence = 0.5
                reason = "Stock trading in normal range"
            
            max_position_value = self.portfolio["cash"] * 0.15  # Max 15% per stock
            suggested_size = int(max_position_value / data["price"])
            
            self.suggestions[f"stock_{ticker}"] = {
                "action": action,
                "confidence": round(confidence, 2),
                "reason": reason,
                "suggested_size": suggested_size,
                "estimated_cost": round(suggested_size * data["price"], 2),
                "risk_level": "HIGH" if confidence > 0.7 else "MEDIUM" if confidence > 0.5 else "LOW",
                "market": "Stocks"
            }
        
        # Crypto suggestions (more aggressive due to volatility)
        for ticker, data in self.crypto_data.items():
            change_percent = data["change_percent"]
            
            if change_percent > 3.0:
                action = "BUY"
                confidence = min(0.90, abs(change_percent) / 5)
                reason = f"Crypto showing strong momentum ({change_percent:+.2f}%)"
            elif change_percent < -3.0:
                action = "SELL"
                confidence = min(0.90, abs(change_percent) / 5)
                reason = f"Crypto experiencing correction ({change_percent:+.2f}%)"
            else:
                action = "HOLD"
                confidence = 0.5
                reason = "Crypto in consolidation phase"
            
            max_position_value = self.portfolio["cash"] * 0.10  # Max 10% per crypto
            suggested_size = int(max_position_value / data["price"])
            
            self.suggestions[f"crypto_{ticker}"] = {
                "action": action,
                "confidence": round(confidence, 2),
                "reason": reason,
                "suggested_size": suggested_size,
                "estimated_cost": round(suggested_size * data["price"], 2),
                "risk_level": "HIGH" if confidence > 0.7 else "MEDIUM" if confidence > 0.5 else "LOW",
                "market": "Crypto"
            }
    
    def update_display(self):
        """Update all display elements."""
        try:
            # Update portfolio labels
            pnl_color = self.green_color if self.portfolio['pnl'] >= 0 else self.red_color
            self.cash_label.config(text=f"💰 Cash: ${self.portfolio['cash']:,.2f}")
            self.total_label.config(text=f"📊 Total Value: ${self.portfolio['total_value']:,.2f}")
            self.pnl_label.config(text=f"📈 P&L: ${self.portfolio['pnl']:,.2f} ({self.portfolio['pnl_percent']:+.2f}%)", 
                                 fg=pnl_color)
            self.positions_label.config(text=f"📋 Positions: {len(self.portfolio['positions'])}")
            
            # Update stock tree
            for item in self.stocks_tree.get_children():
                self.stocks_tree.delete(item)
            
            for ticker, data in self.stock_data.items():
                signal = "🟢 BUY" if data["change_percent"] > 1.5 else "🔴 SELL" if data["change_percent"] < -1.5 else "🟡 HOLD"
                change_str = f"+${data['change']}" if data['change'] >= 0 else f"-${abs(data['change'])}"
                
                tag = 'green' if data["change_percent"] > 0 else 'red' if data["change_percent"] < 0 else 'neutral'
                
                self.stocks_tree.insert('', 'end', values=(
                    ticker,
                    data["company"],
                    f"${data['price']:.2f}",
                    change_str,
                    f"{data['change_percent']:+.2f}%",
                    f"{data['volume']:,}",
                    signal
                ), tags=(tag,))
            
            self.stocks_tree.tag_configure('green', foreground=self.green_color)
            self.stocks_tree.tag_configure('red', foreground=self.red_color)
            self.stocks_tree.tag_configure('neutral', foreground=self.fg_color)
            
            # Update crypto tree
            for item in self.crypto_tree.get_children():
                self.crypto_tree.delete(item)
            
            for ticker, data in self.crypto_data.items():
                signal = "🟢 BUY" if data["change_percent"] > 3.0 else "🔴 SELL" if data["change_percent"] < -3.0 else "🟡 HOLD"
                change_str = f"+${data['change']}" if data['change'] >= 0 else f"-${abs(data['change'])}"
                
                tag = 'green' if data["change_percent"] > 0 else 'red' if data["change_percent"] < 0 else 'neutral'
                
                self.crypto_tree.insert('', 'end', values=(
                    ticker,
                    data["name"],
                    f"${data['price']:.4f}" if data['price'] < 10 else f"${data['price']:.2f}",
                    change_str,
                    f"{data['change_percent']:+.2f}%",
                    f"{data['volume']:,}",
                    signal
                ), tags=(tag,))
            
            self.crypto_tree.tag_configure('green', foreground=self.green_color)
            self.crypto_tree.tag_configure('red', foreground=self.red_color)
            self.crypto_tree.tag_configure('neutral', foreground=self.fg_color)
            
            # Update AI suggestions
            self.update_ai_suggestions_display()
            
            # Update positions and trades
            self.update_positions_display()
            self.update_trades_display()
            
            # Update performance summary
            self.update_performance_summary()
            
            # Update charts
            self.update_charts()
            
        except Exception as e:
            print(f"Error updating display: {e}")
    
    def update_ai_suggestions_display(self):
        """Update AI suggestions display."""
        # Stock suggestions
        self.stock_ai_text.delete(1.0, tk.END)
        for key, suggestion in self.suggestions.items():
            if key.startswith("stock_"):
                ticker = key.replace("stock_", "")
                action_emoji = {"BUY": "🟢", "SELL": "🔴", "HOLD": "🟡"}[suggestion["action"]]
                self.stock_ai_text.insert(tk.END, f"{action_emoji} {ticker}: {suggestion['action']} ")
                self.stock_ai_text.insert(tk.END, f"(Conf: {suggestion['confidence']:.2f}, ")
                self.stock_ai_text.insert(tk.END, f"Risk: {suggestion['risk_level']})\n")
                self.stock_ai_text.insert(tk.END, f"    {suggestion['reason']}\n\n")
        
        # Crypto suggestions
        self.crypto_ai_text.delete(1.0, tk.END)
        for key, suggestion in self.suggestions.items():
            if key.startswith("crypto_"):
                ticker = key.replace("crypto_", "")
                action_emoji = {"BUY": "🟢", "SELL": "🔴", "HOLD": "🟡"}[suggestion["action"]]
                self.crypto_ai_text.insert(tk.END, f"{action_emoji} {ticker}: {suggestion['action']} ")
                self.crypto_ai_text.insert(tk.END, f"(Conf: {suggestion['confidence']:.2f}, ")
                self.crypto_ai_text.insert(tk.END, f"Risk: {suggestion['risk_level']})\n")
                self.crypto_ai_text.insert(tk.END, f"    {suggestion['reason']}\n\n")
    
    def update_positions_display(self):
        """Update positions display."""
        for item in self.positions_tree.get_children():
            self.positions_tree.delete(item)
        
        for ticker, position in self.portfolio["positions"].items():
            market = "Crypto" if ticker in self.current_crypto_prices else "Stocks"
            avg_price = position["avg_price"]
            quantity = position["quantity"]
            
            if ticker in self.current_stock_prices:
                current_price = self.current_stock_prices[ticker]
            elif ticker in self.current_crypto_prices:
                current_price = self.current_crypto_prices[ticker]
            else:
                current_price = avg_price
            
            pnl = (current_price - avg_price) * quantity
            pnl_percent = ((current_price - avg_price) / avg_price) * 100
            
            pnl_str = f"+${pnl:,.2f}" if pnl >= 0 else f"-${abs(pnl):,.2f}"
            pnl_pct_str = f"+{pnl_percent:+.2f}%" if pnl_percent >= 0 else f"{pnl_percent:+.2f}%"
            
            tag = 'green' if pnl >= 0 else 'red'
            
            self.positions_tree.insert('', 'end', values=(
                market,
                ticker,
                quantity,
                f"${avg_price:.4f}" if avg_price < 10 else f"${avg_price:.2f}",
                f"${current_price:.4f}" if current_price < 10 else f"${current_price:.2f}",
                pnl_str,
                pnl_pct_str
            ), tags=(tag,))
        
        self.positions_tree.tag_configure('green', foreground=self.green_color)
        self.positions_tree.tag_configure('red', foreground=self.red_color)
    
    def update_trades_display(self):
        """Update trades display."""
        for item in self.trades_tree.get_children():
            self.trades_tree.delete(item)
        
        for trade in self.trades[-20:]:  # Show last 20 trades
            time_str = trade["timestamp"].strftime("%H:%M:%S")
            market = "Crypto" if trade["ticker"] in self.current_crypto_prices else "Stocks"
            action_emoji = {"BUY": "🟢", "SELL": "🔴"}[trade["action"]]
            
            self.trades_tree.insert('', 'end', values=(
                time_str,
                market,
                trade["ticker"],
                f"{action_emoji} {trade['action']}",
                trade["quantity"],
                f"${trade['price']:.4f}" if trade['price'] < 10 else f"${trade['price']:.2f}",
                f"${trade['total']:,.2f}"
            ))
    
    def update_performance_summary(self):
        """Update performance summary."""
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
            stock_positions = sum(1 for t in self.portfolio["positions"] if t in self.current_stock_prices)
            crypto_positions = sum(1 for t in self.portfolio["positions"] if t in self.current_crypto_prices)
            
            self.perf_text.insert(tk.END, "📋 POSITION BREAKDOWN\n")
            self.perf_text.insert(tk.END, "=" * 50 + "\n")
            self.perf_text.insert(tk.END, f"Total Positions: {len(self.portfolio['positions'])}\n")
            self.perf_text.insert(tk.END, f"Stock Positions: {stock_positions}\n")
            self.perf_text.insert(tk.END, f"Crypto Positions: {crypto_positions}\n")
    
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
            self.ax1.set_title('Portfolio Value Over Time', color=self.fg_color, fontsize=12)
            self.ax1.set_ylabel('Value ($)', color=self.fg_color)
            self.ax1.grid(True, alpha=0.3)
            self.ax1.set_facecolor('#161b22')
            
            # Clear and update P&L chart
            self.ax2.clear()
            self.ax2.plot(self.time_history, self.pnl_history, color=self.blue_color, linewidth=2)
            self.ax2.axhline(y=0, color=self.fg_color, linestyle='--', alpha=0.5)
            self.ax2.set_title('Profit & Loss', color=self.fg_color, fontsize=12)
            self.ax2.set_ylabel('P&L ($)', color=self.fg_color)
            self.ax2.grid(True, alpha=0.3)
            self.ax2.set_facecolor('#161b22')
            
            # Update asset allocation pie chart
            self.ax3.clear()
            if self.portfolio["positions"]:
                labels = []
                sizes = []
                colors = []
                
                for ticker, position in self.portfolio["positions"].items():
                    if ticker in self.current_stock_prices:
                        value = position["quantity"] * self.current_stock_prices[ticker]
                        labels.append(f"{ticker} (Stock)")
                    elif ticker in self.current_crypto_prices:
                        value = position["quantity"] * self.current_crypto_prices[ticker]
                        labels.append(f"{ticker} (Crypto)")
                    else:
                        continue
                    
                    sizes.append(value)
                    colors.append(self.green_color if value > 0 else self.red_color)
                
                if labels:
                    self.ax3.pie(sizes, labels=labels, colors=colors, autopct='%1.1f%%', startangle=90)
                else:
                    self.ax3.text(0.5, 0.5, 'No Positions', ha='center', va='center', color=self.fg_color, transform=self.ax3.transAxes)
            else:
                self.ax3.text(0.5, 0.5, 'No Positions', ha='center', va='center', color=self.fg_color, transform=self.ax3.transAxes)
            
            self.ax3.set_title('Asset Allocation', color=self.fg_color, fontsize=12)
            
            # Market performance comparison
            self.ax4.clear()
            stock_returns = []
            crypto_returns = []
            stock_labels = []
            crypto_labels = []
            
            for ticker, data in self.stock_data.items():
                stock_returns.append(data["change_percent"])
                stock_labels.append(ticker)
            
            for ticker, data in self.crypto_data.items():
                crypto_returns.append(data["change_percent"])
                crypto_labels.append(ticker)
            
            x_pos = np.arange(len(stock_labels))
            self.ax4.bar(x_pos - 0.2, stock_returns, 0.4, label='Stocks', color=self.blue_color, alpha=0.7)
            
            x_pos_crypto = np.arange(len(crypto_labels))
            self.ax4.bar(x_pos_crypto + 0.2, crypto_returns, 0.4, label='Crypto', color=self.yellow_color, alpha=0.7)
            
            self.ax4.set_title('Market Performance (%)', color=self.fg_color, fontsize=12)
            self.ax4.set_ylabel('Return %', color=self.fg_color)
            self.ax4.axhline(y=0, color=self.fg_color, linestyle='--', alpha=0.5)
            self.ax4.legend()
            self.ax4.grid(True, alpha=0.3)
            self.ax4.set_facecolor('#161b22')
            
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
    
    def update_ticker_combo(self):
        """Update ticker combobox based on selected market."""
        market = self.market_var.get()
        
        if market == "Stocks":
            tickers = list(self.current_stock_prices.keys())
        else:
            tickers = list(self.current_crypto_prices.keys())
        
        self.ticker_combo['values'] = tickers
        if tickers and not self.ticker_var.get():
            self.ticker_combo.set(tickers[0])
        
        # Update current price display
        self.update_current_price_display()
    
    def update_current_price_display(self, event=None):
        """Update current price display when ticker changes."""
        ticker = self.ticker_var.get()
        market = self.market_var.get()
        
        if market == "Stocks" and ticker in self.current_stock_prices:
            price = self.current_stock_prices[ticker]
            self.current_price_label.config(text=f"Current Price: ${price:.2f}")
        elif market == "Crypto" and ticker in self.current_crypto_prices:
            price = self.current_crypto_prices[ticker]
            price_str = f"${price:.4f}" if price < 10 else f"${price:.2f}"
            self.current_price_label.config(text=f"Current Price: {price_str}")
        else:
            self.current_price_label.config(text="Current Price: $---")
    
    def execute_trade(self):
        """Execute a trade."""
        try:
            ticker = self.ticker_var.get()
            action = self.action_var.get()
            market = self.market_var.get()
            quantity_str = self.quantity_var.get()
            
            if not ticker or not quantity_str:
                messagebox.showerror("Error", "Please select ticker and enter quantity")
                return
            
            quantity = int(quantity_str)
            
            # Get current price
            if market == "Stocks" and ticker in self.current_stock_prices:
                price = self.current_stock_prices[ticker]
            elif market == "Crypto" and ticker in self.current_crypto_prices:
                price = self.current_crypto_prices[ticker]
            else:
                messagebox.showerror("Error", f"Ticker {ticker} not found")
                return
            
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
                    
                    messagebox.showinfo("Success", f"✅ BOUGHT {quantity} shares of {ticker} at ${price:.4f}")
                    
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
                    
                    messagebox.showinfo("Success", f"✅ SOLD {quantity} shares of {ticker} at ${price:.4f}")
                    
                else:
                    current_qty = self.portfolio["positions"].get(ticker, {}).get("quantity", 0)
                    messagebox.showerror("Error", f"Insufficient position: Have {current_qty} shares")
            
            # Clear inputs
            self.quantity_var.set("")
            
        except ValueError:
            messagebox.showerror("Error", "Please enter a valid quantity")
        except Exception as e:
            messagebox.showerror("Error", f"Trade execution failed: {e}")
    
    def data_update_loop(self):
        """Background thread for updating data."""
        while self.running:
            try:
                # Update market data with realistic movements
                self.get_realistic_market_data()
                self.generate_ai_suggestions()
                
                # Update portfolio value
                total_value = self.portfolio["cash"]
                for ticker, position in self.portfolio["positions"].items():
                    if ticker in self.current_stock_prices:
                        current_price = self.current_stock_prices[ticker]
                    elif ticker in self.current_crypto_prices:
                        current_price = self.current_crypto_prices[ticker]
                    else:
                        continue
                    
                    position_value = current_price * position["quantity"]
                    total_value += position_value
                
                self.portfolio["total_value"] = total_value
                self.portfolio["pnl"] = total_value - 100000.0
                self.portfolio["pnl_percent"] = (self.portfolio["pnl"] / 100000.0) * 100
                
                # Update GUI in main thread
                self.root.after(0, self.update_display)
                
                time.sleep(5)  # Update every 5 seconds for more realistic experience
                
            except Exception as e:
                print(f"Error in data update: {e}")
                time.sleep(5)
    
    def start_data_updates(self):
        """Start the background data update thread."""
        update_thread = threading.Thread(target=self.data_update_loop, daemon=True)
        update_thread.start()
        
        # Bind ticker selection change
        self.ticker_combo.bind('<<ComboboxSelected>>', self.update_current_price_display)
    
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
            
            session_file = os.path.join(MODEL_DIR, "realistic_trading_session.json")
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
    
    print("🚀 Starting REALISTIC Paper Trading Interface...")
    print("📈 Realistic price movements (small gradual changes)")
    print("📊 Separate tabs for Stocks and Crypto")
    print("💰 $100,000 virtual portfolio")
    print("🤖 AI trading suggestions")
    print("📈 Real-time charts")
    print()
    
    app = RealisticGUITrading()
    app.run()


if __name__ == "__main__":
    main()
