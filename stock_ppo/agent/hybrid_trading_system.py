"""
hybrid_trading_system.py - Hybrid RL + Chat Model Trading System.

This module implements a hybrid approach that combines:
1. RL agents for pattern recognition and adaptive learning
2. Chat models with MCP for market analysis and insights
3. Ensemble meta-controller for optimal decision making

The best of both worlds: RL's adaptability + Chat models' interpretability.
"""

import os
import sys
from typing import Dict, List, Tuple, Optional, Any, Union
from dataclasses import dataclass
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import json
import asyncio
import aiohttp
from collections import defaultdict, deque
import warnings
warnings.filterwarnings('ignore')

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from config import ALL_TICKERS, TICKERS_CRYPTO, MODEL_DIR
from agent.multi_source_rl import MultiSourceRLSystem, MultiSourceConfig
from agent.multi_source_integration import MultiSourceTradingSystem


@dataclass
class HybridConfig:
    """Configuration for hybrid trading system."""
    
    # RL Configuration
    rl_enabled: bool = True
    rl_weight: float = 0.6  # 60% weight to RL decisions
    
    # Chat Model Configuration
    chat_model_enabled: bool = True
    chat_model_weight: float = 0.4  # 40% weight to chat model
    chat_model_provider: str = "openai"  # openai, anthropic, local
    
    # MCP Server Configuration
    mcp_server_enabled: bool = True
    mcp_server_url: str = "http://localhost:8080"
    mcp_timeout: int = 30
    
    # Decision Making
    confidence_threshold: float = 0.7
    disagreement_threshold: float = 0.3
    fallback_strategy: str = "conservative"  # aggressive, conservative, balanced
    
    # Learning
    rl_learning_rate: float = 0.001
    chat_model_fine_tuning: bool = False
    adaptive_weights: bool = True


class ChatModelInterface:
    """Interface for chat model integration with MCP server."""
    
    def __init__(self, config: HybridConfig):
        self.config = config
        self.session = None
        self.conversation_history = defaultdict(list)
        self.performance_tracking = defaultdict(list)
        
    async def initialize(self):
        """Initialize the chat model interface."""
        self.session = aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=self.config.mcp_timeout)
        )
        print("[ChatModel] Initialized with MCP server")
    
    async def get_trading_suggestion(self, 
                                   ticker: str, 
                                   market_data: Dict[str, Any],
                                   context: str = "") -> Dict[str, Any]:
        """Get trading suggestion from chat model via MCP server."""
        
        if not self.config.chat_model_enabled:
            return {"suggestion": "HOLD", "confidence": 0.5, "reasoning": "Chat model disabled"}
        
        try:
            # Prepare prompt for chat model
            prompt = self._prepare_trading_prompt(ticker, market_data, context)
            
            # Call MCP server
            response = await self._call_mcp_server(prompt)
            
            # Parse response
            suggestion = self._parse_chat_response(response, ticker)
            
            # Track performance
            self.performance_tracking[ticker].append({
                "timestamp": datetime.now(),
                "suggestion": suggestion["suggestion"],
                "confidence": suggestion["confidence"]
            })
            
            return suggestion
            
        except Exception as e:
            print(f"[ChatModel] Error getting suggestion for {ticker}: {e}")
            return {"suggestion": "HOLD", "confidence": 0.3, "reasoning": f"Error: {str(e)}"}
    
    def _prepare_trading_prompt(self, ticker: str, market_data: Dict[str, Any], context: str) -> str:
        """Prepare comprehensive trading prompt for chat model."""
        
        prompt = f"""
You are an expert cryptocurrency trading analyst. Analyze the following data for {ticker} and provide a trading recommendation.

MARKET DATA:
{self._format_market_data(market_data)}

CURRENT CONTEXT:
{context}

ANALYSIS REQUIREMENTS:
1. Analyze technical indicators and patterns
2. Consider market sentiment and news
3. Evaluate risk/reward ratio
4. Consider current market conditions
5. Provide specific recommendation

RESPONSE FORMAT:
SUGGESTION: [BUY/SELL/HOLD]
CONFIDENCE: [0.0-1.0]
REASONING: [Detailed analysis in 2-3 sentences]
RISK_LEVEL: [LOW/MEDIUM/HIGH]
PRICE_TARGET: [Specific price target if applicable]
TIME_HORIZON: [SHORT/MEDIUM/LONG]

Please provide your analysis:
"""
        return prompt
    
    def _format_market_data(self, market_data: Dict[str, Any]) -> str:
        """Format market data for chat model prompt."""
        
        formatted = []
        
        # Price data
        if "price" in market_data:
            price_info = market_data["price"]
            formatted.append(f"Current Price: ${price_info.get('current', 'N/A')}")
            formatted.append(f"24h Change: {price_info.get('change_24h', 'N/A')}%")
            formatted.append(f"Volume: ${price_info.get('volume_24h', 'N/A')}")
        
        # Technical indicators
        if "technical" in market_data:
            tech = market_data["technical"]
            formatted.append(f"RSI: {tech.get('rsi', 'N/A')}")
            formatted.append(f"MACD: {tech.get('macd', 'N/A')}")
            formatted.append(f"Moving Averages: {tech.get('ma_signal', 'N/A')}")
        
        # Sentiment data
        if "sentiment" in market_data:
            sent = market_data["sentiment"]
            formatted.append(f"Sentiment Score: {sent.get('score', 'N/A')}")
            formatted.append(f"News Sentiment: {sent.get('news', 'N/A')}")
            formatted.append(f"Social Sentiment: {sent.get('social', 'N/A')}")
        
        # On-chain data (for crypto)
        if "onchain" in market_data:
            onchain = market_data["onchain"]
            formatted.append(f"Active Addresses: {onchain.get('active_addresses', 'N/A')}")
            formatted.append(f"Network Utilization: {onchain.get('utilization', 'N/A')}%")
            formatted.append(f"Exchange Flow: {onchain.get('net_flow', 'N/A')}")
        
        return "\n".join(formatted)
    
    async def _call_mcp_server(self, prompt: str) -> str:
        """Call MCP server with the prompt."""
        
        payload = {
            "model": self.config.chat_model_provider,
            "prompt": prompt,
            "max_tokens": 500,
            "temperature": 0.3  # Lower temperature for more consistent responses
        }
        
        async with self.session.post(
            f"{self.config.mcp_server_url}/chat",
            json=payload
        ) as response:
            if response.status == 200:
                result = await response.json()
                return result.get("response", "")
            else:
                raise Exception(f"MCP server error: {response.status}")
    
    def _parse_chat_response(self, response: str, ticker: str) -> Dict[str, Any]:
        """Parse chat model response into structured format."""
        
        # Initialize default response
        parsed = {
            "suggestion": "HOLD",
            "confidence": 0.5,
            "reasoning": "Unable to parse response",
            "risk_level": "MEDIUM",
            "price_target": None,
            "time_horizon": "MEDIUM"
        }
        
        try:
            # Parse suggestion
            if "SUGGESTION:" in response:
                suggestion_line = response.split("SUGGESTION:")[1].split("\n")[0].strip()
                if "BUY" in suggestion_line.upper():
                    parsed["suggestion"] = "BUY"
                elif "SELL" in suggestion_line.upper():
                    parsed["suggestion"] = "SELL"
                else:
                    parsed["suggestion"] = "HOLD"
            
            # Parse confidence
            if "CONFIDENCE:" in response:
                confidence_line = response.split("CONFIDENCE:")[1].split("\n")[0].strip()
                try:
                    confidence = float(confidence_line)
                    parsed["confidence"] = np.clip(confidence, 0.0, 1.0)
                except:
                    pass
            
            # Parse reasoning
            if "REASONING:" in response:
                reasoning_start = response.find("REASONING:") + len("REASONING:")
                reasoning_end = response.find("\n", reasoning_start)
                if reasoning_end == -1:
                    reasoning_end = len(response)
                parsed["reasoning"] = response[reasoning_start:reasoning_end].strip()
            
            # Parse risk level
            if "RISK_LEVEL:" in response:
                risk_line = response.split("RISK_LEVEL:")[1].split("\n")[0].strip()
                if risk_line.upper() in ["LOW", "MEDIUM", "HIGH"]:
                    parsed["risk_level"] = risk_line.upper()
            
            # Parse price target
            if "PRICE_TARGET:" in response:
                target_line = response.split("PRICE_TARGET:")[1].split("\n")[0].strip()
                try:
                    # Extract numeric value
                    import re
                    numbers = re.findall(r'[\d,.]+', target_line)
                    if numbers:
                        parsed["price_target"] = float(numbers[0].replace(',', ''))
                except:
                    pass
            
            # Parse time horizon
            if "TIME_HORIZON:" in response:
                horizon_line = response.split("TIME_HORIZON:")[1].split("\n")[0].strip()
                if horizon_line.upper() in ["SHORT", "MEDIUM", "LONG"]:
                    parsed["time_horizon"] = horizon_line.upper()
            
        except Exception as e:
            print(f"[ChatModel] Error parsing response: {e}")
        
        return parsed
    
    async def close(self):
        """Close the session."""
        if self.session:
            await self.session.close()


class HybridTradingSystem:
    """Hybrid trading system combining RL and Chat Model approaches."""
    
    def __init__(self, config: HybridConfig = None):
        self.config = config or HybridConfig()
        
        # Initialize components
        self.rl_system = None
        self.chat_model = ChatModelInterface(self.config)
        
        # Performance tracking
        self.decision_history = []
        self.performance_comparison = {
            "rl_performance": deque(maxlen=100),
            "chat_performance": deque(maxlen=100),
            "hybrid_performance": deque(maxlen=100)
        }
        
        # Adaptive weights
        self.current_weights = {
            "rl": self.config.rl_weight,
            "chat": self.config.chat_model_weight
        }
    
    async def initialize(self):
        """Initialize the hybrid trading system."""
        print("[HybridSystem] Initializing Hybrid Trading System...")
        
        # Initialize RL system if enabled
        if self.config.rl_enabled:
            print("  • Initializing RL system...")
            rl_config = MultiSourceConfig(
                ensemble_method="attention",
                agent_weights={"price": 0.3, "sentiment": 0.3, "onchain": 0.2, "fundamental": 0.2}
            )
            self.rl_system = MultiSourceRLSystem(rl_config)
        
        # Initialize chat model if enabled
        if self.config.chat_model_enabled:
            print("  • Initializing Chat Model with MCP...")
            await self.chat_model.initialize()
        
        print("[HybridSystem] Initialization complete!")
    
    async def get_hybrid_decision(self, 
                                ticker: str, 
                                market_data: Dict[str, Any],
                                context: str = "") -> Dict[str, Any]:
        """Get hybrid trading decision combining RL and Chat Model."""
        
        decision = {
            "ticker": ticker,
            "timestamp": datetime.now(),
            "rl_decision": None,
            "chat_decision": None,
            "hybrid_decision": None,
            "confidence": 0.0,
            "reasoning": ""
        }
        
        # Get RL decision
        rl_decision = None
        if self.config.rl_enabled and self.rl_system:
            rl_decision = await self._get_rl_decision(ticker, market_data)
            decision["rl_decision"] = rl_decision
        
        # Get Chat Model decision
        chat_decision = None
        if self.config.chat_model_enabled:
            chat_decision = await self.chat_model.get_trading_suggestion(ticker, market_data, context)
            decision["chat_decision"] = chat_decision
        
        # Combine decisions
        hybrid_decision = self._combine_decisions(rl_decision, chat_decision)
        decision["hybrid_decision"] = hybrid_decision
        decision["confidence"] = hybrid_decision["confidence"]
        decision["reasoning"] = hybrid_decision["reasoning"]
        
        # Store decision
        self.decision_history.append(decision)
        
        return decision
    
    async def _get_rl_decision(self, ticker: str, market_data: Dict[str, Any]) -> Dict[str, Any]:
        """Get decision from RL system."""
        
        try:
            # This would integrate with your existing RL system
            # For now, return a simulated RL decision
            
            # Simulate RL processing
            price_action = np.random.normal(0, 0.5)  # RL action
            confidence = min(abs(price_action) * 2, 1.0)
            
            if price_action > 0.2:
                suggestion = "BUY"
            elif price_action < -0.2:
                suggestion = "SELL"
            else:
                suggestion = "HOLD"
            
            return {
                "suggestion": suggestion,
                "confidence": confidence,
                "action_value": price_action,
                "reasoning": f"RL model detected {'bullish' if suggestion == 'BUY' else 'bearish' if suggestion == 'SELL' else 'neutral'} pattern with {confidence:.2f} confidence"
            }
            
        except Exception as e:
            print(f"[HybridSystem] RL decision error: {e}")
            return {
                "suggestion": "HOLD",
                "confidence": 0.3,
                "reasoning": f"RL error: {str(e)}"
            }
    
    def _combine_decisions(self, 
                          rl_decision: Dict[str, Any] = None, 
                          chat_decision: Dict[str, Any] = None) -> Dict[str, Any]:
        """Combine RL and Chat Model decisions."""
        
        # Handle missing decisions
        if rl_decision is None and chat_decision is None:
            return {
                "suggestion": "HOLD",
                "confidence": 0.3,
                "reasoning": "Both systems unavailable"
            }
        
        if rl_decision is None:
            return {
                "suggestion": chat_decision["suggestion"],
                "confidence": chat_decision["confidence"] * 0.8,  # Reduce confidence when only chat available
                "reasoning": f"Chat Model only: {chat_decision['reasoning']}"
            }
        
        if chat_decision is None:
            return {
                "suggestion": rl_decision["suggestion"],
                "confidence": rl_decision["confidence"] * 0.8,  # Reduce confidence when only RL available
                "reasoning": f"RL only: {rl_decision['reasoning']}"
            }
        
        # Both decisions available - combine them
        rl_suggestion = rl_decision["suggestion"]
        chat_suggestion = chat_decision["suggestion"]
        rl_confidence = rl_decision["confidence"]
        chat_confidence = chat_decision["confidence"]
        
        # Check for agreement
        if rl_suggestion == chat_suggestion:
            # Both agree - high confidence
            combined_confidence = min((rl_confidence + chat_confidence) / 2 * 1.2, 1.0)
            
            return {
                "suggestion": rl_suggestion,
                "confidence": combined_confidence,
                "reasoning": f"Both RL and Chat Model agree on {rl_suggestion}. RL: {rl_decision['reasoning']} Chat: {chat_decision['reasoning']}"
            }
        else:
            # Disagreement - use weighted approach
            rl_weight = self.current_weights["rl"]
            chat_weight = self.current_weights["chat"]
            
            # Convert suggestions to numeric values
            suggestion_values = {"BUY": 1, "HOLD": 0, "SELL": -1}
            rl_value = suggestion_values.get(rl_suggestion, 0) * rl_confidence
            chat_value = suggestion_values.get(chat_suggestion, 0) * chat_confidence
            
            combined_value = rl_value * rl_weight + chat_value * chat_weight
            combined_confidence = (rl_confidence * rl_weight + chat_confidence * chat_weight) * 0.7  # Reduce confidence on disagreement
            
            # Convert back to suggestion
            if combined_value > 0.3:
                final_suggestion = "BUY"
            elif combined_value < -0.3:
                final_suggestion = "SELL"
            else:
                final_suggestion = "HOLD"
            
            return {
                "suggestion": final_suggestion,
                "confidence": combined_confidence,
                "reasoning": f"Disagreement detected. RL: {rl_suggestion} ({rl_confidence:.2f}), Chat: {chat_suggestion} ({chat_confidence:.2f}). Final: {final_suggestion} based on weighted combination."
            }
    
    def update_performance(self, ticker: str, actual_outcome: float, decision: Dict[str, Any]):
        """Update performance tracking based on actual outcomes."""
        
        # Calculate performance for each system
        performance = {
            "timestamp": datetime.now(),
            "ticker": ticker,
            "actual_outcome": actual_outcome
        }
        
        # RL performance
        if decision["rl_decision"]:
            rl_correct = self._evaluate_decision_correctness(
                decision["rl_decision"]["suggestion"], actual_outcome
            )
            self.performance_comparison["rl_performance"].append(rl_correct)
            performance["rl_correct"] = rl_correct
        
        # Chat performance
        if decision["chat_decision"]:
            chat_correct = self._evaluate_decision_correctness(
                decision["chat_decision"]["suggestion"], actual_outcome
            )
            self.performance_comparison["chat_performance"].append(chat_correct)
            performance["chat_correct"] = chat_correct
        
        # Hybrid performance
        hybrid_correct = self._evaluate_decision_correctness(
            decision["hybrid_decision"]["suggestion"], actual_outcome
        )
        self.performance_comparison["hybrid_performance"].append(hybrid_correct)
        performance["hybrid_correct"] = hybrid_correct
        
        # Update adaptive weights if enabled
        if self.config.adaptive_weights:
            self._update_adaptive_weights()
    
    def _evaluate_decision_correctness(self, suggestion: str, actual_outcome: float) -> float:
        """Evaluate if a decision was correct."""
        
        if suggestion == "BUY" and actual_outcome > 0.01:  # 1% threshold
            return 1.0
        elif suggestion == "SELL" and actual_outcome < -0.01:
            return 1.0
        elif suggestion == "HOLD" and abs(actual_outcome) <= 0.01:
            return 1.0
        else:
            return 0.0
    
    def _update_adaptive_weights(self):
        """Update weights based on recent performance."""
        
        rl_perf = list(self.performance_comparison["rl_performance"])
        chat_perf = list(self.performance_comparison["chat_performance"])
        
        if len(rl_perf) >= 10 and len(chat_perf) >= 10:
            rl_avg = np.mean(rl_perf[-10:])
            chat_avg = np.mean(chat_perf[-10:])
            
            # Adjust weights based on performance
            if rl_avg > chat_avg + 0.1:  # RL significantly better
                self.current_weights["rl"] = min(self.current_weights["rl"] + 0.05, 0.8)
                self.current_weights["chat"] = 1.0 - self.current_weights["rl"]
            elif chat_avg > rl_avg + 0.1:  # Chat significantly better
                self.current_weights["chat"] = min(self.current_weights["chat"] + 0.05, 0.8)
                self.current_weights["rl"] = 1.0 - self.current_weights["chat"]
    
    def get_performance_summary(self) -> Dict[str, Any]:
        """Get performance summary of all systems."""
        
        summary = {
            "rl_performance": {},
            "chat_performance": {},
            "hybrid_performance": {},
            "current_weights": self.current_weights.copy()
        }
        
        # Calculate performance metrics
        for system in ["rl", "chat", "hybrid"]:
            perf_data = list(self.performance_comparison[f"{system}_performance"])
            if perf_data:
                summary[f"{system}_performance"] = {
                    "accuracy": np.mean(perf_data),
                    "recent_accuracy": np.mean(perf_data[-10:]) if len(perf_data) >= 10 else np.mean(perf_data),
                    "total_decisions": len(perf_data),
                    "trend": "improving" if len(perf_data) >= 20 and np.mean(perf_data[-10:]) > np.mean(perf_data[-20:-10]) else "stable"
                }
        
        return summary
    
    async def run_analysis_session(self, tickers: List[str], duration_minutes: int = 60) -> Dict[str, Any]:
        """Run a complete analysis session."""
        
        print(f"[HybridSystem] Starting analysis session for {len(tickers)} tickers...")
        
        session_results = {
            "start_time": datetime.now(),
            "tickers": tickers,
            "decisions": {},
            "performance_summary": {}
        }
        
        # Simulate market data collection
        for ticker in tickers:
            market_data = self._generate_sample_market_data(ticker)
            context = f"Analyzing {ticker} for potential trading opportunities"
            
            # Get hybrid decision
            decision = await self.get_hybrid_decision(ticker, market_data, context)
            session_results["decisions"][ticker] = decision
            
            print(f"  {ticker}: {decision['hybrid_decision']['suggestion']} (confidence: {decision['hybrid_decision']['confidence']:.2f})")
        
        # Get performance summary
        session_results["performance_summary"] = self.get_performance_summary()
        
        print(f"[HybridSystem] Analysis session completed!")
        return session_results
    
    def _generate_sample_market_data(self, ticker: str) -> Dict[str, Any]:
        """Generate sample market data for testing."""
        
        return {
            "price": {
                "current": np.random.uniform(30000, 70000) if "BTC" in ticker else np.random.uniform(100, 5000),
                "change_24h": np.random.uniform(-10, 10),
                "volume_24h": np.random.uniform(1000000, 50000000)
            },
            "technical": {
                "rsi": np.random.uniform(20, 80),
                "macd": np.random.uniform(-0.5, 0.5),
                "ma_signal": np.random.choice(["BULLISH", "BEARISH", "NEUTRAL"])
            },
            "sentiment": {
                "score": np.random.uniform(-1, 1),
                "news": np.random.uniform(-0.5, 0.5),
                "social": np.random.uniform(-0.7, 0.7)
            },
            "onchain": {
                "active_addresses": np.random.uniform(500000, 1500000),
                "utilization": np.random.uniform(0.3, 0.9),
                "net_flow": np.random.uniform(-10000, 10000)
            }
        }
    
    async def close(self):
        """Close the hybrid system."""
        await self.chat_model.close()


# Example usage and comparison functions
async def run_comparison_test():
    """Run a comparison test between RL, Chat Model, and Hybrid approaches."""
    
    print("🚀 Starting Hybrid vs RL vs Chat Model Comparison Test")
    print("=" * 60)
    
    # Initialize hybrid system
    config = HybridConfig(
        rl_enabled=True,
        chat_model_enabled=True,
        adaptive_weights=True
    )
    
    hybrid_system = HybridTradingSystem(config)
    await hybrid_system.initialize()
    
    # Test on crypto tickers
    crypto_tickers = ["BTC-USD", "ETH-USD", "BNB-USD"]
    
    # Run analysis session
    results = await hybrid_system.run_analysis_session(crypto_tickers, duration_minutes=30)
    
    # Display results
    print("\n📊 ANALYSIS RESULTS")
    print("-" * 40)
    
    for ticker, decision in results["decisions"].items():
        print(f"\n{ticker}:")
        print(f"  RL Decision: {decision['rl_decision']['suggestion'] if decision['rl_decision'] else 'N/A'}")
        print(f"  Chat Decision: {decision['chat_decision']['suggestion'] if decision['chat_decision'] else 'N/A'}")
        print(f"  Hybrid Decision: {decision['hybrid_decision']['suggestion']}")
        print(f"  Confidence: {decision['hybrid_decision']['confidence']:.2f}")
        print(f"  Reasoning: {decision['hybrid_decision']['reasoning'][:100]}...")
    
    # Performance summary
    perf = results["performance_summary"]
    print(f"\n📈 PERFORMANCE SUMMARY")
    print("-" * 40)
    
    for system in ["rl", "chat", "hybrid"]:
        if f"{system}_performance" in perf and perf[f"{system}_performance"]:
            metrics = perf[f"{system}_performance"]
            print(f"{system.upper()}:")
            print(f"  Accuracy: {metrics['accuracy']:.2%}")
            print(f"  Recent Accuracy: {metrics['recent_accuracy']:.2%}")
            print(f"  Total Decisions: {metrics['total_decisions']}")
            print(f"  Trend: {metrics['trend']}")
    
    print(f"\n⚖️  CURRENT WEIGHTS")
    print("-" * 40)
    for system, weight in perf["current_weights"].items():
        print(f"{system.upper()}: {weight:.2f}")
    
    # Recommendation
    print(f"\n🎯 RECOMMENDATION")
    print("-" * 40)
    
    if "hybrid_performance" in perf and perf["hybrid_performance"]:
        hybrid_acc = perf["hybrid_performance"]["accuracy"]
        if hybrid_acc > 0.65:
            print("✅ HYBRID approach is performing excellently!")
            print("   Continue using combined RL + Chat Model approach")
        elif hybrid_acc > 0.55:
            print("🟡 HYBRID approach is performing moderately well")
            print("   Consider fine-tuning weights or individual components")
        else:
            print("❌ HYBRID approach needs improvement")
            print("   Consider focusing on the better performing component")
    
    await hybrid_system.close()
    return results


if __name__ == "__main__":
    # Run the comparison test
    asyncio.run(run_comparison_test())
