"""
data_manager.py - Centralized data management for the trading system.

Handles all data operations:
1. Data loading and preprocessing
2. Train/test split management
3. Data caching and versioning
4. Feature engineering pipeline
5. Data validation and quality checks
"""

import os
import sys
from typing import Dict, List, Tuple, Optional, Any, Union
from dataclasses import dataclass
from datetime import datetime
import numpy as np
import pandas as pd
import pickle
import json
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from data.preprocessor import load_datasets, prepare_datasets
from config import (
    TRAIN_START, TRAIN_END, TEST_START, TEST_END,
    ALL_TICKERS, TICKERS_STOCKS, TICKERS_CRYPTO,
    DATA_CACHE_DIR, SCALER_PATH
)


@dataclass
class DataConfig:
    """Configuration for data management."""
    
    # Data paths
    cache_dir: str = DATA_CACHE_DIR
    scaler_path: str = SCALER_PATH
    
    # Validation parameters
    min_data_points: int = 200  # Further reduced for our small dataset
    max_missing_ratio: float = 0.05
    price_change_threshold: float = 0.5  # 50% price change flag
    
    # Feature engineering
    add_technical_features: bool = True
    normalize_features: bool = True
    handle_outliers: bool = True
    outlier_method: str = "iqr"  # iqr, zscore, isolation
    
    # Caching
    use_cache: bool = True
    cache_version: str = "v1.0"
    force_rebuild: bool = False


class DataValidator:
    """Validate data quality and integrity."""
    
    def __init__(self, config: DataConfig):
        self.config = config
    
    def validate_raw_data(self, prices: np.ndarray, dates: List[datetime]) -> Dict[str, Any]:
        """Validate raw price data."""
        validation_report = {
            "is_valid": True,
            "warnings": [],
            "errors": [],
            "statistics": {}
        }
        
        # Check data shape
        if prices.shape[0] != len(dates):
            validation_report["errors"].append("Price data and dates length mismatch")
            validation_report["is_valid"] = False
        
        # Check minimum data points
        if len(dates) < self.config.min_data_points:
            validation_report["errors"].append(f"Insufficient data points: {len(dates)} < {self.config.min_data_points}")
            validation_report["is_valid"] = False
        
        # Check for missing values
        missing_ratio = np.isnan(prices).sum() / prices.size
        if missing_ratio > self.config.max_missing_ratio:
            validation_report["warnings"].append(f"High missing ratio: {missing_ratio:.2%}")
        
        # Check for extreme price changes
        if len(prices) > 1:
            price_changes = np.diff(prices, axis=0) / prices[:-1]
            extreme_changes = np.abs(price_changes) > self.config.price_change_threshold
            if np.any(extreme_changes):
                validation_report["warnings"].append(f"Extreme price changes detected: {np.sum(extreme_changes)} instances")
        
        # Calculate statistics
        validation_report["statistics"] = {
            "total_points": len(dates),
            "missing_ratio": missing_ratio,
            "date_range": f"{dates[0]} to {dates[-1]}",
            "price_range": f"{np.nanmin(prices):.2f} to {np.nanmax(prices):.2f}"
        }
        
        return validation_report
    
    def validate_features(self, features: np.ndarray) -> Dict[str, Any]:
        """Validate engineered features."""
        validation_report = {
            "is_valid": True,
            "warnings": [],
            "errors": [],
            "statistics": {}
        }
        
        # Check for NaN or infinite values
        nan_count = np.isnan(features).sum()
        inf_count = np.isinf(features).sum()
        
        if nan_count > 0:
            validation_report["warnings"].append(f"NaN values in features: {nan_count}")
        
        if inf_count > 0:
            validation_report["errors"].append(f"Infinite values in features: {inf_count}")
            validation_report["is_valid"] = False
        
        # Check feature ranges
        feature_stats = {
            "mean": np.nanmean(features),
            "std": np.nanstd(features),
            "min": np.nanmin(features),
            "max": np.nanmax(features)
        }
        
        validation_report["statistics"] = feature_stats
        
        return validation_report


class FeatureEngineer:
    """Engineer technical features from price data."""
    
    def __init__(self, config: DataConfig):
        self.config = config
    
    def add_technical_indicators(self, prices: np.ndarray) -> np.ndarray:
        """Add technical indicators to price data."""
        if not self.config.add_technical_features:
            return prices
        
        # Calculate returns
        returns = np.diff(prices, axis=0) / prices[:-1]
        returns = np.vstack([np.zeros((1, returns.shape[1])), returns])
        
        # Calculate volatility ratios
        volatility = np.std(returns, axis=0)
        vol_ratio = returns / (volatility + 1e-8)
        
        # Calculate RSI (simplified)
        rsi = self._calculate_rsi(prices)
        
        # Calculate MACD signal (simplified)
        macd_signal = self._calculate_macd(prices)
        
        # Calculate Bollinger Band position
        bb_position = self._calculate_bollinger_position(prices)
        
        # Calculate momentum
        momentum = self._calculate_momentum(prices, 5)
        
        # Calculate rolling volatility
        rolling_vol = self._calculate_rolling_volatility(returns, 10)
        
        # Combine all features
        features = np.stack([
            returns, vol_ratio, rsi, macd_signal, 
            bb_position, momentum, rolling_vol
        ], axis=2)
        
        return features
    
    def _calculate_rsi(self, prices: np.ndarray, period: int = 14) -> np.ndarray:
        """Calculate RSI indicator."""
        deltas = np.diff(prices, axis=0)
        gains = np.where(deltas > 0, deltas, 0)
        losses = np.where(deltas < 0, -deltas, 0)
        
        avg_gains = np.zeros_like(prices)
        avg_losses = np.zeros_like(prices)
        
        for i in range(1, len(prices)):
            if i <= period:
                avg_gains[i] = np.mean(gains[:i], axis=0)
                avg_losses[i] = np.mean(losses[:i], axis=0)
            else:
                avg_gains[i] = (avg_gains[i-1] * (period-1) + gains[i-1]) / period
                avg_losses[i] = (avg_losses[i-1] * (period-1) + losses[i-1]) / period
        
        rs = avg_gains / (avg_losses + 1e-8)
        rsi = 100 - (100 / (1 + rs))
        
        return rsi
    
    def _calculate_macd(self, prices: np.ndarray, fast: int = 12, slow: int = 26, signal: int = 9) -> np.ndarray:
        """Calculate MACD signal."""
        # Simple moving averages for demonstration
        def ema(data, period):
            alpha = 2 / (period + 1)
            ema_data = np.zeros_like(data)
            ema_data[0] = data[0]
            for i in range(1, len(data)):
                ema_data[i] = alpha * data[i] + (1 - alpha) * ema_data[i-1]
            return ema_data
        
        ema_fast = np.array([ema(prices[:, i], fast) for i in range(prices.shape[1])]).T
        ema_slow = np.array([ema(prices[:, i], slow) for i in range(prices.shape[1])]).T
        
        macd_line = ema_fast - ema_slow
        signal_line = np.array([ema(macd_line[:, i], signal) for i in range(macd_line.shape[1])]).T
        
        return macd_line - signal_line
    
    def _calculate_bollinger_position(self, prices: np.ndarray, period: int = 20, std_dev: float = 2) -> np.ndarray:
        """Calculate Bollinger Band position."""
        rolling_mean = np.array([pd.Series(prices[:, i]).rolling(period).mean().fillna(method='bfill').values 
                                for i in range(prices.shape[1])]).T
        rolling_std = np.array([pd.Series(prices[:, i]).rolling(period).std().fillna(method='bfill').values 
                               for i in range(prices.shape[1])]).T
        
        upper_band = rolling_mean + (rolling_std * std_dev)
        lower_band = rolling_mean - (rolling_std * std_dev)
        
        bb_position = (prices - lower_band) / (upper_band - lower_band + 1e-8)
        
        return bb_position
    
    def _calculate_momentum(self, prices: np.ndarray, period: int = 5) -> np.ndarray:
        """Calculate momentum indicator."""
        momentum = np.zeros_like(prices)
        for i in range(period, len(prices)):
            momentum[i] = (prices[i] - prices[i-period]) / prices[i-period]
        
        return momentum
    
    def _calculate_rolling_volatility(self, returns: np.ndarray, period: int = 10) -> np.ndarray:
        """Calculate rolling volatility."""
        rolling_vol = np.array([pd.Series(returns[:, i]).rolling(period).std().fillna(method='bfill').values 
                               for i in range(returns.shape[1])]).T
        
        return rolling_vol
    
    def handle_outliers(self, features: np.ndarray) -> np.ndarray:
        """Handle outliers in features."""
        if not self.config.handle_outliers:
            return features
        
        if self.config.outlier_method == "iqr":
            return self._handle_outliers_iqr(features)
        elif self.config.outlier_method == "zscore":
            return self._handle_outliers_zscore(features)
        else:
            return features
    
    def _handle_outliers_iqr(self, features: np.ndarray) -> np.ndarray:
        """Handle outliers using IQR method."""
        features_clean = features.copy()
        
        for i in range(features.shape[2]):  # For each feature
            feature_data = features[:, :, i].flatten()
            q25, q75 = np.percentile(feature_data, [25, 75])
            iqr = q75 - q25
            
            lower_bound = q25 - 1.5 * iqr
            upper_bound = q75 + 1.5 * iqr
            
            # Clip outliers
            features_clean[:, :, i] = np.clip(features_clean[:, :, i], lower_bound, upper_bound)
        
        return features_clean
    
    def _handle_outliers_zscore(self, features: np.ndarray, threshold: float = 3) -> np.ndarray:
        """Handle outliers using Z-score method."""
        features_clean = features.copy()
        
        for i in range(features.shape[2]):  # For each feature
            feature_data = features[:, :, i]
            mean_val = np.nanmean(feature_data)
            std_val = np.nanstd(feature_data)
            
            z_scores = np.abs((feature_data - mean_val) / (std_val + 1e-8))
            outliers = z_scores > threshold
            
            # Replace outliers with median
            median_val = np.nanmedian(feature_data)
            features_clean[:, :, i][outliers] = median_val
        
        return features_clean


class DataManager:
    """Centralized data management system."""
    
    def __init__(self, config: DataConfig = None):
        self.config = config or DataConfig()
        
        self.validator = DataValidator(self.config)
        self.feature_engineer = FeatureEngineer(self.config)
        
        # Ensure cache directory exists
        os.makedirs(self.config.cache_dir, exist_ok=True)
        
        # Data cache
        self._data_cache = {}
        self._cache_metadata = {}
    
    def load_data(self, force_rebuild: bool = False) -> Dict[str, Any]:
        """Load and preprocess all data."""
        
        cache_key = f"processed_data_{self.config.cache_version}"
        cache_file = os.path.join(self.config.cache_dir, f"{cache_key}.pkl")
        
        # Try to load from cache
        if not force_rebuild and self.config.use_cache and os.path.exists(cache_file):
            try:
                with open(cache_file, 'rb') as f:
                    cached_data = pickle.load(f)
                
                print(f"[DataManager] Loaded data from cache: {cache_file}")
                return cached_data
                
            except Exception as e:
                print(f"[DataManager] Cache loading failed: {e}")
        
        print("[DataManager] Building datasets from source...")
        
        # Load raw datasets
        try:
            train_arr, test_arr, train_prices, test_prices, train_dates, test_dates = (
                prepare_datasets() if force_rebuild else load_datasets()
            )
        except FileNotFoundError:
            print("[DataManager] Cache not found. Building datasets from source...")
            train_arr, test_arr, train_prices, test_prices, train_dates, test_dates = prepare_datasets()
        
        # Validate raw data
        train_validation = self.validator.validate_raw_data(train_prices, train_dates)
        test_validation = self.validator.validate_raw_data(test_prices, test_dates)
        
        if not train_validation["is_valid"] or not test_validation["is_valid"]:
            print("Train validation errors:", train_validation["errors"])
            print("Train validation warnings:", train_validation["warnings"])
            print("Test validation errors:", test_validation["errors"])
            print("Test validation warnings:", test_validation["warnings"])
            raise ValueError("Data validation failed")
        
        # Feature engineering
        print("[DataManager] Engineering features...")
        train_features = self.feature_engineer.add_technical_indicators(train_prices)
        test_features = self.feature_engineer.add_technical_indicators(test_prices)
        
        # Handle outliers
        train_features = self.feature_engineer.handle_outliers(train_features)
        test_features = self.feature_engineer.handle_outliers(test_features)
        
        # Normalize features if requested
        if self.config.normalize_features:
            train_features, test_features = self._normalize_features(train_features, test_features)
        
        # Validate features
        train_feat_validation = self.validator.validate_features(train_features)
        test_feat_validation = self.validator.validate_features(test_features)
        
        if not train_feat_validation["is_valid"] or not test_feat_validation["is_valid"]:
            raise ValueError("Feature validation failed")
        
        # Assemble final data
        data = {
            "train": {
                "features": train_features,
                "prices": train_prices,
                "dates": train_dates,
                "validation": train_validation,
                "feature_validation": train_feat_validation
            },
            "test": {
                "features": test_features,
                "prices": test_prices,
                "dates": test_dates,
                "validation": test_validation,
                "feature_validation": test_feat_validation
            },
            "metadata": {
                "version": self.config.cache_version,
                "created_at": datetime.now().isoformat(),
                "config": self.config.__dict__
            }
        }
        
        # Save to cache
        if self.config.use_cache:
            try:
                with open(cache_file, 'wb') as f:
                    pickle.dump(data, f)
                print(f"[DataManager] Saved data to cache: {cache_file}")
            except Exception as e:
                print(f"[DataManager] Cache saving failed: {e}")
        
        print(f"[DataManager] Data loaded successfully:")
        print(f"  Train: {train_features.shape}")
        print(f"  Test: {test_features.shape}")
        
        return data
    
    def _normalize_features(self, train_features: np.ndarray, test_features: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Normalize features using training statistics."""
        from sklearn.preprocessing import StandardScaler
        
        # Reshape for scaling
        train_reshaped = train_features.reshape(-1, train_features.shape[2])
        test_reshaped = test_features.reshape(-1, test_features.shape[2])
        
        # Fit scaler on training data
        scaler = StandardScaler()
        train_scaled = scaler.fit_transform(train_reshaped)
        test_scaled = scaler.transform(test_reshaped)
        
        # Reshape back
        train_features = train_scaled.reshape(train_features.shape)
        test_features = test_scaled.reshape(test_features.shape)
        
        # Save scaler parameters
        os.makedirs(os.path.dirname(self.config.scaler_path), exist_ok=True)
        with open(self.config.scaler_path, 'wb') as f:
            pickle.dump(scaler, f)
        
        return train_features, test_features
    
    def get_data_info(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Get comprehensive data information."""
        info = {
            "summary": {},
            "train_stats": {},
            "test_stats": {},
            "feature_info": {}
        }
        
        # Summary
        train_shape = data["train"]["features"].shape
        test_shape = data["test"]["features"].shape
        
        info["summary"] = {
            "total_samples": train_shape[0] + test_shape[0],
            "train_samples": train_shape[0],
            "test_samples": test_shape[0],
            "n_assets": train_shape[2] // 7,  # Assuming 7 features per asset
            "n_features_per_asset": 7,
            "sequence_length": train_shape[1],
            "date_range": {
                "train": f"{data['train']['dates'][0]} to {data['train']['dates'][-1]}",
                "test": f"{data['test']['dates'][0]} to {data['test']['dates'][-1]}"
            }
        }
        
        # Statistics
        for split in ["train", "test"]:
            features = data[split]["features"]
            prices = data[split]["prices"]
            
            info[f"{split}_stats"] = {
                "features": {
                    "mean": float(np.mean(features)),
                    "std": float(np.std(features)),
                    "min": float(np.min(features)),
                    "max": float(np.max(features)),
                    "nan_count": int(np.isnan(features).sum())
                },
                "prices": {
                    "mean": float(np.mean(prices)),
                    "std": float(np.std(prices)),
                    "min": float(np.min(prices)),
                    "max": float(np.max(prices)),
                    "nan_count": int(np.isnan(prices).sum())
                }
            }
        
        return info
    
    def create_data_splits(self, 
                          data: Dict[str, Any], 
                          validation_split: float = 0.2) -> Dict[str, Any]:
        """Create train/validation/test splits."""
        
        train_data = data["train"]
        n_train = len(train_data["dates"])
        n_val = int(n_train * validation_split)
        
        # Split training data
        val_indices = list(range(n_train - n_val, n_train))
        train_indices = list(range(0, n_train - n_val))
        
        # Create validation split
        val_data = {
            "features": train_data["features"][val_indices],
            "prices": train_data["prices"][val_indices],
            "dates": [train_data["dates"][i] for i in val_indices]
        }
        
        # Update training data
        train_data["features"] = train_data["features"][train_indices]
        train_data["prices"] = train_data["prices"][train_indices]
        train_data["dates"] = [train_data["dates"][i] for i in train_indices]
        
        # Return updated data structure
        return {
            "train": train_data,
            "validation": val_data,
            "test": data["test"],
            "metadata": data.get("metadata", {})
        }
    
    def save_data_report(self, data: Dict[str, Any], filepath: str):
        """Save comprehensive data report."""
        info = self.get_data_info(data)
        
        report = []
        report.append("# DATA REPORT")
        report.append("=" * 50)
        report.append("")
        
        # Summary
        report.append("## SUMMARY")
        report.append("")
        for key, value in info["summary"].items():
            report.append(f"**{key}**: {value}")
        report.append("")
        
        # Statistics
        for split in ["train", "test"]:
            report.append(f"## {split.upper()} STATISTICS")
            report.append("")
            
            for data_type, stats in info[f"{split}_stats"].items():
                report.append(f"### {data_type.title()}")
                for stat, value in stats.items():
                    report.append(f"- {stat}: {value}")
                report.append("")
        
        report_text = "\n".join(report)
        
        with open(filepath, 'w') as f:
            f.write(report_text)
        
        print(f"Data report saved to {filepath}")
