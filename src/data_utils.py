"""
Data utilities for Table-to-Text Generation

This module provides functions to create, load, and process datasets
for table-to-text generation tasks.
"""

import json
import random
from typing import Dict, List, Tuple, Any
from pathlib import Path
import pandas as pd
from dataclasses import dataclass


@dataclass
class TableTextPair:
    """Data class for table-text pairs."""
    table_data: Dict[str, Any]
    text_description: str
    metadata: Dict[str, Any]


class DatasetGenerator:
    """Generate synthetic datasets for table-to-text generation."""
    
    def __init__(self, seed: int = 42):
        """Initialize the dataset generator with a random seed."""
        random.seed(seed)
    
    def generate_sales_data(self, num_records: int = 100) -> List[TableTextPair]:
        """
        Generate synthetic sales data with corresponding text descriptions.
        
        Args:
            num_records: Number of records to generate
            
        Returns:
            List of TableTextPair objects
        """
        products = [
            "Laptop", "Smartphone", "Tablet", "Headphones", "Camera",
            "Smartwatch", "Speaker", "Monitor", "Keyboard", "Mouse"
        ]
        
        regions = ["North", "South", "East", "West", "Central"]
        quarters = ["Q1", "Q2", "Q3", "Q4"]
        
        pairs = []
        
        for _ in range(num_records):
            # Generate random sales data
            product = random.choice(products)
            sales = random.randint(100, 10000)
            profit = random.randint(50, sales // 2)
            region = random.choice(regions)
            quarter = random.choice(quarters)
            
            table_data = {
                "product": product,
                "sales": sales,
                "profit": profit,
                "region": region,
                "quarter": quarter
            }
            
            # Generate corresponding text description
            text_description = (
                f"In {quarter}, {product} sales in the {region} region "
                f"reached {sales:,} units, generating a profit of ${profit:,}."
            )
            
            metadata = {
                "data_type": "sales",
                "generated": True,
                "record_id": len(pairs)
            }
            
            pairs.append(TableTextPair(table_data, text_description, metadata))
        
        return pairs
    
    def generate_financial_data(self, num_records: int = 50) -> List[TableTextPair]:
        """
        Generate synthetic financial data with corresponding text descriptions.
        
        Args:
            num_records: Number of records to generate
            
        Returns:
            List of TableTextPair objects
        """
        companies = [
            "TechCorp", "FinanceInc", "RetailCo", "ManufacturingLtd", "ServicePro",
            "InnovationHub", "GlobalTech", "LocalBiz", "StartupXYZ", "EnterpriseCo"
        ]
        
        sectors = ["Technology", "Finance", "Retail", "Manufacturing", "Healthcare"]
        
        pairs = []
        
        for _ in range(num_records):
            company = random.choice(companies)
            revenue = random.randint(1000000, 100000000)
            profit_margin = random.uniform(0.05, 0.25)
            profit = int(revenue * profit_margin)
            sector = random.choice(sectors)
            year = random.randint(2020, 2024)
            
            table_data = {
                "company": company,
                "revenue": revenue,
                "profit": profit,
                "profit_margin": round(profit_margin * 100, 2),
                "sector": sector,
                "year": year
            }
            
            # Generate corresponding text description
            text_description = (
                f"{company}, a {sector} company, reported revenue of "
                f"${revenue:,} and profit of ${profit:,} in {year}, "
                f"achieving a {profit_margin*100:.1f}% profit margin."
            )
            
            metadata = {
                "data_type": "financial",
                "generated": True,
                "record_id": len(pairs)
            }
            
            pairs.append(TableTextPair(table_data, text_description, metadata))
        
        return pairs
    
    def generate_sports_data(self, num_records: int = 75) -> List[TableTextPair]:
        """
        Generate synthetic sports data with corresponding text descriptions.
        
        Args:
            num_records: Number of records to generate
            
        Returns:
            List of TableTextPair objects
        """
        teams = [
            "Lakers", "Warriors", "Celtics", "Heat", "Bulls",
            "Knicks", "Nets", "Spurs", "Mavericks", "Rockets"
        ]
        
        seasons = ["2020-21", "2021-22", "2022-23", "2023-24"]
        
        pairs = []
        
        for _ in range(num_records):
            team = random.choice(teams)
            wins = random.randint(20, 70)
            losses = random.randint(20, 70)
            points_per_game = round(random.uniform(95, 125), 1)
            season = random.choice(seasons)
            
            table_data = {
                "team": team,
                "wins": wins,
                "losses": losses,
                "win_percentage": round(wins / (wins + losses) * 100, 1),
                "points_per_game": points_per_game,
                "season": season
            }
            
            # Generate corresponding text description
            win_pct = wins / (wins + losses) * 100
            text_description = (
                f"The {team} finished the {season} season with a "
                f"{wins}-{losses} record ({win_pct:.1f}% win rate), "
                f"averaging {points_per_game} points per game."
            )
            
            metadata = {
                "data_type": "sports",
                "generated": True,
                "record_id": len(pairs)
            }
            
            pairs.append(TableTextPair(table_data, text_description, metadata))
        
        return pairs
    
    def create_combined_dataset(self) -> List[TableTextPair]:
        """
        Create a combined dataset with all data types.
        
        Returns:
            List of TableTextPair objects from all data types
        """
        sales_data = self.generate_sales_data(50)
        financial_data = self.generate_financial_data(25)
        sports_data = self.generate_sports_data(25)
        
        return sales_data + financial_data + sports_data


class DatasetManager:
    """Manage dataset operations including loading, saving, and processing."""
    
    def __init__(self, data_dir: str = "data"):
        """Initialize the dataset manager."""
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(exist_ok=True)
    
    def save_dataset(self, 
                    dataset: List[TableTextPair], 
                    filename: str,
                    format: str = "json") -> None:
        """
        Save dataset to file.
        
        Args:
            dataset: List of TableTextPair objects
            filename: Name of the file to save
            format: File format ("json" or "csv")
        """
        file_path = self.data_dir / filename
        
        if format == "json":
            data = []
            for pair in dataset:
                data.append({
                    "table_data": pair.table_data,
                    "text_description": pair.text_description,
                    "metadata": pair.metadata
                })
            
            with open(file_path.with_suffix('.json'), 'w') as f:
                json.dump(data, f, indent=2)
        
        elif format == "csv":
            # Convert to DataFrame for CSV export
            rows = []
            for pair in dataset:
                row = pair.table_data.copy()
                row['text_description'] = pair.text_description
                row.update(pair.metadata)
                rows.append(row)
            
            df = pd.DataFrame(rows)
            df.to_csv(file_path.with_suffix('.csv'), index=False)
        
        else:
            raise ValueError(f"Unsupported format: {format}")
        
        print(f"Dataset saved to {file_path}")
    
    def load_dataset(self, filename: str) -> List[TableTextPair]:
        """
        Load dataset from file.
        
        Args:
            filename: Name of the file to load
            
        Returns:
            List of TableTextPair objects
        """
        file_path = self.data_dir / filename
        
        if file_path.suffix == '.json':
            with open(file_path, 'r') as f:
                data = json.load(f)
            
            pairs = []
            for item in data:
                pairs.append(TableTextPair(
                    table_data=item['table_data'],
                    text_description=item['text_description'],
                    metadata=item['metadata']
                ))
            
            return pairs
        
        elif file_path.suffix == '.csv':
            df = pd.read_csv(file_path)
            
            pairs = []
            for _, row in df.iterrows():
                # Extract metadata columns
                metadata_cols = ['data_type', 'generated', 'record_id']
                metadata = {col: row[col] for col in metadata_cols if col in row}
                
                # Extract table data (remaining columns except text_description)
                table_data = row.drop(['text_description'] + metadata_cols).to_dict()
                
                pairs.append(TableTextPair(
                    table_data=table_data,
                    text_description=row['text_description'],
                    metadata=metadata
                ))
            
            return pairs
        
        else:
            raise ValueError(f"Unsupported file format: {file_path.suffix}")
    
    def split_dataset(self, 
                     dataset: List[TableTextPair], 
                     train_ratio: float = 0.7,
                     val_ratio: float = 0.15,
                     test_ratio: float = 0.15) -> Tuple[List[TableTextPair], 
                                                       List[TableTextPair], 
                                                       List[TableTextPair]]:
        """
        Split dataset into train, validation, and test sets.
        
        Args:
            dataset: List of TableTextPair objects
            train_ratio: Ratio for training set
            val_ratio: Ratio for validation set
            test_ratio: Ratio for test set
            
        Returns:
            Tuple of (train, validation, test) datasets
        """
        if abs(train_ratio + val_ratio + test_ratio - 1.0) > 1e-6:
            raise ValueError("Ratios must sum to 1.0")
        
        # Shuffle dataset
        shuffled = dataset.copy()
        random.shuffle(shuffled)
        
        total_size = len(shuffled)
        train_size = int(total_size * train_ratio)
        val_size = int(total_size * val_ratio)
        
        train_set = shuffled[:train_size]
        val_set = shuffled[train_size:train_size + val_size]
        test_set = shuffled[train_size + val_size:]
        
        return train_set, val_set, test_set


def create_sample_datasets():
    """Create and save sample datasets for demonstration."""
    generator = DatasetGenerator()
    manager = DatasetManager()
    
    # Generate datasets
    print("Generating sample datasets...")
    
    sales_data = generator.generate_sales_data(100)
    financial_data = generator.generate_financial_data(50)
    sports_data = generator.generate_sports_data(50)
    combined_data = generator.create_combined_dataset()
    
    # Save datasets
    manager.save_dataset(sales_data, "sales_data.json")
    manager.save_dataset(financial_data, "financial_data.json")
    manager.save_dataset(sports_data, "sports_data.json")
    manager.save_dataset(combined_data, "combined_dataset.json")
    
    # Create train/val/test splits
    train_set, val_set, test_set = manager.split_dataset(combined_data)
    
    manager.save_dataset(train_set, "train_dataset.json")
    manager.save_dataset(val_set, "val_dataset.json")
    manager.save_dataset(test_set, "test_dataset.json")
    
    print(f"Created datasets with {len(combined_data)} total records")
    print(f"Train: {len(train_set)}, Val: {len(val_set)}, Test: {len(test_set)}")


if __name__ == "__main__":
    create_sample_datasets()
