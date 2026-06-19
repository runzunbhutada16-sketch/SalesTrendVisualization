"""
Sales Trend Visualization
An intermediate-level Python project for sales data analytics and visualization.
Follows OOP, PEP8, exception handling, and professional reporting standards.
"""

import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from tabulate import tabulate
from datetime import datetime

class SalesDataProcessor:
    """Handles data loading, cleaning, and preprocessing."""

    def __init__(self, filepath: str):
        """Initialize with CSV file path."""
        self.filepath = filepath
        self.df = None

    def load_data(self) -> pd.DataFrame:
        """Load sales data from CSV with error handling."""
        try:
            if not os.path.exists(self.filepath):
                raise FileNotFoundError(f"File not found: {self.filepath}")
            self.df = pd.read_csv(self.filepath)
            return self.df
        except Exception as e:
            print(f"[ERROR] Failed to load data: {e}")
            sys.exit(1)

    def clean_data(self) -> pd.DataFrame:
        """Clean and preprocess dataset."""
        if self.df is None:
            raise ValueError("Data not loaded. Call load_data() first.")

        # Convert Date to datetime
        self.df['Date'] = pd.to_datetime(self.df['Date'], errors='coerce')

        # Drop rows with missing critical values
        self.df.dropna(subset=['Date', 'Revenue', 'Product', 'Region'], inplace=True)

        # Ensure numeric columns
        self.df['Quantity'] = pd.to_numeric(self.df['Quantity'], errors='coerce').fillna(0)
        self.df['Unit_Price'] = pd.to_numeric(self.df['Unit_Price'], errors='coerce').fillna(0)
        self.df['Revenue'] = pd.to_numeric(self.df['Revenue'], errors='coerce').fillna(0)

        # Add helper columns
        self.df['Month'] = self.df['Date'].dt.to_period('M')
        self.df['Quarter'] = self.df['Date'].dt.to_period('Q')
        self.df['Year'] = self.df['Date'].dt.year

        return self.df

class SalesAnalyzer:
    """Performs EDA and calculates key business metrics."""

    def __init__(self, df: pd.DataFrame):
        self.df = df

    def total_sales(self) -> float:
        """Calculate total revenue."""
        return self.df['Revenue'].sum()

    def monthly_sales(self) -> pd.DataFrame:
        """Aggregate sales by month."""
        return self.df.groupby('Month')['Revenue'].sum().reset_index()

    def quarterly_sales(self) -> pd.DataFrame:
        """Aggregate sales by quarter."""
        return self.df.groupby('Quarter')['Revenue'].sum().reset_index()

    def yearly_sales(self) -> pd.DataFrame:
        """Aggregate sales by year."""
        return self.df.groupby('Year')['Revenue'].sum().reset_index()

    def growth_rate(self) -> float:
        """Calculate YoY growth rate if multiple years exist."""
        yearly = self.yearly_sales()
        if len(yearly) < 2:
            return 0.0
        first, last = yearly['Revenue'].iloc[0], yearly['Revenue'].iloc[-1]
        return ((last - first) / first) * 100 if first > 0 else 0.0

    def average_revenue(self) -> float:
        """Calculate average revenue per transaction."""
        return self.df['Revenue'].mean()

    def best_selling_products(self, top_n: int = 5) -> pd.DataFrame:
        """Return top N products by revenue."""
        return self.df.groupby('Product')['Revenue'].sum().sort_values(ascending=False).head(top_n).reset_index()

    def top_regions(self, top_n: int = 5) -> pd.DataFrame:
        """Return top N regions by revenue."""
        return self.df.groupby('Region')['Revenue'].sum().sort_values(ascending=False).head(top_n).reset_index()

class SalesVisualizer:
    """Generates charts using Matplotlib."""

    def __init__(self, analyzer: SalesAnalyzer):
        self.analyzer = analyzer

    def plot_monthly_trend(self):
        """Line chart for monthly sales trend."""
        monthly = self.analyzer.monthly_sales()
        plt.figure(figsize=(10, 5))
        plt.plot(monthly['Month'].astype(str), monthly['Revenue'], marker='o')
        plt.title('Monthly Sales Trend')
        plt.xlabel('Month')
        plt.ylabel('Revenue')
        plt.xticks(rotation=45)
        plt.grid(True)
        plt.tight_layout()
        plt.show()

    def plot_product_performance(self):
        """Bar chart for best-selling products."""
        products = self.analyzer.best_selling_products()
        plt.figure(figsize=(8, 5))
        plt.bar(products['Product'], products['Revenue'], color='skyblue')
        plt.title('Top Selling Products')
        plt.xlabel('Product')
        plt.ylabel('Revenue')
        plt.xticks(rotation=30)
        plt.tight_layout()
        plt.show()

    def plot_region_distribution(self):
        """Pie chart for regional sales distribution."""
        regions = self.analyzer.top_regions(10)
        plt.figure(figsize=(7, 7))
        plt.pie(regions['Revenue'], labels=regions['Region'], autopct='%1.1f%%', startangle=140)
        plt.title('Regional Sales Distribution')
        plt.tight_layout()
        plt.show()

    def plot_yearly_comparison(self):
        """Bar chart for yearly comparison."""
        yearly = self.analyzer.yearly_sales()
        plt.figure(figsize=(6, 4))
        plt.bar(yearly['Year'].astype(str), yearly['Revenue'], color='lightgreen')
        plt.title('Yearly Sales Comparison')
        plt.xlabel('Year')
        plt.ylabel('Revenue')
        plt.tight_layout()
        plt.show()

class ReportGenerator:
    """Exports analysis reports to CSV."""

    def __init__(self, analyzer: SalesAnalyzer, output_dir: str = "reports"):
        self.analyzer = analyzer
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)

    def export_all(self):
        """Export all key tables to CSV."""
        self.analyzer.monthly_sales().to_csv(f"{self.output_dir}/monthly_sales.csv", index=False)
        self.analyzer.quarterly_sales().to_csv(f"{self.output_dir}/quarterly_sales.csv", index=False)
        self.analyzer.yearly_sales().to_csv(f"{self.output_dir}/yearly_sales.csv", index=False)
        self.analyzer.best_selling_products().to_csv(f"{self.output_dir}/best_products.csv", index=False)
        self.analyzer.top_regions().to_csv(f"{self.output_dir}/top_regions.csv", index=False)
        print(f"[INFO] Reports exported to {self.output_dir}/")

class Dashboard:
    """Terminal-based interactive dashboard menu."""

    def __init__(self, filepath: str):
        processor = SalesDataProcessor(filepath)
        df = processor.load_data()
        df = processor.clean_data()
        self.analyzer = SalesAnalyzer(df)
        self.visualizer = SalesVisualizer(self.analyzer)
        self.reporter = ReportGenerator(self.analyzer)

    def display_summary(self):
        """Print formatted summary table."""
        summary = [
            ["Total Sales", f"${self.analyzer.total_sales():,.2f}"],
            ["Avg Revenue/Order", f"${self.analyzer.average_revenue():,.2f}"],
            ["YoY Growth Rate", f"{self.analyzer.growth_rate():.2f}%"]
        ]
        print("\n=== SALES SUMMARY ===")
        print(tabulate(summary, headers=["Metric", "Value"], tablefmt="grid"))

    def run(self):
        """Main menu loop with input validation."""
        while True:
            print("\n=== SALES TREND DASHBOARD ===")
            print("1. Show Summary")
            print("2. Monthly Sales Trend - Line Chart")
            print("3. Product Performance - Bar Chart")
            print("4. Regional Distribution - Pie Chart")
            print("5. Yearly Comparison - Bar Chart")
            print("6. Export Reports to CSV")
            print("7. Exit")

            choice = input("Enter choice [1-7]: ").strip()

            if choice == '1':
                self.display_summary()
                print("\nTop Products:")
                print(tabulate(self.analyzer.best_selling_products(), headers='keys', tablefmt='psql'))
                print("\nTop Regions:")
                print(tabulate(self.analyzer.top_regions(), headers='keys', tablefmt='psql'))
            elif choice == '2':
                self.visualizer.plot_monthly_trend()
            elif choice == '3':
                self.visualizer.plot_product_performance()
            elif choice == '4':
                self.visualizer.plot_region_distribution()
            elif choice == '5':
                self.visualizer.plot_yearly_comparison()
            elif choice == '6':
                self.reporter.export_all()
            elif choice == '7':
                print("Exiting... Goodbye!")
                break
            else:
                print("[WARN] Invalid choice. Enter 1-7.")

def main():
    """Entry point."""
    filepath = "sales_data.csv"
    dashboard = Dashboard(filepath)
    dashboard.run()

if __name__ == "__main__":
    main()
