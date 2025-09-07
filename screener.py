import argparse
import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt

from typing import List, Dict, Any
import time
import warnings
warnings.filterwarnings('ignore')

def build_dataframe(tickers: List[str], sleep: float = 0.5) -> pd.DataFrame:
    rows = []
    for i, ticker in enumerate(tickers, 1):
        print(f"Fetching data for {ticker} ({i}/{len(tickers)})")
        try:
            stock = yf.Ticker(ticker)
            info = stock.info
            data = {
                'Ticker': ticker,
                'Sector': info.get('sector', 'N/A'),
                'Market Cap': info.get('marketCap', np.nan),
                'PE Ratio': info.get('trailingPE', np.nan),
                'currentPrice': info.get('currentPrice', np.nan),
                'ev_ebitda': info.get('enterpriseToEbitda', np.nan),
                'trailingPE': info.get('trailingPE', np.nan),
                'forwardPE': info.get('forwardPE', np.nan),
                'trailingEPS': info.get('trailingEps', np.nan),
                'forwardEPS': info.get('forwardEps', np.nan),
                'Dividend Yield': info.get('dividendYield', np.nan),
                'Volume': info.get('volume', np.nan),
                'grossMargins': info.get('grossMargins', np.nan),
            }
            trailingEPS = data.get('trailingEPS')
            forwardEPS = data.get('forwardEPS')
            if trailingEPS is not None and forwardEPS is not None and not pd.isna(trailingEPS) and not pd.isna(forwardEPS):
                try:
                    trailingEPS = float(trailingEPS)
                    forwardEPS = float(forwardEPS)
                    if trailingEPS != 0:
                        data['EPS Growth'] = ((forwardEPS - trailingEPS) / abs(trailingEPS)) * 100
                    else:
                        data['EPS Growth'] = np.nan
                except (ValueError, TypeError):
                    data['EPS Growth'] = np.nan
            else:
                data['EPS Growth'] = np.nan
        except Exception as e:
            print(f"Error fetching data for {ticker}: {e}")
            data = {'Ticker': ticker, 'Error': str(e)}
        rows.append(data)
        time.sleep(sleep)
    df = pd.DataFrame(rows)
    return df

def add_sector_averages(df: pd.DataFrame, numeric_cols: List[str]) -> pd.DataFrame:
    df_relative = df.copy()

    for col in numeric_cols:
        if col in df_relative.columns:
            sector_medians = df_relative.groupby('Sector')[col].transform('median')
            df_relative[col + ' vs Sector'] = df_relative[col] / sector_medians

            def cal_z_score(x):
                if x.std() == 0:
                    return 0
                return (x - x.mean()) / x.std()

            df_relative[f'{col}_zscore'] = df_relative.groupby('Sector')[col].transform(cal_z_score)

            def cal_percentile(x):
                return x.rank(pct=True) * 100

            df_relative[f'{col}_percentile'] = df_relative.groupby('Sector')[col].transform(cal_percentile)
    return df_relative
    
def plot_correlation_heatmap(df: pd.DataFrame, numeric_cols: List[str], outpath: str = 'corr_heatmap.png'):
    corr = df[numeric_cols].corr()
    plt.figure(figsize=(10, 8))
    plt.imshow(corr, cmap='coolwarm', interpolation='none')
    plt.colorbar()
    plt.xticks(range(len(corr)), corr.columns, rotation=90)
    plt.yticks(range(len(corr)), corr.columns)
    plt.title('Correlation Heatmap')
    plt.tight_layout()
    plt.savefig(outpath)
    plt.close()

def plot_eps_vs_pe(df, outpath='pe_vs_eps.png'):
    # Clean data
    df_plot = df.copy()
    df_plot = df_plot.dropna(subset=['eps_yoy', 'trailingPE'])
    
    if df_plot.empty:
        print("No points to plot for EPS vs P/E (missing data)")
        return
    
    # Get unique sectors and create color map
    sectors = df_plot['sector'].fillna('Unknown').unique().tolist()
    cmap = plt.get_cmap('tab10')
    color_map = {s: cmap(i % 10) for i, s in enumerate(sectors)}
    
    # Create scatter plot
    plt.figure(figsize=(12, 8))
    
    for sector in sectors:
        sel = df_plot[df_plot['sector'] == sector]
        if not sel.empty:
            plt.scatter(sel['eps_yoy'], sel['trailingPE'], 
                       label=sector, s=60, alpha=0.7, color=color_map[sector])
    
    # Add ticker labels
    for _, row in df_plot.iterrows():
        plt.annotate(row['ticker'], 
                    (row['eps_yoy'], row['trailingPE']), 
                    fontsize=8, alpha=0.8, xytext=(2, 2), textcoords='offset points')
        
        plt.xlabel('EPS YoY Growth (%)', fontsize=12)
        plt.ylabel('Trailing P/E Ratio', fontsize=12)
        plt.title('EPS YoY vs P/E Ratio (Colored by Sector)', fontsize=14, pad=20)
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=10)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(outpath, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Saved scatter plot to {outpath}")
    return

def plot_sector_analysis(df: pd.DataFrame, metric: str, outpath: str = 'sector_analysis.png'):
    if metric not in df.columns:
        print(f"Metric '{metric}' not found in DataFrame columns.")
        return
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # 1. Sector distribution
    sector_counts = df_sector['sector'].value_counts()
    axes[0, 0].pie(sector_counts.values, labels=sector_counts.index, autopct='%1.1f%%')
    axes[0, 0].set_title('Distribution by Sector')
    
    # 2. Average P/E by sector
    pe_by_sector = df_sector.groupby('sector')['trailingPE'].mean().sort_values(ascending=False)
    pe_by_sector.plot(kind='bar', ax=axes[0, 1], color='skyblue')
    axes[0, 1].set_title('Average P/E Ratio by Sector')
    axes[0, 1].set_ylabel('Average P/E')
    axes[0, 1].tick_params(axis='x', rotation=45)
    
    # 3. Market cap distribution by sector
    df_sector.boxplot(column='marketCap', by='sector', ax=axes[1, 0])
    axes[1, 0].set_title('Market Cap Distribution by Sector')
    axes[1, 0].set_ylabel('Market Cap (log scale)')
    axes[1, 0].set_yscale('log')
    axes[1, 0].tick_params(axis='x', rotation=45)
    
    # 4. EPS growth by sector
    eps_by_sector = df_sector.groupby('sector')['eps_yoy'].mean().sort_values(ascending=False)
    eps_by_sector.plot(kind='bar', ax=axes[1, 1], color='lightgreen')
    axes[1, 1].set_title('Average EPS YoY Growth by Sector')
    axes[1, 1].set_ylabel('Average EPS YoY (%)')
    axes[1, 1].tick_params(axis='x', rotation=45)
    
    plt.suptitle('Sector Analysis', fontsize=16)
    plt.tight_layout()
    plt.savefig(outpath, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved sector analysis to {outpath}")

    return

def main(tickers_file: str, sleep: float = 0.5):
    try:
        with open(tickers_file, 'r') as f:
            tickers = [line.strip() for line in f if line.strip()]
    except FileNotFoundError:
        print(f"Error: Could not find tickers file '{tickers_file}'")
        return
    except Exception as e:
        print(f"Error reading tickers file: {e}")
        return
    
    if not tickers:
        print("No tickers found in the file")
        return
    
    print(f"Starting stock screener with {len(tickers)} tickers")
    print(f"Using {sleep}s delay between API calls")

    df = build_dataframe(tickers, sleep=sleep)
    
    if df.empty:
        print('No data fetched. Exiting.')
        return

numeric_cols = ['Market Cap', 'PE Ratio', 'currentPrice', 'ev_ebitda', 'trailingPE', 'forwardPE', 'trailingEPS', 'forwardEPS', 'Dividend Yield', 'Volume', 'grossMargins', 'EPS Growth']

for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')

df.to_csv('stock_data.csv', index=False)
print("Saved raw data to 'stock_data.csv'")

df_rel = add_sector_relative(df, numeric_cols)
df_rel.to_csv('screener_with_sector_rel.csv', index=False)
print('Saved screener_with_sector_rel.csv')
    
 # Create visualizations
print("Creating visualizations...")
    
    # Filter numeric columns that have data
available_numeric_cols = [col for col in numeric_cols if col in df_rel.columns and not df_rel[col].isna().all()]
    
plot_correlation_heatmap(df_rel, available_numeric_cols, outpath='corr_heatmap.png')
plot_eps_vs_pe(df_rel, outpath='pe_vs_eps.png')
plot_sector_analysis(df_rel, outpath='sector_analysis.png')
    
    # Print summary
print('\n' + '='*50)
print('STOCK SCREENER SUMMARY')
print('='*50)
print(f'Total tickers processed: {len(df)}')
print(f'Successful data fetches: {len(df[df["sector"].notna()])}')
print(f'Failed fetches: {len(df[df["sector"].isna()])}')
print(f'Sectors found: {df["sector"].nunique()}')
print('\nFiles created:')
print(' - screener_output.csv (raw data)')
print(' - screener_with_sector_rel.csv (with sector-relative metrics)')
print(' - corr_heatmap.png (correlation matrix)')
print(' - pe_vs_eps.png (EPS vs P/E scatter plot)')
print(' - sector_analysis.png (sector analysis charts)')
print('\nSector-relative metrics available:')
print(' - Columns ending with "_rel_median" (sector median)')
print(' - Columns ending with "_zscore" (sector z-score)')
print(' - Columns ending with "_percentile" (sector percentile rank)')

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Stock Screener using yfinance')
    parser.add_argument('--tickers', required=True, 
                       help='Path to text file with tickers (one per line)')
    parser.add_argument('--sleep', type=float, default=0.5, 
                       help='Seconds pause between ticker calls (default: 0.5)')
    args = parser.parse_args()
    
    main(args.tickers, sleep=args.sleep)