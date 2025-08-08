#!/usr/bin/env python3
"""
Generate professional stock charts from real endpoint data with OpenAI-powered transcript summaries
"""

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import pandas as pd
import requests
from datetime import datetime, timedelta
from matplotlib.patches import Rectangle
import warnings
import openai
import os

warnings.filterwarnings('ignore')

# --- Configuration ---
FINVERA_API_KEY = ""
OPENAI_API_KEY = ""

# API URLs
FINVERA_STOCKS_URL = "https://api.finvera.news/stocks"
FINVERA_TRANSCRIPTS_URL = "https://api.finvera.news/delivery/api/v1/calls"

# Initialize OpenAI Client
client = openai.OpenAI(api_key=OPENAI_API_KEY) if OPENAI_API_KEY else None

def fetch_stock_data(symbol, from_date=None, to_date=None):
    """Fetch real stock data from v2/aggs endpoint"""
    if not to_date:
        to_date = datetime.now().strftime('%Y-%m-%d')
    if not from_date:
        from_date = (datetime.now() - timedelta(days=1825)).strftime('%Y-%m-%d')

    url = f"{FINVERA_STOCKS_URL}/v2/aggs/ticker/{symbol}/range/1/day/{from_date}/{to_date}"
    params = {'apikey': FINVERA_API_KEY, 'limit': 5000, 'sort': 'asc'}

    try:
        response = requests.get(url, params=params)
        response.raise_for_status()
        data = response.json()

        if data.get('status') != 'OK' or 'results' not in data:
            return None

        df = pd.DataFrame(data['results'])
        df['timestamp'] = pd.to_datetime(df['t'], unit='ms')
        df = df.rename(columns={'o': 'open', 'h': 'high', 'l': 'low', 'c': 'close', 'v': 'volume'})
        df.set_index('timestamp', inplace=True)
        return df.sort_index()
    except Exception as e:
        print(f"Error fetching stock data: {e}")
        return None

def fetch_transcripts_for_symbol(symbol):
    """Fetch and parse transcripts based on specific criteria."""
    if not FINVERA_API_KEY:
        return []

    url = FINVERA_TRANSCRIPTS_URL
    params = {'apikey': FINVERA_API_KEY, 'symbol': symbol, 'page_size': 10}
    
    print(f"Fetching transcripts from: {url} for symbol {symbol}")
    
    try:
        response = requests.get(url, params=params)
        response.raise_for_status()
        data = response.json()
        
        if not data.get('data'):
            return []

        transcripts = []
        for call in data['data']:
            valid_transcript_text = ""
            for transcript in call.get('transcripts', []):
                if transcript.get('type') == 'NON_LIVE' and len(transcript.get('text', '')) > 500:
                    valid_transcript_text = transcript['text']
                    break
            
            if call.get('start_time') and valid_transcript_text:
                transcripts.append({
                    'date': call['start_time'],
                    'transcript': valid_transcript_text
                })
        
        print(f"✓ Found and parsed {len(transcripts)} valid transcripts.")
        return transcripts
        
    except Exception as e:
        print(f"Error fetching or parsing transcripts from API: {e}")
        return []

def summarize_transcript_with_openai(transcript_text):
    """Use OpenAI API to create a concise, numerical, multi-line summary."""
    if not client:
        return "Key updates"
    
    try:
        prompt = f"""
        You are a financial analyst creating annotations for a stock chart. Your task is to extract the most important strategic highlights from the transcript.
        The summary MUST be under 150 characters and structured into 2-3 short, distinct points.
        Separate each point with a newline character (\\n).
        Prioritize key NUMBERS and financial metrics (e.g., revenue growth, margins, buybacks).

        Example of desired format:
        26% adjusted EBITDA growth\\n12% revenue increase\\nStrong execution post-divestiture

        Transcript:
        ---
        {transcript_text[:2500]}
        ---
        """

        response = client.chat.completions.create(
            model="gpt-4-turbo",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=60,
            temperature=0.2
        )
        summary = response.choices[0].message.content.strip().replace('"', '')

        # --- FIX: Replace literal '\\n' with a true newline character '\n' ---
        summary = summary.replace('\\n', '\n')
        
        print(f"Generated summary:\n---\n{summary}\n---")
        return summary
    except Exception as e:
        print(f"Error calling OpenAI API: {e}")
        return "Key updates"

def get_strategic_annotations(symbol):
    """Get strategic annotations using API transcripts and OpenAI summaries."""
    print("Fetching and processing transcripts...")
    transcripts = fetch_transcripts_for_symbol(symbol)
    annotations = []
    
    if not transcripts:
        return []

    for transcript_data in transcripts:
        summary = summarize_transcript_with_openai(transcript_data['transcript'])
        
        date_obj = pd.to_datetime(transcript_data['date'])
        formatted_date = date_obj.strftime("%b '%y")
        final_text = f"{formatted_date}: {summary}"

        annotations.append({
            'date': transcript_data['date'],
            'text': final_text
        })
    
    print(f"✓ Created {len(annotations)} annotations.")
    return sorted(annotations, key=lambda x: x['date'], reverse=True)[:3]

def get_smart_annotation_position(date_position, chart_start, chart_end, annotation_index):
    """Calculate smart positioning for annotations to avoid overlap."""
    positions = [
        (0.95, 0.85),
        (0.50, 0.45),
        (0.65, 0.75),
    ]
    return positions[annotation_index % len(positions)]

def create_line_chart(stock_data, symbol, output_file):
    """Create professional line chart with AI-generated strategic annotations."""
    fig, ax = plt.subplots(figsize=(16, 10), facecolor='white')
    ax.set_facecolor('#f8f9fa')
    price_data = stock_data['close']

    ax.plot(stock_data.index, price_data, linewidth=2.5, color='#1e3a8a', alpha=0.9)
    ax.fill_between(stock_data.index, 0, price_data, alpha=0.08, color='#1e3a8a')

    annotations = sorted(get_strategic_annotations(symbol), key=lambda x: x['date'])
    if annotations:
        chart_start, chart_end = stock_data.index.min(), stock_data.index.max()

        for i, ann in enumerate(annotations):
            try:
                ann_date = pd.to_datetime(ann['date']).tz_localize(None)

                if ann_date < chart_start:
                    print(f"Skipping annotation for {ann_date.date()} as it is outside the chart's date range.")
                    continue

                closest_idx = stock_data.index.get_indexer([ann_date], method='nearest')[0]
                closest_date = stock_data.index[closest_idx]
                closest_price = price_data.iloc[closest_idx]
                
                position = get_smart_annotation_position(ann_date, chart_start, chart_end, i)
                color = '#4a5568'

                print(f"\n--- PLOTTING ANNOTATION ---\nDate: {ann['date']}\nText:\n{ann['text']}\n--------------------------")

                ax.annotate(ann['text'],
                            xy=(closest_date, closest_price),
                            xytext=position,
                            xycoords='data', textcoords='axes fraction',
                            fontsize=9, color='#2d3748', wrap=True,
                            ha='left' if position[0] < 0.5 else 'right',
                            va='top' if position[1] > 0.5 else 'bottom',
                            bbox=dict(boxstyle="round,pad=0.6", facecolor='white', edgecolor=color, linewidth=1.5, alpha=0.9),
                            arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=-0.2', color=color, alpha=0.8, linewidth=1.5))
            except Exception as e:
                print(f"Warning: Could not add annotation for {ann['date']}: {e}")

    ax.grid(True, alpha=0.3, linestyle='-', linewidth=0.5)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x:,.0f}'))
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_minor_locator(mdates.MonthLocator(interval=3))
    
    y_min, y_max = price_data.min(), price_data.max()
    ax.set_ylim(0, y_max + y_max * 0.2)

    chart_title = f'{symbol.upper()} Stock Performance with AI-Generated Insights'
    ax.set_title(chart_title, fontsize=24, fontweight='bold', pad=20, color='#1a202c')
    ax.set_ylabel('Price (USD)', fontsize=14, fontweight='bold', color='#4a5568')
    ax.set_xlabel('Date', fontsize=14, fontweight='bold', color='#4a5568')

    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color('#cbd5e0')
    ax.spines['bottom'].set_color('#cbd5e0')
    ax.tick_params(axis='both', which='major', labelsize=12, colors='#4a5568', pad=10)
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout(pad=1.5)

    fig.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)

def generate_charts(symbol, from_date=None, to_date=None):
    """Generate line and candlestick charts for a stock symbol."""
    print(f"--- Generating chart for {symbol} ---")
    stock_data = fetch_stock_data(symbol, from_date, to_date)

    if stock_data is None or stock_data.empty:
        print("Failed to fetch stock data. Aborting.")
        return

    stock_data = stock_data[stock_data.index >= '2021-07-01']
    
    if stock_data.empty:
        print("No stock data available after July 1, 2021. Aborting.")
        return
        
    print(f"✓ Filtering data. Displaying {len(stock_data)} points from {stock_data.index.min().date()} onwards.")
    
    line_chart_file = f"{symbol}_line_chart_final.png"
    
    print("\nCreating line chart with AI annotations...")
    create_line_chart(stock_data, symbol, line_chart_file)
    print(f"\n✓ Line chart saved: {line_chart_file}")

if __name__ == "__main__":
    import sys
    symbol_to_run = "ACA"
    if len(sys.argv) > 1:
        symbol_to_run = sys.argv[1].upper()
    
    if not OPENAI_API_KEY:
        print("\nERROR: OPENAI_API_KEY environment variable not set.")
        print("Please set the key and run the script again.")
    else:
        generate_charts(symbol_to_run)
