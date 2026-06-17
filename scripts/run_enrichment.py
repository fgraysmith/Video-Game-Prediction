"""
Standalone RAWG enrichment script.
Run this instead of the notebook cell when the dataset is large.
Logs progress to stdout and saves incrementally to data/processed/games_enriched.csv.
"""

import sys
import os
import logging

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from dotenv import load_dotenv
load_dotenv()

from src.data_loader import merge_vgchartz_sources, enrich_with_rawg, save_processed

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s %(levelname)s %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler('enrichment.log', encoding='utf-8'),
    ]
)
logger = logging.getLogger(__name__)

RAWG_API_KEY = os.getenv('RAWG_API_KEY', '')
if not RAWG_API_KEY:
    logger.error('RAWG_API_KEY not set in .env — aborting.')
    sys.exit(1)

logger.info('Loading VGChartz data...')
df = merge_vgchartz_sources('data/raw/vgsales.csv')
logger.info('Loaded %d games (year range %d–%d)', len(df), int(df['Year'].min()), int(df['Year'].max()))

logger.info('Starting RAWG enrichment (cached requests skip the API)...')
df_enriched = enrich_with_rawg(df, api_key=RAWG_API_KEY, score_cutoff=80.0)

matched = df_enriched['rawg_match_score'].notna()
mc_filled = df_enriched['metacritic'].notna()
logger.info('Match rate: %d / %d (%.1f%%)', matched.sum(), len(df_enriched), matched.mean() * 100)
logger.info('Metacritic populated: %d (%.1f%%)', mc_filled.sum(), mc_filled.mean() * 100)

save_processed(df_enriched, 'data/processed/games_enriched.csv')
logger.info('Done. Saved to data/processed/games_enriched.csv')
