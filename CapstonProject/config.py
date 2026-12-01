"""Shared paths and project-wide constants. Every script imports from here."""
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# data
RAW_DIR = ROOT / "data" / "raw"
CLEAN_DIR = ROOT / "data" / "clean"
POLICY_DIR = ROOT / "data" / "policies"
DB_PATH = ROOT / "data" / "tataplay.db"

# sql and outputs
QUERIES_SQL = ROOT / "sql" / "queries.sql"
OUTPUT_DIR = ROOT / "outputs"

# project-wide constants
SNAPSHOT = date(2026, 3, 31)  # observation window ends here; churn label covers April 2026
RANDOM_STATE = 42

# Part B cost model (INR)
COST_MISSED_CHURNER = 1200
COST_NEEDLESS_OFFER = 300

# Part D
MODEL_NAME = "openai/gpt-4o-mini"                  # payload model for the offline mock (as the brief specifies)
LIVE_MODEL_NAME = "nvidia/nemotron-3.5-lightning"  # free OpenRouter model, used only when LLM_MODE=live
