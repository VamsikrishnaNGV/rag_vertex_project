# backfill.py
from app import backfill
import sys

if __name__ == "__main__":
    prefix = sys.argv[1] if len(sys.argv) > 1 else ""
    backfill(prefix)
