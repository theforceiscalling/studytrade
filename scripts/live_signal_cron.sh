#!/usr/bin/env bash
# ==============================================================================
# StudyTrade — Live Market Signal Scanner & Paper Trade Cron
# Runs every 2 minutes during market hours (Mon-Fri 09:15-15:30 IST / 03:45-10:00 UTC)
# ==============================================================================
set -euo pipefail

APP_DIR="${APP_DIR:-/opt/studytrade}"
LOG_FILE="${APP_DIR}/data/live_signal_cron.log"

cd "${APP_DIR}"
if [ -f ".venv/bin/activate" ]; then
    source .venv/bin/activate
fi

PYTHONPATH="${APP_DIR}/src:${APP_DIR}/web" python3 -c "
from datetime import datetime
from pathlib import Path
from studytrade.paper.auto_trader import get_auto_trader

data_dir = Path('${APP_DIR}/data')
report = get_auto_trader(data_dir).run_cycle()
opened = len(report.get('opened_trades', []))
closed = len(report.get('closed_trades', []))
if opened or closed:
    print(f'[{datetime.now().isoformat(timespec=\"seconds\")}] Live cron: opened={opened}, closed={closed}')
" >> "${LOG_FILE}" 2>&1
