"""
Planificateur mensuel — exécute le contrôle des loyers le N-ème jour de chaque mois.

Usage:
    python -m rental_agent.scheduler
"""
import logging
import os
import sys
from datetime import datetime
from pathlib import Path

import schedule
import time
from dotenv import load_dotenv

load_dotenv()

LOG_FILE = Path(__file__).parent / "data" / "agent.log"
LOG_FILE.parent.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE, encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ],
)
logger = logging.getLogger(__name__)


def _run_monthly_job():
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from rental_agent.agent import run_monthly_check

    bank_source = os.getenv("BANK_SOURCE", "bnp")
    logger.info(f"=== Démarrage contrôle mensuel — source: {bank_source} ===")
    try:
        report = run_monthly_check(bank_source=bank_source)
        logger.info("=== Contrôle terminé avec succès ===")
        logger.info(report)
    except Exception as exc:
        logger.error(f"Erreur lors du contrôle mensuel: {exc}", exc_info=True)


def start_scheduler():
    """Lance le planificateur. Bloquant — utiliser en production ou en systemd."""
    check_day = int(os.getenv("CHECK_DAY", "5"))
    check_time = os.getenv("CHECK_TIME", "09:00")

    logger.info(
        f"Planificateur démarré — "
        f"exécution chaque {check_day} du mois à {check_time}"
    )

    def _daily_trigger():
        if datetime.now().day == check_day:
            _run_monthly_job()

    schedule.every().day.at(check_time).do(_daily_trigger)

    while True:
        schedule.run_pending()
        time.sleep(60)


if __name__ == "__main__":
    # Option --run-now pour tester sans attendre
    if len(sys.argv) > 1 and sys.argv[1] == "--run-now":
        _run_monthly_job()
    else:
        start_scheduler()
