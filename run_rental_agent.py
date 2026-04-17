#!/usr/bin/env python3
"""
Point d'entrée unique pour l'agent de gestion locative.

Usage:
    python run_rental_agent.py                    # mois courant, source .env
    python run_rental_agent.py 2025-04            # mois spécifique
    python run_rental_agent.py 2025-04 demo       # mode démo (sans email réel)
    python run_rental_agent.py 2025-04 pennylane  # source Pennylane
    python run_rental_agent.py --schedule         # démarrer le planificateur mensuel
"""
import sys

from dotenv import load_dotenv

load_dotenv()

if __name__ == "__main__":
    if "--schedule" in sys.argv:
        from rental_agent.scheduler import start_scheduler
        start_scheduler()
    else:
        from rental_agent.agent import run_monthly_check
        month = sys.argv[1] if len(sys.argv) > 1 else None
        source = sys.argv[2] if len(sys.argv) > 2 else None
        report = run_monthly_check(month=month, bank_source=source)
        print(report)
