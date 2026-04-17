"""
Agent principal de gestion locative — orchestré par Claude (Anthropic).

Usage:
    python -m rental_agent.agent [YYYY-MM] [bnp|pennylane|demo]

Exemple:
    python -m rental_agent.agent 2025-04 demo
"""
import calendar
import json
import os
import sys
from datetime import date
from pathlib import Path

import anthropic
from anthropic import beta_tool
from dotenv import load_dotenv

load_dotenv()

# ── Imports relatifs ────────────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).parent.parent))
from rental_agent.tools.bank_connector import get_rent_payments
from rental_agent.tools.email_sender import send_quittance_email, send_reminder_email
from rental_agent.tools.quittance_generator import generate_quittance
from rental_agent.tools.tracking import get_tracking_summary, update_rent_status

# ── Configuration ───────────────────────────────────────────────────────────
LANDLORD_NAME = os.getenv("LANDLORD_NAME", "Votre Bailleur")
LANDLORD_ADDRESS = os.getenv("LANDLORD_ADDRESS", "Adresse bailleur non renseignée")
TENANTS_FILE = Path(__file__).parent / "data" / "tenants.json"

client = anthropic.Anthropic()


def _load_tenants() -> list[dict]:
    with open(TENANTS_FILE, encoding="utf-8") as f:
        return json.load(f)["tenants"]


# ═══════════════════════════════════════════════════════════════════════════
# OUTILS CLAUDE
# Chaque @beta_tool est appelé automatiquement par le SDK quand Claude
# décide d'utiliser l'outil correspondant.
# ═══════════════════════════════════════════════════════════════════════════


@beta_tool
def get_tenants_info() -> str:
    """
    Retourne la liste complète des locataires avec leurs informations de bail.

    Aucun argument requis.
    """
    tenants = _load_tenants()
    return json.dumps(tenants, ensure_ascii=False, default=str, indent=2)


@beta_tool
def fetch_bank_transactions(
    date_from: str,
    date_to: str,
    source: str = "bnp",
) -> str:
    """
    Récupère les transactions bancaires depuis BNP Paribas ou Pennylane.

    Args:
        date_from: Date de début au format YYYY-MM-DD
        date_to: Date de fin au format YYYY-MM-DD
        source: Source bancaire: 'bnp', 'pennylane', ou 'demo'
    """
    transactions = get_rent_payments(date_from, date_to, source=source)
    return json.dumps(transactions, ensure_ascii=False, indent=2)


@beta_tool
def update_payment_tracking(
    tenant_name: str,
    property_address: str,
    month: str,
    rent_due: float,
    charges: float,
    amount_received: float,
    payment_date: str,
    status: str,
    notes: str = "",
    quittance_sent: bool = False,
) -> str:
    """
    Met à jour le fichier Excel de suivi des loyers pour un locataire.

    Args:
        tenant_name: Nom complet du locataire
        property_address: Adresse du bien loué
        month: Mois au format YYYY-MM (ex: '2025-04')
        rent_due: Loyer de base en euros
        charges: Charges mensuelles en euros
        amount_received: Montant effectivement reçu en euros
        payment_date: Date de réception YYYY-MM-DD ou chaîne vide si non reçu
        status: Statut parmi 'Payé', 'En retard', 'Impayé', 'Partiel'
        notes: Notes optionnelles
        quittance_sent: Mettre True si la quittance a déjà été envoyée
    """
    result = update_rent_status(
        tenant_name=tenant_name,
        property_address=property_address,
        month=month,
        rent_due=rent_due,
        charges=charges,
        amount_received=amount_received,
        payment_date=payment_date,
        status=status,
        notes=notes,
        quittance_sent=quittance_sent,
    )
    return json.dumps(result, ensure_ascii=False)


@beta_tool
def create_quittance_pdf(
    tenant_name: str,
    tenant_address: str,
    property_address: str,
    month: str,
    rent_amount: float,
    charges: float,
    payment_date: str,
    quittance_number: str = "",
) -> str:
    """
    Génère une quittance de loyer PDF (conforme loi ALUR) pour un locataire.

    Args:
        tenant_name: Nom complet du locataire
        tenant_address: Adresse personnelle du locataire
        property_address: Adresse du bien loué
        month: Mois au format YYYY-MM (ex: '2025-04')
        rent_amount: Loyer hors charges en euros
        charges: Charges mensuelles en euros
        payment_date: Date de paiement au format DD/MM/YYYY
        quittance_number: Numéro de quittance optionnel (ex: '2025-04-001')
    """
    result = generate_quittance(
        tenant_name=tenant_name,
        tenant_address=tenant_address,
        landlord_name=LANDLORD_NAME,
        landlord_address=LANDLORD_ADDRESS,
        property_address=property_address,
        month=month,
        rent_amount=rent_amount,
        charges=charges,
        payment_date=payment_date,
        quittance_number=quittance_number,
    )
    return json.dumps(result, ensure_ascii=False)


@beta_tool
def send_tenant_quittance(
    tenant_email: str,
    tenant_name: str,
    month_label: str,
    quittance_filepath: str,
    total_amount: float,
) -> str:
    """
    Envoie la quittance PDF par email au locataire.

    Args:
        tenant_email: Adresse email du locataire
        tenant_name: Nom complet du locataire
        month_label: Libellé du mois (ex: 'Avril 2025')
        quittance_filepath: Chemin absolu vers le fichier PDF quittance
        total_amount: Montant total réglé en euros
    """
    result = send_quittance_email(
        to_email=tenant_email,
        tenant_name=tenant_name,
        month_label=month_label,
        quittance_filepath=quittance_filepath,
        landlord_name=LANDLORD_NAME,
        total_amount=total_amount,
    )
    return json.dumps(result, ensure_ascii=False)


@beta_tool
def send_payment_reminder(
    tenant_email: str,
    tenant_name: str,
    month_label: str,
    amount_due: float,
    amount_received: float,
    is_first_reminder: bool = True,
) -> str:
    """
    Envoie un email de relance pour loyer impayé ou partiellement réglé.

    Args:
        tenant_email: Adresse email du locataire
        tenant_name: Nom complet du locataire
        month_label: Libellé du mois (ex: 'Avril 2025')
        amount_due: Montant total dû en euros (loyer + charges)
        amount_received: Montant déjà reçu en euros (0 si aucun paiement)
        is_first_reminder: True pour un rappel, False pour une mise en demeure
    """
    result = send_reminder_email(
        to_email=tenant_email,
        tenant_name=tenant_name,
        month_label=month_label,
        amount_due=amount_due,
        amount_received=amount_received,
        landlord_name=LANDLORD_NAME,
        is_first_reminder=is_first_reminder,
    )
    return json.dumps(result, ensure_ascii=False)


@beta_tool
def get_month_summary(month: str) -> str:
    """
    Retourne le résumé des paiements du mois depuis le fichier de suivi.

    Args:
        month: Mois au format YYYY-MM (ex: '2025-04')
    """
    summary = get_tracking_summary(month)
    return json.dumps(summary, ensure_ascii=False, default=str, indent=2)


# ═══════════════════════════════════════════════════════════════════════════
# PROMPT SYSTÈME
# ═══════════════════════════════════════════════════════════════════════════

SYSTEM_PROMPT = f"""Tu es un agent de gestion locative automatisé travaillant pour {LANDLORD_NAME}.

## Mission mensuelle

Chaque mois, tu dois:
1. Récupérer la liste des locataires et leurs loyers attendus
2. Récupérer les transactions bancaires du mois
3. Croiser les deux: identifier quel locataire a payé, combien et quand
4. Mettre à jour le fichier de suivi Excel pour chaque locataire
5. Pour les locataires ayant payé intégralement:
   - Générer la quittance PDF
   - Envoyer la quittance par email
6. Pour les locataires n'ayant pas payé ou ayant payé partiellement:
   - Envoyer un email de relance
7. Produire un rapport de synthèse final

## Règles de correspondance loyer/transaction

Pour identifier qu'une transaction correspond à un locataire:
- Recherche le nom du locataire (ou sa référence bancaire) dans le libellé
- La tolérance de montant est de ±5€ (frais bancaires possibles)
- Si plusieurs transactions du même locataire dans le mois → additionner

## Règles de statut

- **Payé** : montant reçu ≥ loyer + charges
- **Partiel** : 0 < montant reçu < loyer + charges
- **Impayé** : aucun paiement reçu
- **En retard** : paiement reçu mais après le 5ème du mois

## Numérotation des quittances

Format: YYYY-MM-NNN (ex: 2025-04-001, 2025-04-002...)

## Instructions générales

- Traite chaque locataire l'un après l'autre
- Envoie TOUJOURS les quittances AVANT les relances
- Documente chaque action dans les notes du fichier de suivi
- Sois précis sur les montants (2 décimales)
- La date d'aujourd'hui est: {date.today().isoformat()}
"""


# ═══════════════════════════════════════════════════════════════════════════
# POINT D'ENTRÉE PRINCIPAL
# ═══════════════════════════════════════════════════════════════════════════


def run_monthly_check(month: str = None, bank_source: str = None) -> str:
    """
    Lance le contrôle mensuel complet des loyers via l'agent Claude.

    Args:
        month: Mois à traiter YYYY-MM (défaut: mois courant)
        bank_source: 'bnp', 'pennylane', ou 'demo' (défaut: env BANK_SOURCE)

    Returns:
        Rapport final produit par l'agent.
    """
    if not month:
        month = date.today().strftime("%Y-%m")

    if not bank_source:
        bank_source = os.getenv("BANK_SOURCE", "bnp")

    year, mo = month.split("-")
    last_day = calendar.monthrange(int(year), int(mo))[1]
    date_from = f"{year}-{mo}-01"
    date_to = f"{year}-{mo}-{last_day:02d}"

    user_message = (
        f"Effectue le contrôle mensuel des loyers pour le mois de {month}.\n\n"
        f"Paramètres:\n"
        f"- Période: du {date_from} au {date_to}\n"
        f"- Source bancaire: {bank_source}\n\n"
        f"Commence par récupérer la liste des locataires, puis les transactions "
        f"bancaires, puis traite chaque locataire selon les règles définies. "
        f"Termine par un rapport de synthèse complet."
    )

    tools = [
        get_tenants_info,
        fetch_bank_transactions,
        update_payment_tracking,
        create_quittance_pdf,
        send_tenant_quittance,
        send_payment_reminder,
        get_month_summary,
    ]

    runner = client.beta.messages.tool_runner(
        model="claude-opus-4-7",
        max_tokens=16000,
        thinking={"type": "adaptive"},
        system=SYSTEM_PROMPT,
        tools=tools,
        messages=[{"role": "user", "content": user_message}],
    )

    final_message = None
    for message in runner:
        final_message = message

    if final_message:
        for block in final_message.content:
            if block.type == "text":
                return block.text

    return "Contrôle mensuel terminé (aucun rapport généré)."


if __name__ == "__main__":
    _month = sys.argv[1] if len(sys.argv) > 1 else None
    _source = sys.argv[2] if len(sys.argv) > 2 else None
    print(run_monthly_check(month=_month, bank_source=_source))
