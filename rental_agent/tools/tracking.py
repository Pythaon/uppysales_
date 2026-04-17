"""
Gestion du fichier Excel de suivi des loyers.
"""
import os
from pathlib import Path

import openpyxl
from openpyxl.styles import PatternFill, Font, Alignment

TRACKING_FILE = os.getenv(
    "TRACKING_FILE", "rental_agent/data/suivi_loyers.xlsx"
)

STATUS_COLORS = {
    "Payé": "90EE90",
    "En retard": "FFD700",
    "Impayé": "FF6B6B",
    "Partiel": "FFA500",
}

HEADERS = [
    "Locataire",
    "Bien",
    "Mois",
    "Loyer dû (€)",
    "Charges (€)",
    "Total dû (€)",
    "Montant reçu (€)",
    "Date de paiement",
    "Statut",
    "Notes",
    "Quittance envoyée",
]

COL_WIDTHS = [22, 35, 12, 14, 12, 14, 16, 18, 12, 35, 20]


def _ensure_workbook() -> openpyxl.Workbook:
    path = Path(TRACKING_FILE)
    path.parent.mkdir(parents=True, exist_ok=True)

    if path.exists():
        return openpyxl.load_workbook(path)

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Suivi Loyers"
    ws.append(HEADERS)

    header_font = Font(bold=True, color="FFFFFF")
    header_fill = PatternFill(
        start_color="2F5496", end_color="2F5496", fill_type="solid"
    )
    for col_num in range(1, len(HEADERS) + 1):
        cell = ws.cell(row=1, column=col_num)
        cell.font = header_font
        cell.fill = header_fill
        cell.alignment = Alignment(horizontal="center", vertical="center")
        ws.column_dimensions[
            openpyxl.utils.get_column_letter(col_num)
        ].width = COL_WIDTHS[col_num - 1]

    ws.freeze_panes = "A2"
    wb.save(path)
    return wb


def update_rent_status(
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
) -> dict:
    """
    Ajoute ou met à jour une ligne dans le fichier de suivi Excel.

    Args:
        tenant_name: Nom complet du locataire
        property_address: Adresse du bien loué
        month: Mois au format YYYY-MM
        rent_due: Loyer de base en euros
        charges: Charges mensuelles en euros
        amount_received: Montant effectivement reçu en euros
        payment_date: Date de réception (YYYY-MM-DD) ou chaîne vide
        status: 'Payé' | 'En retard' | 'Impayé' | 'Partiel'
        notes: Notes optionnelles
        quittance_sent: Quittance déjà envoyée ?

    Returns:
        Dictionnaire avec le résultat de l'opération.
    """
    wb = _ensure_workbook()
    ws = wb.active

    existing_row = None
    for row_idx in range(2, ws.max_row + 1):
        name_cell = ws.cell(row=row_idx, column=1).value
        month_cell = ws.cell(row=row_idx, column=3).value
        if name_cell == tenant_name and month_cell == month:
            existing_row = row_idx
            break

    total_due = rent_due + charges
    row_data = [
        tenant_name,
        property_address,
        month,
        rent_due,
        charges,
        total_due,
        amount_received,
        payment_date,
        status,
        notes,
        "Oui" if quittance_sent else "Non",
    ]

    if existing_row:
        for col_idx, value in enumerate(row_data, start=1):
            ws.cell(row=existing_row, column=col_idx, value=value)
        target_row = existing_row
    else:
        ws.append(row_data)
        target_row = ws.max_row

    color = STATUS_COLORS.get(status, "FFFFFF")
    fill = PatternFill(start_color=color, end_color=color, fill_type="solid")
    status_cell = ws.cell(row=target_row, column=9)
    status_cell.fill = fill
    status_cell.alignment = Alignment(horizontal="center")

    for col_idx in [4, 5, 6, 7]:
        ws.cell(row=target_row, column=col_idx).number_format = "#,##0.00"

    path = Path(TRACKING_FILE)
    wb.save(path)

    action = "mis à jour" if existing_row else "ajouté"
    return {
        "success": True,
        "message": f"Ligne {action} : {tenant_name} — {month}",
        "row": target_row,
        "file": str(path.resolve()),
    }


def get_tracking_summary(month: str) -> dict:
    """
    Retourne le résumé des paiements pour un mois donné.

    Args:
        month: Mois au format YYYY-MM

    Returns:
        Dictionnaire avec les statistiques du mois.
    """
    wb = _ensure_workbook()
    ws = wb.active

    rows = []
    for row in ws.iter_rows(min_row=2, values_only=True):
        if row[2] == month:
            rows.append(
                {
                    "tenant": row[0],
                    "property": row[1],
                    "month": row[2],
                    "rent_due": row[3],
                    "charges": row[4],
                    "total_due": row[5],
                    "amount_received": row[6],
                    "payment_date": str(row[7]) if row[7] else "",
                    "status": row[8],
                    "notes": row[9] or "",
                    "quittance_sent": row[10],
                }
            )

    paid = [r for r in rows if r["status"] == "Payé"]
    late = [r for r in rows if r["status"] == "En retard"]
    unpaid = [r for r in rows if r["status"] == "Impayé"]
    partial = [r for r in rows if r["status"] == "Partiel"]

    return {
        "month": month,
        "total_tenants": len(rows),
        "paid": len(paid),
        "late": len(late),
        "unpaid": len(unpaid),
        "partial": len(partial),
        "total_due": round(sum(r["total_due"] or 0 for r in rows), 2),
        "total_received": round(sum(r["amount_received"] or 0 for r in rows), 2),
        "rows": rows,
    }
