"""
Générateur de quittances de loyer en PDF (format A4, conforme loi ALUR).
"""
import os
from datetime import date
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

QUITTANCE_DIR = os.getenv("QUITTANCE_DIR", "rental_agent/data/quittances")

MONTH_NAMES = {
    "01": "Janvier",
    "02": "Février",
    "03": "Mars",
    "04": "Avril",
    "05": "Mai",
    "06": "Juin",
    "07": "Juillet",
    "08": "Août",
    "09": "Septembre",
    "10": "Octobre",
    "11": "Novembre",
    "12": "Décembre",
}

BRAND_COLOR = colors.HexColor("#2F5496")
LIGHT_BG = colors.HexColor("#E8F0FE")
ROW_ALT = colors.HexColor("#F8F9FA")


def generate_quittance(
    tenant_name: str,
    tenant_address: str,
    landlord_name: str,
    landlord_address: str,
    property_address: str,
    month: str,
    rent_amount: float,
    charges: float,
    payment_date: str,
    quittance_number: str = "",
) -> dict:
    """
    Génère une quittance de loyer PDF (conforme loi ALUR).

    Args:
        tenant_name: Nom complet du locataire
        tenant_address: Adresse du locataire
        landlord_name: Nom du bailleur
        landlord_address: Adresse du bailleur
        property_address: Adresse du bien loué
        month: Mois au format YYYY-MM
        rent_amount: Loyer hors charges en euros
        charges: Charges mensuelles en euros
        payment_date: Date de paiement au format DD/MM/YYYY
        quittance_number: Numéro de quittance optionnel

    Returns:
        Dictionnaire avec chemin du fichier et informations.
    """
    output_dir = Path(QUITTANCE_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)

    safe_tenant = tenant_name.replace(" ", "_").replace("/", "-")
    filename = f"quittance_{month}_{safe_tenant}.pdf"
    filepath = output_dir / filename

    year, mo = month.split("-")
    month_label = f"{MONTH_NAMES[mo]} {year}"
    total = round(rent_amount + charges, 2)

    doc = SimpleDocTemplate(
        str(filepath),
        pagesize=A4,
        rightMargin=2.5 * cm,
        leftMargin=2.5 * cm,
        topMargin=2 * cm,
        bottomMargin=2 * cm,
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "QTitle",
        parent=styles["Heading1"],
        fontSize=20,
        spaceAfter=4,
        alignment=TA_CENTER,
        textColor=BRAND_COLOR,
    )
    center_style = ParagraphStyle(
        "QCenter",
        parent=styles["Normal"],
        fontSize=11,
        spaceAfter=4,
        alignment=TA_CENTER,
    )
    section_style = ParagraphStyle(
        "QSection",
        parent=styles["Normal"],
        fontSize=12,
        spaceBefore=10,
        spaceAfter=4,
        textColor=BRAND_COLOR,
        fontName="Helvetica-Bold",
    )
    normal = styles["Normal"]
    small_italic = ParagraphStyle(
        "QSmall",
        parent=normal,
        fontSize=8,
        textColor=colors.grey,
    )

    content = []

    # ── En-tête ────────────────────────────────────────────────────
    content.append(Paragraph("QUITTANCE DE LOYER", title_style))
    if quittance_number:
        content.append(Paragraph(f"N° {quittance_number}", center_style))
    content.append(Paragraph(f"Mois de {month_label}", center_style))

    # Séparateur visuel
    content.append(Spacer(1, 0.3 * cm))
    sep_table = Table([[""] * 1], colWidths=[15 * cm])
    sep_table.setStyle(
        TableStyle([("LINEABOVE", (0, 0), (-1, 0), 1, BRAND_COLOR)])
    )
    content.append(sep_table)
    content.append(Spacer(1, 0.3 * cm))

    # ── Parties ────────────────────────────────────────────────────
    parties_data = [
        [
            Paragraph("<b>BAILLEUR</b>", section_style),
            Paragraph("<b>LOCATAIRE</b>", section_style),
        ],
        [
            Paragraph(f"<b>Nom :</b> {landlord_name}", normal),
            Paragraph(f"<b>Nom :</b> {tenant_name}", normal),
        ],
        [
            Paragraph(f"<b>Adresse :</b> {landlord_address}", normal),
            Paragraph(f"<b>Adresse :</b> {tenant_address}", normal),
        ],
    ]
    parties_table = Table(parties_data, colWidths=[8 * cm, 8 * cm])
    parties_table.setStyle(
        TableStyle(
            [
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 0),
                ("RIGHTPADDING", (0, 0), (-1, -1), 12),
            ]
        )
    )
    content.append(parties_table)
    content.append(Spacer(1, 0.3 * cm))

    content.append(Paragraph("BIEN LOUÉ", section_style))
    content.append(Paragraph(f"<b>Adresse :</b> {property_address}", normal))
    content.append(Spacer(1, 0.4 * cm))

    # ── Tableau des montants ───────────────────────────────────────
    content.append(Paragraph("DÉTAIL DU PAIEMENT", section_style))

    amount_data = [
        ["Désignation", "Montant"],
        ["Loyer principal", f"{rent_amount:,.2f} €"],
        ["Charges récupérables", f"{charges:,.2f} €"],
        ["TOTAL ACQUITTÉ", f"{total:,.2f} €"],
    ]
    amount_table = Table(amount_data, colWidths=[11 * cm, 5 * cm])
    amount_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), BRAND_COLOR),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, 0), 11),
                ("BACKGROUND", (0, 3), (-1, 3), LIGHT_BG),
                ("FONTNAME", (0, 3), (-1, 3), "Helvetica-Bold"),
                ("ALIGN", (1, 0), (1, -1), "RIGHT"),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.lightgrey),
                ("ROWBACKGROUNDS", (0, 1), (-1, 2), [colors.white, ROW_ALT]),
                ("TOPPADDING", (0, 0), (-1, -1), 7),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
                ("LEFTPADDING", (0, 0), (0, -1), 10),
                ("RIGHTPADDING", (1, 0), (1, -1), 10),
            ]
        )
    )
    content.append(amount_table)
    content.append(Spacer(1, 0.5 * cm))

    # ── Attestation légale ─────────────────────────────────────────
    content.append(
        Paragraph(
            f"Je soussigné(e) <b>{landlord_name}</b>, bailleur, déclare avoir reçu de "
            f"<b>{tenant_name}</b>, locataire du logement désigné ci-dessus, "
            f"la somme de <b>{total:,.2f} euros ({total:,.2f} €)</b> "
            f"au titre du loyer et des charges du mois de <b>{month_label}</b>, "
            f"dont acquit en date du <b>{payment_date}</b>.",
            normal,
        )
    )
    content.append(Spacer(1, 0.3 * cm))
    content.append(
        Paragraph(
            "Cette quittance annule tous les reçus qui auraient pu être établis "
            "précédemment en cas de règlement partiel du loyer susmentionné. "
            "(Art. 21 de la loi n° 89-462 du 6 juillet 1989)",
            small_italic,
        )
    )
    content.append(Spacer(1, 1 * cm))

    # ── Signature ──────────────────────────────────────────────────
    today = date.today().strftime("%d/%m/%Y")
    sig_data = [
        [f"Fait le {today}", ""],
        ["", ""],
        ["<b>Signature du bailleur :</b>", ""],
        ["", ""],
        ["", ""],
        ["_________________________", ""],
        [landlord_name, ""],
    ]
    sig_rows = [
        [Paragraph(cell, normal) if cell else "" for cell in row]
        for row in sig_data
    ]
    sig_table = Table(sig_rows, colWidths=[9 * cm, 7 * cm])
    sig_table.setStyle(TableStyle([("LEFTPADDING", (0, 0), (-1, -1), 0)]))
    content.append(sig_table)

    doc.build(content)

    return {
        "success": True,
        "filepath": str(filepath.resolve()),
        "filename": filename,
        "month": month_label,
        "tenant": tenant_name,
        "total": total,
    }
