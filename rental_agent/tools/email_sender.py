"""
Envoi d'emails: quittances et relances de loyers impayés.
"""
import os
import smtplib
from email.mime.application import MIMEApplication
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from pathlib import Path


def send_quittance_email(
    to_email: str,
    tenant_name: str,
    month_label: str,
    quittance_filepath: str,
    landlord_name: str,
    total_amount: float,
) -> dict:
    """
    Envoie la quittance par email avec le PDF en pièce jointe.

    Args:
        to_email: Adresse email du locataire
        tenant_name: Nom complet du locataire
        month_label: Libellé du mois (ex: 'Avril 2025')
        quittance_filepath: Chemin complet vers le fichier PDF
        landlord_name: Nom du bailleur
        total_amount: Montant total réglé en euros

    Returns:
        Dictionnaire avec le résultat de l'envoi.
    """
    subject = f"Quittance de loyer — {month_label}"
    body = (
        f"Bonjour {tenant_name},\n\n"
        f"Veuillez trouver ci-joint votre quittance de loyer pour le mois de {month_label}.\n\n"
        f"Montant total acquitté : {total_amount:,.2f} €\n\n"
        "Cette quittance confirme la bonne réception de votre règlement.\n"
        "Nous vous remercions pour votre ponctualité.\n\n"
        f"Cordialement,\n{landlord_name}"
    )
    return _send_email(
        to_email=to_email,
        subject=subject,
        body=body,
        attachment_path=quittance_filepath,
    )


def send_reminder_email(
    to_email: str,
    tenant_name: str,
    month_label: str,
    amount_due: float,
    amount_received: float,
    landlord_name: str,
    is_first_reminder: bool = True,
) -> dict:
    """
    Envoie une relance pour loyer impayé ou partiellement réglé.

    Args:
        to_email: Adresse email du locataire
        tenant_name: Nom complet du locataire
        month_label: Libellé du mois (ex: 'Avril 2025')
        amount_due: Montant total dû en euros
        amount_received: Montant déjà reçu en euros
        landlord_name: Nom du bailleur
        is_first_reminder: True = premier rappel, False = mise en demeure

    Returns:
        Dictionnaire avec le résultat de l'envoi.
    """
    remaining = round(amount_due - amount_received, 2)
    level = "RAPPEL" if is_first_reminder else "MISE EN DEMEURE"
    subject = f"{level} — Loyer {month_label} — Solde dû : {remaining:,.2f} €"

    if is_first_reminder:
        body = (
            f"Bonjour {tenant_name},\n\n"
            f"Sauf erreur de notre part, nous n'avons pas reçu le règlement complet "
            f"de votre loyer pour le mois de {month_label}.\n\n"
            f"  • Loyer + charges dus : {amount_due:,.2f} €\n"
            f"  • Montant reçu        : {amount_received:,.2f} €\n"
            f"  • Solde restant       : {remaining:,.2f} €\n\n"
            "Nous vous prions de bien vouloir régulariser cette situation dans les meilleurs délais.\n\n"
            "Si ce paiement a déjà été effectué, veuillez ignorer ce message "
            "ou nous contacter afin de vérifier votre virement.\n\n"
            f"Cordialement,\n{landlord_name}"
        )
    else:
        body = (
            f"Bonjour {tenant_name},\n\n"
            f"Malgré notre précédent rappel, le loyer du mois de {month_label} "
            f"n'est toujours pas réglé intégralement.\n\n"
            f"  • Loyer + charges dus : {amount_due:,.2f} €\n"
            f"  • Montant reçu        : {amount_received:,.2f} €\n"
            f"  • Solde restant       : {remaining:,.2f} €\n\n"
            "Nous vous demandons de régulariser cette situation sous 8 jours à compter "
            "de la réception de ce message.\n\n"
            "À défaut de règlement, nous nous verrons dans l'obligation d'engager "
            "les procédures légales prévues par le bail et la loi du 6 juillet 1989.\n\n"
            f"Cordialement,\n{landlord_name}"
        )

    return _send_email(to_email=to_email, subject=subject, body=body)


def _send_email(
    to_email: str,
    subject: str,
    body: str,
    attachment_path: str = None,
) -> dict:
    """Envoie un email via SMTP (supporte TLS)."""
    demo_mode = os.getenv("DEMO_MODE", "false").lower() == "true"
    if demo_mode:
        attachment_name = Path(attachment_path).name if attachment_path else None
        return {
            "success": True,
            "demo": True,
            "to": to_email,
            "subject": subject,
            "attachment": attachment_name,
            "message": "[MODE DÉMO] Email simulé — non envoyé",
        }

    smtp_host = os.environ["SMTP_HOST"]
    smtp_port = int(os.getenv("SMTP_PORT", "587"))
    smtp_user = os.environ["SMTP_USER"]
    smtp_password = os.environ["SMTP_PASSWORD"]
    email_from = os.getenv("EMAIL_FROM", smtp_user)

    msg = MIMEMultipart()
    msg["From"] = email_from
    msg["To"] = to_email
    msg["Subject"] = subject
    msg.attach(MIMEText(body, "plain", "utf-8"))

    if attachment_path:
        path = Path(attachment_path)
        if path.exists():
            with open(path, "rb") as f:
                part = MIMEApplication(f.read(), Name=path.name)
            part["Content-Disposition"] = f'attachment; filename="{path.name}"'
            msg.attach(part)

    with smtplib.SMTP(smtp_host, smtp_port) as server:
        server.ehlo()
        server.starttls()
        server.login(smtp_user, smtp_password)
        server.sendmail(email_from, to_email, msg.as_string())

    return {
        "success": True,
        "to": to_email,
        "subject": subject,
        "attachment": attachment_path,
    }
