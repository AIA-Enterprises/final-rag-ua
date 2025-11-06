import hashlib
import re
from typing import Optional

import phonenumbers


def normalize_phone(raw: Optional[str], default_region: str = "UA") -> Optional[str]:
    if not raw:
        return None
    digits = re.sub(r"[^0-9+]+", "", raw)
    if not digits:
        return None
    try:
        parsed = phonenumbers.parse(digits, default_region)
        if not phonenumbers.is_possible_number(parsed) or not phonenumbers.is_valid_number(parsed):
            return digits  # return sanitized fallback even if not strictly valid
        return phonenumbers.format_number(parsed, phonenumbers.PhoneNumberFormat.E164)
    except phonenumbers.NumberParseException:
        return digits


def compute_digest(name: Optional[str], phone: Optional[str], email: Optional[str]) -> Optional[str]:
    if not any([name, phone, email]):
        return None
    payload = "|".join(
        part.strip().lower() for part in [name or "", phone or "", email or ""] if part
    )
    if not payload:
        return None
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
