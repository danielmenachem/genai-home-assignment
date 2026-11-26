from datetime import date

def is_valid_mobile(phone: str) -> bool:
    return phone == "" or (phone.startswith("05") and len(phone) == 10)


def is_valid_landline(phone: str) -> bool:
    if phone == "":
        return True
    if phone.startswith("07"):
        return len(phone) == 10
    return phone[:2] in ("02", "03", "04", "08", "09") and len(phone) == 9


def is_valid_id(id_number: str) -> bool:
    if len(id_number) != 9 or not id_number.isdigit():
        return False
    total = 0
    for i, ch in enumerate(id_number):
        n = int(ch) * (1 if i % 2 == 0 else 2)
        total += n if n < 10 else n - 9
    return total % 10 == 0


def is_valid_time(time: str) -> bool:
    if time == "":
        return True
    hours, sep, minutes = time.partition(":")
    if not sep or not hours.isdigit() or not minutes.isdigit() or len(minutes) != 2:
        return False
    return 0 <= int(hours) <= 23 and 0 <= int(minutes) <= 59


def to_date(parts) -> date | None:
    try:
        return date(int(parts.year), int(parts.month), int(parts.day))
    except ValueError:
        return None


def check_date_order(extracted) -> list[str]:
    ordered = [
        ("תאריך לידה", to_date(extracted.dateOfBirth)),
        ("תאריך הפגיעה", to_date(extracted.dateOfInjury)),
        ("תאריך מילוי הטופס", to_date(extracted.formFillingDate)),
        ("תאריך קבלת הטופס בקופה", to_date(extracted.formReceiptDateAtClinic)),
    ]
    known = [(name, d) for name, d in ordered if d is not None]
    warnings = []
    for (name_a, a), (name_b, b) in zip(known, known[1:]):
        if a > b:
            warnings.append(f"{name_a} מאוחר מ{name_b}")
    return warnings
