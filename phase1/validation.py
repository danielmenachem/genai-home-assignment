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


def is_valid_diagnoses(value: str) -> bool:
    if value == "":
        return True
    groups = value.replace(",", " ").split()
    return len(groups) <= 2 and all(g.isdigit() and len(g) <= 4 for g in groups)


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


def check_completeness(extracted) -> tuple[int, list[str]]:
    required = {
        "lastName": extracted.lastName,
        "firstName": extracted.firstName,
        "idNumber": extracted.idNumber,
        "gender": extracted.gender,
        "dateOfBirth": extracted.dateOfBirth.day + extracted.dateOfBirth.month + extracted.dateOfBirth.year,
        "address.street": extracted.address.street,
        "address.houseNumber": extracted.address.houseNumber,
        "address.city": extracted.address.city,
        "address.postalCode": extracted.address.postalCode,
        "mobilePhone": extracted.mobilePhone,
        "dateOfInjury": extracted.dateOfInjury.day + extracted.dateOfInjury.month + extracted.dateOfInjury.year,
        "accidentDescription": extracted.accidentDescription,
        "injuredBodyPart": extracted.injuredBodyPart,
        "signature": extracted.signature,
        "formFillingDate": extracted.formFillingDate.day + extracted.formFillingDate.month + extracted.formFillingDate.year,
    }
    missing = [name for name, value in required.items() if value == ""]
    percent = round(100 * (1 - len(missing) / len(required)))
    return percent, missing


DATE_FIELDS = {
    "dateOfBirth": "תאריך לידה",
    "dateOfInjury": "תאריך הפגיעה",
    "formFillingDate": "תאריך מילוי הטופס",
    "formReceiptDateAtClinic": "תאריך קבלת הטופס בקופה",
}


def check_dates(extracted) -> list[str]:
    issues = []
    today = date.today()
    for field, name in DATE_FIELDS.items():
        parts = getattr(extracted, field)
        if not (parts.day or parts.month or parts.year):
            continue
        d = to_date(parts)
        if d is None:
            issues.append(f"{name} אינו תאריך תקין")
        elif d > today:
            issues.append(f"{name} בעתיד")

    birth = to_date(extracted.dateOfBirth)
    if birth:
        age = today.year - birth.year - ((today.month, today.day) < (birth.month, birth.day))
        if not 0 <= age <= 120:
            issues.append("הגיל מחוץ לטווח 0–120")
    return issues


def check_accuracy(extracted) -> list[str]:
    issues = []
    if extracted.idNumber and not is_valid_id(extracted.idNumber):
        issues.append("מספר זהות לא תקין (אורך או ספרת ביקורת)")
    if not is_valid_mobile(extracted.mobilePhone):
        issues.append("טלפון נייד לא תקין (קידומת או אורך)")
    if not is_valid_landline(extracted.landlinePhone):
        issues.append("טלפון קווי לא תקין (קידומת או אורך)")
    if not is_valid_time(extracted.timeOfInjury):
        issues.append("שעת הפגיעה לא בפורמט HH:MM")
    if not is_valid_diagnoses(extracted.medicalInstitutionFields.medicalDiagnoses):
        issues.append("אבחנות רפואיות לא בפורמט תקין (עד 2 קודים של עד 4 ספרות)")
    issues += check_dates(extracted)
    issues += check_date_order(extracted)
    return issues




def validate_form(extracted) -> dict:
    completeness, missing = check_completeness(extracted)
    return {
        "completeness": completeness,
        "missing_fields": missing,
        "issues": check_accuracy(extracted),
    }
