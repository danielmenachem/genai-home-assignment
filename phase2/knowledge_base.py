"""Load the HMO services knowledge base from the phase2_data HTML files."""
import logging
from dataclasses import dataclass
from pathlib import Path

from bs4 import BeautifulSoup, Tag


logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).resolve().parents[1] / "phase2_data"

HMOS = ("מכבי", "מאוחדת", "כללית")
TIERS = ("זהב", "כסף", "ארד")


@dataclass(frozen=True)
class ServiceRow:
    """One service from a category table, with benefits per HMO and tier."""

    service: str
    benefits: dict[str, dict[str, str]]  # {hmo: {tier: benefit}}


@dataclass(frozen=True)
class Contact:
    """How to reach one HMO for one category."""

    phone: str
    url: str


@dataclass(frozen=True)
class Category:
    """One knowledge-base category: its services and contacts per HMO."""

    name: str
    services: list[ServiceRow]
    contacts: dict[str, Contact]  # {hmo: Contact}


def parse_tiers(cell: Tag) -> dict[str, str]:
    """Split one HMO cell into {tier: benefit}."""

    tiers = {}

    for label in cell.find_all("strong"):
        tier = label.get_text(strip=True).rstrip(":")
        benefit = label.next_sibling.strip()
        tiers[tier] = benefit

    return tiers


def parse_contacts(soup: BeautifulSoup) -> dict[str, Contact]:
    """Extract each HMO's booking phone and info URL for this category."""

    headings = soup.find_all("h3")
    if len(headings) < 2:
        raise ValueError("Expected phone and details sections (two h3 headings)")
    phones_heading, details_heading = headings[0], headings[1]

    # First list: "מכבי: 3555* או 1-700-50-53-53 שלוחה 10"
    phones = {}
    for li in phones_heading.find_next("ul").find_all("li"):
        hmo, phone = li.get_text(strip=True).split(":", 1)
        phones[hmo.strip()] = phone.strip()

    # Second list: HMO name, general phone, and a link to the HMO's page
    urls = {}
    for li in details_heading.find_next("ul").find_all("li"):
        hmo = li.get_text(strip=True).split(":", 1)[0].strip()
        urls[hmo] = li.find("a")["href"]

    return {
        hmo: Contact(phone=phones[hmo], url=urls[hmo])
        for hmo in phones
    }


def parse_file(path: Path) -> Category:
    """Parse one knowledge-base HTML file into a Category.

    Args:
        path: Path to an HTML file from phase2_data.

    Returns:
        The category with one ServiceRow per service in the file's table.
    """

    soup = BeautifulSoup(path.read_text(encoding="utf-8"), "html.parser")

    heading = soup.find("h2")
    if heading is None:
        raise ValueError(f"No category heading found in {path.name}")
    category = heading.get_text(strip=True)

    table = soup.find("table")
    if table is None:
        raise ValueError(f"No service table found in {path.name}")

    rows = table.find_all("tr")

    header_cells = rows[0].find_all("th")
    hmos = [th.get_text(strip=True) for th in header_cells[1:]]

    services = []
    for row in rows[1:]:
        cells = row.find_all("td")
        service = cells[0].get_text(strip=True)
        benefits = {
            hmo: parse_tiers(cell)
            for hmo, cell in zip(hmos, cells[1:])
        }
        services.append(ServiceRow(service, benefits))

    contacts = parse_contacts(soup)
    return Category(name=category, services=services, contacts=contacts)


def load_knowledge_base(data_dir: Path = DATA_DIR) -> list[Category]:
    """Load all HTML files in data_dir as categories."""

    paths = sorted(data_dir.glob("*.html"))
    if not paths:
        raise FileNotFoundError(f"No HTML files found in {data_dir}")

    categories = []
    for path in paths:
        category = parse_file(path)
        logger.debug(
            "Parsed %d services from %s", len(category.services), path.name
        )
        categories.append(category)

    logger.info("Loaded %d categories from %d files", len(categories), len(paths))
    return categories


def format_context(
    categories: list[Category],
    hmos: list[str],
    tiers: list[str],
    category_names: list[str] | None = None,
) -> str:
    """Render the selected part of the knowledge base as text for the LLM.

    The three question scopes are different arguments to this function:
    a direct question passes one HMO and one tier, a tier comparison passes
    one HMO and several tiers, and an HMO comparison passes several HMOs.

    Args:
        categories: The loaded knowledge base.
        hmos: HMOs to include.
        tiers: Membership tiers to include.
        category_names: Categories to include. None includes all of them.

    Returns:
        Markdown text with one section per HMO. Each service is one line with
        its category, benefits and contact details, so no category heading
        can make the model skip related services in other categories.

    Raises:
        ValueError: If an HMO, tier, or category name is unknown.
    """

    unknown_hmos = set(hmos) - set(HMOS)
    unknown_tiers = set(tiers) - set(TIERS)
    if unknown_hmos or unknown_tiers:
        raise ValueError(f"Unknown HMOs {unknown_hmos} or tiers {unknown_tiers}")

    if category_names is not None:
        known_names = {category.name for category in categories}
        unknown_names = set(category_names) - known_names
        if unknown_names:
            raise ValueError(f"Unknown categories: {unknown_names}")
        categories = [c for c in categories if c.name in category_names]

    if not categories:
        return ""

    lines = []
    for hmo in hmos:
        lines.append(f"### {hmo}")
        for category in categories:
            contact = category.contacts[hmo]
            for row in category.services:
                benefits = "; ".join(
                    f"{tier}: {row.benefits[hmo][tier]}" for tier in tiers
                )
                lines.append(
                    f"- {row.service} [{category.name}] | {benefits} | "
                    f"טלפון: {contact.phone} | {contact.url}"
                )
        lines.append("")

    return "\n".join(lines).strip()


if __name__ == "__main__":
    logging.basicConfig(level=logging.DEBUG)

    categories = load_knowledge_base()
    print(f"Loaded {len(categories)} categories")

    for category in categories:
        print(category.name)
        for row in category.services:
            print(f"  {row.service}")

    print()
    print(format_context(categories, ["מכבי"], ["כסף"], ["מרפאות שיניים"]))