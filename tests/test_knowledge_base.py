"""Tests for loading and formatting the phase 2 knowledge base."""
import pytest

from phase2.knowledge_base import (
    HMOS,
    TIERS,
    Category,
    format_context,
    load_knowledge_base,
    parse_file,
)

DENTAL = "מרפאות שיניים"
ALTERNATIVE = "רפואה משלימה (רפואה אלטרנטיבית)"


@pytest.fixture(scope="module")
def knowledge_base() -> list[Category]:
    return load_knowledge_base()


def find_category(knowledge_base: list[Category], name: str) -> Category:
    return next(category for category in knowledge_base if category.name == name)


# --- Loading -----------------------------------------------------------------


def test_loads_six_categories_with_six_services_each(knowledge_base):
    assert len(knowledge_base) == 6
    assert all(len(category.services) == 6 for category in knowledge_base)


def test_every_service_has_a_benefit_for_every_hmo_and_tier(knowledge_base):
    for category in knowledge_base:
        for row in category.services:
            assert set(row.benefits) == set(HMOS), row.service
            for hmo in HMOS:
                assert set(row.benefits[hmo]) == set(TIERS), (row.service, hmo)
                assert all(row.benefits[hmo].values()), (row.service, hmo)


def test_reads_specific_benefit(knowledge_base):
    acupuncture = find_category(knowledge_base, ALTERNATIVE).services[0]

    assert acupuncture.service == "דיקור סיני (אקופונקטורה)"
    assert acupuncture.benefits["מאוחדת"]["ארד"] == "35% הנחה, עד 6 טיפולים בשנה"


def test_reads_category_specific_contact(knowledge_base):
    contact = find_category(knowledge_base, DENTAL).contacts["מכבי"]

    assert contact.phone == "3555* או 1-700-50-53-53 שלוחה 1"
    assert contact.url == "https://www.maccabi4u.co.il/dental-services"


def test_every_category_has_contacts_for_every_hmo(knowledge_base):
    for category in knowledge_base:
        assert set(category.contacts) == set(HMOS), category.name


def test_ignores_stray_citations_footer(knowledge_base):
    context = format_context(knowledge_base, list(HMOS), list(TIERS))

    assert "Citations" not in context
    assert "ppl-ai-file-upload" not in context


def test_empty_directory_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_knowledge_base(tmp_path)


def test_file_without_table_raises(tmp_path):
    path = tmp_path / "broken.html"
    path.write_text("<h2>קטגוריה</h2><p>אין טבלה</p>", encoding="utf-8")

    with pytest.raises(ValueError, match="table"):
        parse_file(path)


# --- Formatting context ------------------------------------------------------


def test_direct_question_includes_only_user_hmo_and_tier(knowledge_base):
    context = format_context(knowledge_base, ["מכבי"], ["כסף"], [DENTAL])

    assert f"סתימות [{DENTAL}] | כסף: 50% הנחה" in context
    assert "שלוחה 1" in context
    assert "זהב:" not in context
    assert "ארד:" not in context
    assert "### מאוחדת" not in context
    assert "### כללית" not in context


def test_tier_comparison_includes_all_tiers_of_one_hmo(knowledge_base):
    context = format_context(knowledge_base, ["מכבי"], list(TIERS), [DENTAL])

    assert (
        f"סתימות [{DENTAL}] | זהב: 80% הנחה, חומרים מתקדמים; כסף: 50% הנחה; ארד: 20% הנחה"
        in context
    )
    assert "### מאוחדת" not in context


def test_hmo_comparison_includes_all_hmos_for_one_tier(knowledge_base):
    context = format_context(knowledge_base, list(HMOS), ["זהב"], [DENTAL])

    for hmo in HMOS:
        assert f"### {hmo}" in context
    assert "כסף:" not in context


def test_category_filter_excludes_other_categories(knowledge_base):
    context = format_context(knowledge_base, ["מכבי"], ["כסף"], [DENTAL])

    assert f"[{DENTAL}]" in context
    assert f"[{ALTERNATIVE}]" not in context


def test_no_category_filter_includes_all_categories(knowledge_base):
    context = format_context(knowledge_base, ["מכבי"], ["כסף"])

    for category in knowledge_base:
        assert f"[{category.name}]" in context


def test_empty_category_list_includes_no_categories(knowledge_base):
    assert format_context(knowledge_base, ["מכבי"], ["כסף"], []) == ""


@pytest.mark.parametrize(
    ("hmos", "tiers", "category_names"),
    [
        (["לאומית"], ["כסף"], None),
        (["מכבי"], ["פלטינה"], None),
        (["מכבי"], ["כסף"], ["פיזיותרפיה"]),
    ],
)
def test_unknown_values_raise(knowledge_base, hmos, tiers, category_names):
    with pytest.raises(ValueError):
        format_context(knowledge_base, hmos, tiers, category_names)
