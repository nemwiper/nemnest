"""The notes of the versions: the file, what is shown after an update, the release text."""
from nemnest import __version__, changelog, gui

SAMPLE = """# Title

## 1.2.0 (unreleased)

- **New.** Thing.

## 1.1.0 (2026-01-02)

- Older.

## 1.0.0

- First.
"""


def test_sections():
    parts = changelog.sections(SAMPLE)
    assert [(s["version"], s["date"]) for s in parts] == [("1.2.0", "unreleased"), ("1.1.0", "2026-01-02"),
                                                         ("1.0.0", "")]
    assert changelog.notes("v1.1.0", SAMPLE) == "- Older."
    assert changelog.notes("3.0.0", SAMPLE) is None


def test_since():
    def versions(old, new):
        return [s["version"] for s in changelog.since(old, new, SAMPLE)]
    assert versions("1.0.0", "1.2.0") == ["1.2.0", "1.1.0"]     # every version that was skipped
    assert versions("1.1.0", "1.1.0") == []
    assert versions("1.2.0", "1.1.0") == []                     # a downgrade shows nothing
    assert versions(None, "1.1.0") == ["1.1.0"]                 # unknown past: this version only
    assert [s["version"] for s in changelog.upto("1.1.0", SAMPLE)] == ["1.1.0", "1.0.0"]


def test_this_version_has_notes():
    """The release workflow takes the release text from here, and stops without it."""
    current = [s for s in changelog.sections() if s["version"] == __version__]
    assert len(current) == 1 and current[0]["notes"]
    assert "unreleased" not in current[0]["date"], "give the section its date before releasing"
    assert changelog.main([f"v{__version__}"]) == 0


def test_news_after_an_update():
    def shown(config, existing=True):
        return [s["version"] for s in gui.news_to_show(config, existing, "0.3.1")]
    assert shown({"last_version": "0.2.4"}) == ["0.3.1", "0.3.0"]
    assert shown({"last_version": "0.3.1"}) == []
    assert shown({"last_version": "0.2.4", "show_whats_new": False}) == []
    assert shown({}, existing=True) == ["0.3.1"]        # used nemnest before it kept track
    assert shown({}, existing=False) == []              # first install: nothing was "new"
