from pathlib import Path

import pytest

from ffa.config import Settings
from ffa.data.feeds_config import ConfigError, NewsConfig, load_news_config


def write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "news.yaml"
    path.write_text(text)
    return path


def test_a_valid_file_loads(tmp_path: Path) -> None:
    config = load_news_config(
        write(
            tmp_path,
            """
sources:
  nflverse_injuries: false
feeds:
  - name: ESPN NFL
    url: https://www.espn.com/espn/rss/nfl/news
  - name: Arrowhead Pride
    url: https://www.arrowheadpride.com/rss/index.xml
    kind: team
    team: KC
  - name: Old feed
    url: http://example.test/feed
    enabled: false
""",
        )
    )
    assert config.sources.sleeper_injuries is True  # default
    assert config.sources.nflverse_injuries is False
    assert [f.name for f in config.feeds] == ["ESPN NFL", "Arrowhead Pride", "Old feed"]
    assert [f.name for f in config.enabled_feeds] == ["ESPN NFL", "Arrowhead Pride"]
    assert config.feeds[0].kind == "national" and config.feeds[0].team_code is None
    assert config.feeds[1].team_code == "KC"


def test_team_spellings_are_normalized(tmp_path: Path) -> None:
    config = load_news_config(
        write(tmp_path, "feeds:\n  - {name: A, url: 'https://a.test/f', kind: beat, team: LA}\n")
    )
    assert config.feeds[0].team_code == "LAR"


def test_an_empty_file_means_defaults(tmp_path: Path) -> None:
    config = load_news_config(write(tmp_path, ""))
    assert config == NewsConfig()
    assert config.sources.sleeper_injuries and config.sources.nflverse_injuries
    assert config.feeds == []


@pytest.mark.parametrize(
    ("yaml_text", "message"),
    [
        ("feeds:\n  - {name: A, url: 'https://a.test/f', typo: 1}\n", "typo"),
        ("sources:\n  nfl_verse: true\n", "nfl_verse"),
        ("feeds:\n  - {name: A, url: 'ftp://a.test/f'}\n", "http"),
        ("feeds:\n  - {name: A, url: 'file:///etc/passwd'}\n", "http"),
        ("feeds:\n  - {name: A, url: 'https://a.test/f', team: ZZZ}\n", "not an NFL team"),
        ("feeds:\n  - {name: A, url: 'https://a.test/f', kind: team}\n", "needs a team"),
        ("feeds:\n  - {name: A, url: 'https://a.test/f', kind: beat}\n", "needs a team"),
        ("feeds:\n  - {name: A, url: 'https://a.test/f', kind: blog}\n", "kind"),
        ("feeds:\n  - {name: '', url: 'https://a.test/f'}\n", "name"),
        (
            "feeds:\n  - {name: A, url: 'https://a.test/1'}\n  - {name: A, url: 'https://a.test/2'}\n",
            "must be unique",
        ),
        ("- just\n- a list\n", "mapping"),
        ("feeds: [unclosed\n", "not valid YAML"),
    ],
)
def test_mistakes_are_errors_that_name_the_problem(
    tmp_path: Path, yaml_text: str, message: str
) -> None:
    path = write(tmp_path, yaml_text)
    with pytest.raises(ConfigError, match=message) as caught:
        load_news_config(path)
    assert str(path) in str(caught.value)


def test_a_missing_file_is_a_config_error(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="cannot read"):
        load_news_config(tmp_path / "nope.yaml")


def test_the_shipped_config_is_valid_and_sensible() -> None:
    path = Settings(_env_file=None).news_feeds_file  # type: ignore[call-arg]
    assert path.name == "news_feeds.yaml" and path.exists(), path
    config = load_news_config(path)
    assert config.enabled_feeds, "the shipped config should have feeds switched on"
    assert all(f.url.startswith("https://") for f in config.feeds)
    for feed in config.feeds:
        assert (feed.team_code is not None) == (feed.kind != "national"), feed.name


def test_the_news_feeds_file_setting_can_be_overridden(tmp_path: Path) -> None:
    mine = tmp_path / "mine.yaml"
    assert Settings(_env_file=None, news_feeds_file=mine).news_feeds_file == mine  # type: ignore[call-arg]
