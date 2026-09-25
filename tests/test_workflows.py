"""Every GitHub Actions workflow passes every setting through, so a repository secret (like
UNTOUCHABLE_PLAYERS) is never silently ignored on the scheduled runs."""

from pathlib import Path

import pytest
import yaml

from ffa.config import Settings

WORKFLOWS = Path(__file__).parent.parent / ".github" / "workflows"
# Repo-relative paths the checkout already has right, DATA_DIR set to the state branch's
# checkout, and polls deliberately not pinging Healthchecks.io.
NOT_SECRETS = {"CACHE_DIR", "NEWS_FEEDS_FILE", "PROJECTIONS_DIR", "PREFERENCES_FILE"}
EXCEPTIONS = {"poll.yml": {"HEALTHCHECK_URL"}}


@pytest.mark.parametrize("name", ["daily.yml", "daily-backup.yml", "poll.yml"])
def test_every_setting_reaches_the_run(name: str) -> None:
    workflow = yaml.safe_load((WORKFLOWS / name).read_text())
    env: set[str] = set()
    for job in workflow["jobs"].values():
        for step in job["steps"]:
            env |= set(step.get("env") or {})
    wanted = {field.upper() for field in Settings.model_fields} - NOT_SECRETS
    assert sorted(wanted - env - EXCEPTIONS.get(name, set())) == []
