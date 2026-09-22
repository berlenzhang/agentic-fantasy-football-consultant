"""Turn a :class:`~ffa.email.content.Digest` into the HTML and text an email carries.

One Jinja environment, loaded once, for both templates. Autoescaping is decided by filename:
anything ending ``html.jinja`` is escaped (the digest and its per-item partial), the ``.txt``
templates are not. Content itself never HTML-escapes anything by hand — that's the
environment's job, so a headline or detail with a stray ``&`` or ``<`` in it (a beat writer's
prose, a player nickname) can't break the page.
"""

from pathlib import Path

import jinja2

from ffa.email.content import Digest, headline, status_line, subject_line

TEMPLATES_DIR = Path(__file__).parent / "templates"

_ENV = jinja2.Environment(
    loader=jinja2.FileSystemLoader(TEMPLATES_DIR),
    autoescape=jinja2.select_autoescape(["html.jinja"]),
    trim_blocks=True,
    lstrip_blocks=True,
    # Jinja strips one trailing newline per template by default, including each included
    # partial — which silently glues item blocks together in the text template. Keep it.
    keep_trailing_newline=True,
)


def render_digest(digest: Digest) -> tuple[str, str]:
    """Render ``digest`` to ``(html, text)``. Both templates get the same context."""
    context = {
        "digest": digest,
        "headline": headline(digest),
        "subject": subject_line(digest),
        "status_line": status_line,
    }
    html = _ENV.get_template("digest.html.jinja").render(context)
    text = _ENV.get_template("digest.txt.jinja").render(context)
    return html, text
