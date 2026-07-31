from pathlib import Path


TEMPLATE_DIR = Path("web/templates")
APPLE_UI_PATH = Path("web/static/apple-ui.css")
TEMPLATE_NAMES = {
    "index.html",
    "knowledge_management.html",
    "memory_management.html",
    "operations_console.html",
    "technician.html",
    "technician_schedule.html",
    "user_behavior_analysis.html",
}


def test_all_visible_templates_load_shared_apple_ui_last():
    for name in TEMPLATE_NAMES:
        template = (TEMPLATE_DIR / name).read_text(encoding="utf-8")

        assert template.count('href="/static/apple-ui.css"') == 1
        assert template.index("</style>") < template.index(
            'href="/static/apple-ui.css"'
        )


def test_apple_ui_covers_focus_reduced_motion_and_narrow_layouts():
    stylesheet = APPLE_UI_PATH.read_text(encoding="utf-8")

    assert ":focus-visible" in stylesheet
    assert "@media (prefers-reduced-motion: reduce)" in stylesheet
    assert "@media (max-width: 620px)" in stylesheet
    assert "--apple-blue: #0071e3" in stylesheet


def test_mobile_home_does_not_focus_composer_on_initial_load():
    template = (TEMPLATE_DIR / "index.html").read_text(encoding="utf-8")

    assert "window.matchMedia('(min-width: 921px)').matches" in template
    assert "userInput.focus({preventScroll: true})" in template


def test_visible_templates_end_at_one_html_closing_tag():
    for name in TEMPLATE_NAMES:
        template = (TEMPLATE_DIR / name).read_text(encoding="utf-8")

        assert template.count("</html>") == 1
        assert template.rstrip().endswith("</html>")


def test_user_behavior_page_uses_same_origin_api_paths():
    template = (TEMPLATE_DIR / "user_behavior_analysis.html").read_text(
        encoding="utf-8"
    )

    assert "http://127.0.0.1:8000/api/user-behavior" not in template
    assert "const apiUrl = '/api/user-behavior/analysis'" in template
    assert "fetch('/api/user-behavior/send-reminder'" in template


def test_user_behavior_analysis_copy_is_readable_on_light_surface():
    stylesheet = APPLE_UI_PATH.read_text(encoding="utf-8")

    assert ".analysis-card > p" in stylesheet
    assert "color: var(--apple-secondary) !important;" in stylesheet
