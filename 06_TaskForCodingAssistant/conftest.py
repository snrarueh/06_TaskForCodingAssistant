collect_ignore_glob = [".agent/*", "venv/*", "apt-tests/*", "apt_tests/*"]

from hypothesis import settings
settings.register_profile("ci", deadline=None)
settings.load_profile("ci")
