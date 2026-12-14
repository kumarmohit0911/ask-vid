from config.settings import settings


def is_api_key_configured() -> bool:
    return bool(settings.google_api_key.strip())
