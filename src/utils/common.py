import os


def validate_required_environment_variables(*names: str) -> None:
    missing = [name for name in names if not os.getenv(name)]

    if missing:
        raise ValueError(
            "Missing required environment variables: " + ", ".join(missing)
        )

    return


def get_required_environment_variable(name: str) -> str:
    value = os.getenv(name)
    if value is None:
        raise ValueError(f"Missing required environment variable: {name}")
    return value
