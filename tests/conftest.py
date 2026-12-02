
import pytest
from dotenv import load_dotenv
from pathlib import Path
import logging

logger = logging.getLogger(__name__)

ROOT_DIR = Path.cwd()
dotenv_path = ROOT_DIR / ".env"
if not dotenv_path.exists():
    raise FileNotFoundError(f"Could not find .env file at {dotenv_path}")
load_dotenv(dotenv_path=dotenv_path, override=True)


@pytest.fixture(scope="session")
def anyio_backend() -> str:
    return "asyncio"


def pytest_configure(config: pytest.Config) -> None:
    logger.info(f"Loaded environment variables from {dotenv_path}")

    # Safe diagnostics: never print the actual token.
    print(f"\n.env path: {dotenv_path}")

    # Hide DEBUG/INFO logs from third-party libraries.
    logging.getLogger("databricks").setLevel(logging.WARNING)
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    logging.getLogger("mlflow").setLevel(logging.WARNING)
    logging.getLogger("openai").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
