import os
from pathlib import Path

from google import genai


def load_local_env(env_path: Path) -> None:
    if not env_path.exists():
        return

    for raw_line in env_path.read_text().splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue

        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("'\""))


load_local_env(Path(__file__).with_name(".env"))

api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    raise ValueError("GEMINI_API_KEY no esta definido ni en el entorno ni en affordances/.env")

client = genai.Client(api_key=api_key)

# Para primeras pruebas usar "gemini-3.1-flash-lite-preview"
# Modelo que puede ser definitivo: "gemini-2.5-flash-preview"
response = client.models.generate_content(
    model="gemini-2.5-flash", contents="Explain how AI works in a few words"
)

print(response.text)

# # Ver lista de modelos
# for m in client.models.list():
#     print(m.name, m.supported_actions)
