"""Ferramenta de clima atual via OpenWeather (precisa de OPENWEATHER_API_KEY)."""
from __future__ import annotations

import os
import urllib.parse

from ._http import ToolError, request_json

_ENDPOINT = "https://api.openweathermap.org/data/2.5/weather"


def openweather(city: str, units: str = "metric", *, api_key: str | None = None) -> str:
    """Retorna o clima ATUAL de uma cidade (temperatura, condição, umidade, vento).

    city: nome da cidade (ex.: "Recife,BR").
    units: "metric" (°C) ou "imperial" (°F).
    """
    key = api_key or os.environ.get("OPENWEATHER_API_KEY")
    if not key:
        raise RuntimeError("Defina OPENWEATHER_API_KEY (ou passe api_key=) para usar o clima.")
    params = urllib.parse.urlencode({"q": city, "appid": key, "units": units, "lang": "pt"})
    try:
        data = request_json(f"{_ENDPOINT}?{params}")
    except ToolError as e:
        return f"Erro ao consultar o clima: {e}"
    if str(data.get("cod")) != "200":
        return f"Erro: {data.get('message', 'cidade não encontrada')}"
    main = data.get("main", {})
    cond = (data.get("weather") or [{}])[0].get("description", "")
    grau = "°C" if units == "metric" else "°F"
    vento = data.get("wind", {}).get("speed")
    return (
        f"{data.get('name', city)}: {main.get('temp')}{grau}, {cond}, "
        f"umidade {main.get('humidity')}%, vento {vento}"
    )
