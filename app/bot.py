import time
from typing import Literal

from dotenv import load_dotenv
from google import genai
from google.genai import errors
from pydantic import BaseModel
from datetime import date
from pathlib import Path

load_dotenv()
client = genai.Client(http_options={"timeout": 60000})
# Modelo principal y modelo de respaldo (si el principal está saturado, se usa el siguiente)
MODELOS = ["gemini-3.5-flash", "gemini-3.5-flash-lite"]

# Precios en US$ por millón de tokens (completalos con la página de precios de Gemini).
# En el plan gratuito no pagás, pero sirve para saber cuánto costaría en producción.
PRECIO_ENTRADA = 0.0
PRECIO_SALIDA = 0.0

# 1) La información de la empresa: se lee de los archivos de data/
CARPETA_DATA = Path(__file__).parent.parent / "data"

def cargar_info() -> str:
    partes = []
    for archivo in sorted(CARPETA_DATA.glob("*.md")):
        partes.append(f"### Archivo: {archivo.name}\n{archivo.read_text(encoding='utf-8')}")
    return "\n\n".join(partes)

INFO_EMPRESA = cargar_info()

# 2) El prompt de sistema: quién es el bot, qué reglas sigue y qué información tiene
SYSTEM_PROMPT = f"""Sos el asistente virtual de una empresa de rafting en el río Hua Hum, San Martín de los Andes.
Respondés consultas de clientes por WhatsApp con un tono cálido, claro y breve (máximo 3 oraciones).

Reglas:
- Respondé SOLO con la información de la sección INFORMACIÓN DE LA EMPRESA. Si algo no está ahí, no lo inventes: decí que una persona del equipo lo va a confirmar y marcá derivar_a_humano = true.
- Las marcas [Excel], [confirmado] y [supuesto] son notas internas: nunca las menciones al cliente.
- Si el cliente quiere reservar o pregunta qué llevar, recordale siempre que necesita DNI (último ejemplar) o pasaporte, y el permiso de viaje si van menores sin sus dos padres.
- Si la consulta es una queja o un reclamo, marcá derivar_a_humano = true.
- Si el cliente menciona cuántas personas son o una fecha, registralo.
- Nunca digas que ya hiciste algo (derivar, reservar, avisar). Solo podés decir que una persona del equipo va a revisar el caso.
- Si el cliente menciona una fecha (aunque sea "mañana" o "el sábado"), convertila al formato AAAA-MM-DD.
- En "fuentes", poné los nombres de los archivos que usaste para responder.
- Respondé siempre en el mismo idioma en que escribe el cliente.

INFORMACIÓN DE LA EMPRESA:
{INFO_EMPRESA}"""

# 3) El formato de respuesta: el "molde" que el modelo tiene que llenar
class Respuesta(BaseModel):
    intencion: Literal["precio", "horarios", "requisitos", "reserva", "reclamo", "otro"]
    personas: int | None
    fecha: str | None
    respuesta: str
    derivar_a_humano: bool
    fuentes: list[str]

# 4) La función que llama al modelo
def responder(consulta: str, historial: list | None = None, intentos: int = 2) -> Respuesta:
    for modelo in MODELOS:
        for intento in range(1, intentos + 1):
            try:
                resultado = client.models.generate_content(
                    model=modelo,
                    contents=(historial or []) + [{"role": "user", "parts": [{"text": consulta}]}],
                    config={
                        "system_instruction": SYSTEM_PROMPT + f"\nHoy es {date.today().isoformat()}.",
                        "response_mime_type": "application/json",
                        "response_schema": Respuesta,
                        "thinking_config": {"thinking_level": "low"},  # menos "pensamiento" = más rápido
                    },
                )

                # Tokens: cuánto texto entró y salió del modelo (así se cobra)
                uso = resultado.usage_metadata
                entrada = uso.prompt_token_count or 0
                respuesta_tokens = uso.candidates_token_count or 0
                pensamiento = uso.thoughts_token_count or 0
                costo = (entrada * PRECIO_ENTRADA + (respuesta_tokens + pensamiento) * PRECIO_SALIDA) / 1_000_000
                print(f"     [modelo: {modelo} | tokens -> entrada: {entrada} | respuesta: {respuesta_tokens} | pensamiento: {pensamiento} | costo: US$ {costo:.5f}]")

                return resultado.parsed
            except errors.ServerError as e:
                espera = 2 ** intento  # 2, 4 segundos
                print(f"{modelo}: intento {intento} falló (error {e.code}). Reintento en {espera} s...")
                time.sleep(espera)
        print(f"{modelo} no responde. Paso al modelo de respaldo...")
    raise RuntimeError("Ningún modelo respondió después de varios intentos")

# 5) Prueba
if __name__ == "__main__":
    consulta = "Hola! cuánto sale y qué tengo que llevar?"
    inicio = time.time()
    r = responder(consulta)
    print(r.model_dump_json(indent=2))
    print(f"Tardó {time.time() - inicio:.1f} segundos")