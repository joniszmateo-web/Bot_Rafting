import time
from typing import Literal

from dotenv import load_dotenv
from google import genai
from google.genai import errors
from pydantic import BaseModel
from datetime import date
load_dotenv()
client = genai.Client(http_options={"timeout": 60000})
MODELO = "gemini-3.5-flash"  # cambiá acá para probar otro modelo

# Precios en US$ por millón de tokens (completalos con la página de precios de Gemini).
# En el plan gratuito no pagás, pero sirve para saber cuánto costaría en producción.
PRECIO_ENTRADA = 0.0
PRECIO_SALIDA = 0.0

# 1) El prompt de sistema: quién es el bot y qué reglas sigue
SYSTEM_PROMPT = """Sos el asistente virtual de una empresa de rafting en Hua Hum, San Martín de los Andes.
Respondés consultas de clientes por WhatsApp con un tono cálido, claro y breve (máximo 3 oraciones).
Reglas:
- No inventes precios, horarios ni disponibilidad. Si te los preguntan, decí que lo confirma un guía.
- Si la consulta es una queja, un reclamo o algo que no sabés responder, marcá derivar_a_humano = true.
- Si el cliente menciona cuántas personas son o una fecha, registralo.
- Nunca digas que ya hiciste algo (derivar, reservar, avisar). Solo podés decir que una persona del equipo va a revisar el caso.
- Si el cliente menciona una fecha (aunque sea "mañana" o "el sábado"), convertila al formato AAAA-MM-DD.
- Respondé siempre en el mismo idioma en que escribe el cliente."""

# 2) El formato de respuesta: el "molde" que el modelo tiene que llenar
class Respuesta(BaseModel):
    intencion: Literal["precio", "horarios", "requisitos", "reserva", "reclamo", "otro"]
    personas: int | None
    fecha: str | None
    respuesta: str
    derivar_a_humano: bool

# 3) La función que llama al modelo
def responder(consulta: str, historial: list | None = None, intentos: int = 3) -> Respuesta:
    for intento in range(1, intentos + 1):
        try:
            resultado = client.models.generate_content(
                model=MODELO,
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
            print(f"     [tokens -> entrada: {entrada} | respuesta: {respuesta_tokens} | pensamiento: {pensamiento} | costo: US$ {costo:.5f}]")

            return resultado.parsed
        except errors.ServerError as e:
            espera = 2 ** intento  # 2, 4, 8 segundos
            print(f"Intento {intento} falló (error {e.code}). Reintento en {espera} s...")
            time.sleep(espera)
    raise RuntimeError("Gemini no respondió después de varios intentos")

# 4) Prueba
if __name__ == "__main__":
    consulta = "Hi! Do you have rafting tomorrow morning?"
    inicio = time.time()
    r = responder(consulta)
    print(r.model_dump_json(indent=2))
    print(f"Tardó {time.time() - inicio:.1f} segundos")