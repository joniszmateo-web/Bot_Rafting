from dotenv import load_dotenv
from google import genai

load_dotenv()  # carga GEMINI_API_KEY desde el archivo .env

client = genai.Client()  # usa la key automáticamente

respuesta = client.models.generate_content(
    model="gemini-3.5-flash",
    contents="Sos el asistente de una empresa de rafting en Hua Hum, San Martín de los Andes. Presentate en dos oraciones.",
)

print(respuesta.text)