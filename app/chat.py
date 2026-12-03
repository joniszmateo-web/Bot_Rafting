from bot import responder

historial = []
print("Bot de rafting (escribí 'salir' para terminar)\n")

while True:
    mensaje = input("Vos: ")
    if mensaje.lower() == "salir":
        break
    if not mensaje.strip():  # ignora mensajes vacíos
        continue

    r = responder(mensaje, historial)

    print(f"Bot: {r.respuesta}")
    print(f"     [intención: {r.intencion} | personas: {r.personas} | fecha: {r.fecha} | derivar: {r.derivar_a_humano} | fuentes: {r.fuentes}]\n")

    # Guardamos el intercambio para que el bot lo recuerde
    historial.append({"role": "user", "parts": [{"text": mensaje}]})
    historial.append({"role": "model", "parts": [{"text": r.respuesta}]})