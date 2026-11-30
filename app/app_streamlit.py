"""
app_streamlit.py - Vista de chat para publicar el Tutor SIC en Streamlit Community Cloud (gratis).

Es la misma idea de web/ + servidor_web.py, pero hecha con Streamlit:
el agente BAF (agente.py) corre en segundo plano con su servidor WebSocket, y esta página
le envía cada pregunta y muestra la respuesta tipo mensajería (estudiante a la derecha, tutor a la izquierda).

Ejecución local:  streamlit run app_streamlit.py
"""
import json
import os
import socket
import time

import streamlit as st

st.set_page_config(page_title="Tutor SIC", page_icon="🤖", layout="centered")

#Las claves se guardan en los Secrets de Streamlit Cloud; se pasan al entorno antes de cargar el agente
try:
    for nombre, valor in st.secrets.items():
        if isinstance(valor, (str, int, float)):
            os.environ.setdefault(nombre, str(valor))
except Exception:
    pass   #Sin archivo de secretos (ejecución local con variables de entorno)

PUERTO_AGENTE = 8765
SUGERENCIAS = ["temas", "¿Qué es un agente inteligente?", "¿Cómo funciona un algoritmo genético?",
               "Diferencia entre búsqueda informada y no informada", "¿Qué es un sistema experto?"]

#Estilo tipo mensajería: burbujas del estudiante a la derecha (verde) y del tutor a la izquierda
st.markdown("""
<style>
[data-testid="stChatMessage"] { border-radius: 14px; padding: 0.6rem 0.9rem; max-width: 85%; }
[data-testid="stChatMessage"]:has([aria-label="Chat message from user"]) {
    flex-direction: row-reverse; margin-left: auto; background: #d9fdd3; text-align: left; }
[data-testid="stChatMessage"]:has([aria-label="Chat message from user"]) [data-testid="stChatMessageContent"] {
    margin-right: 0.5rem; text-align: right; }
[data-testid="stChatMessage"]:has([aria-label="Chat message from assistant"]) {
    margin-right: auto; background: #f0f2f5; }
@media (prefers-color-scheme: dark) {
  [data-testid="stChatMessage"]:has([aria-label="Chat message from user"]) { background: #005c4b; }
  [data-testid="stChatMessage"]:has([aria-label="Chat message from assistant"]) { background: #202c33; }
}
</style>
""", unsafe_allow_html=True)


def puerto_abierto():
    with socket.socket() as s:
        return s.connect_ex(("localhost", PUERTO_AGENTE)) == 0


@st.cache_resource(show_spinner="Cargando las diapositivas de la materia (la primera vez tarda 1 o 2 minutos)…")
def iniciar_agente():
    """Inicia el agente BAF una sola vez para todos los visitantes.
    Si ya está corriendo (por ejemplo, tras una recarga de la página), no se vuelve a cargar:
    cargarlo dos veces duplicaría la memoria usada."""
    if puerto_abierto():
        return True
    import agente
    agente.agente.run(sleep=False)   #Servidor WebSocket de BAF en segundo plano
    for _ in range(60):              #Espera a que el puerto esté abierto
        if puerto_abierto():
            break
        time.sleep(1)
    return True


def preguntar(texto):
    """Envía la pregunta al agente BAF por WebSocket y retorna (respuesta, fuentes).
    Cada pregunta usa una conexión nueva: así no importa cuánto tiempo pase entre preguntas.
    Para que el agente pueda aclarar la respuesta anterior ("no entendí"), se le envía al inicio
    del mensaje la pregunta y la respuesta anteriores (memoria de corto plazo)."""
    import websocket   #websocket-client (dependencia de BAF)
    ultimo = st.session_state.get("ultimo")
    if ultimo:
        texto = "[contexto]" + json.dumps(ultimo, ensure_ascii=False) + "[/contexto]" + texto
    ws = websocket.create_connection(f"ws://localhost:{PUERTO_AGENTE}", timeout=120)
    try:
        json.loads(ws.recv())   #Saludo inicial del agente (se descarta)
        ws.send(json.dumps({"action": "user_message", "message": texto}))
        datos = json.loads(ws.recv())
    finally:
        ws.close()
    mensaje = datos.get("message")
    if isinstance(mensaje, dict):   #Respuesta con RAG: texto + fragmentos usados
        fuentes = sorted({f"{d['metadata'].get('tema', '')} · diapositiva {d['metadata'].get('pagina', '')}"
                          for d in mensaje.get("docs", [])})
        return mensaje.get("answer", ""), fuentes
    return str(mensaje), []


iniciar_agente()

#Encabezado
col1, col2 = st.columns([5, 1])
with col1:
    st.markdown("### 🤖 Tutor SIC")
    st.caption("Sistemas Inteligentes Computacionales · responde con las diapositivas de la materia y fuentes web")
with col2:
    if st.button("🔄", help="Nueva conversación"):
        st.session_state.mensajes = []
        st.session_state.ultimo = None
        st.rerun()

if "mensajes" not in st.session_state:
    st.session_state.mensajes = [{"rol": "assistant", "texto":
        "¡Hola! Soy **Tutor SIC**, tu tutor de Sistemas Inteligentes Computacionales. "
        "Respondo con base en las diapositivas del curso y, cuando hace falta, en fuentes de la web "
        "(esas respuestas llevan el ícono 🌐). Escribe *temas* para ver lo que sé.", "fuentes": []}]

for m in st.session_state.mensajes:
    with st.chat_message(m["rol"], avatar="🧑‍🎓" if m["rol"] == "user" else "🤖"):
        st.markdown(m["texto"])
        if m["fuentes"]:
            with st.expander(f"📄 Fuentes ({len(m['fuentes'])})"):
                st.markdown("\n".join(f"- {f}" for f in m["fuentes"]))

#Sugerencias (solo al inicio de la conversación)
pregunta = None
if len(st.session_state.mensajes) == 1:
    columnas = st.columns(len(SUGERENCIAS))
    for columna, sugerencia in zip(columnas, SUGERENCIAS):
        if columna.button(sugerencia, use_container_width=True):
            pregunta = sugerencia

pregunta = st.chat_input("Escribe tu pregunta…") or pregunta
if pregunta:
    st.session_state.mensajes.append({"rol": "user", "texto": pregunta, "fuentes": []})
    with st.chat_message("user", avatar="🧑‍🎓"):
        st.markdown(pregunta)
    with st.chat_message("assistant", avatar="🤖"):
        with st.spinner("Escribiendo…"):
            try:
                respuesta, fuentes = preguntar(pregunta)
                if not respuesta.startswith(("No encontré", "Tuve un problema", "Hay muchas consultas")):
                    #Se recuerda la última respuesta (sin la lista de fuentes web) para poder aclararla
                    st.session_state.ultimo = {"pregunta": pregunta,
                                               "respuesta": respuesta.split("**🌐 Fuentes web:**")[0][:2000]}
            except Exception as error:
                respuesta, fuentes = f"No pude comunicarme con el agente ({type(error).__name__}). Intenta de nuevo.", []
    st.session_state.mensajes.append({"rol": "assistant", "texto": respuesta, "fuentes": fuentes})
    st.rerun()
