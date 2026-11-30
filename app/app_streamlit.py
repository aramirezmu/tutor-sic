"""
app_streamlit.py - Vista de chat para publicar el Tutor SIC en Streamlit Community Cloud (gratis).

Es la misma idea de web/ + servidor_web.py, pero hecha con Streamlit:
el agente BAF (agente.py) corre en segundo plano con su servidor WebSocket, y esta página
le envía cada pregunta y muestra la respuesta tipo mensajería (estudiante a la derecha, tutor a la izquierda).

Ejecución local:  streamlit run app_streamlit.py
"""
import json
import os
import re
import socket
import threading
import traceback
import uuid
from urllib.parse import quote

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
TURNOS_MEMORIA = 4          #Preguntas y respuestas anteriores que se envían al agente (memoria)
MAX_CONVERSACIONES = 300    #Conversaciones guardadas en el servidor para recuperarlas al recargar
SUGERENCIAS = ["temas", "¿Qué es un agente inteligente?", "¿Cómo funciona un algoritmo genético?",
               "Hazme un quiz de redes neuronales", "¿Qué es un sistema experto?"]
PATRON_CLAVE = re.compile(r"<!--clave:.*?-->", re.S)   #Clave del quiz: el agente la envía oculta
SALUDO = ("¡Hola! Soy **Tutor SIC**, tu tutor de Sistemas Inteligentes Computacionales. "
          "Respondo con base en las diapositivas del curso y, cuando hace falta, en fuentes de la web "
          "(esas respuestas llevan el ícono 🌐). Escribe *temas* para ver lo que sé o pídeme un *quiz*.")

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


@st.cache_resource(show_spinner=False)
def iniciar_agente():
    """Inicia el agente BAF una sola vez para todos los visitantes, en segundo plano.
    Cargar las diapositivas tarda 1 o 2 minutos; si la página esperara, Streamlit Cloud creería
    que la app no responde (revisión de salud de 60 s) y no terminaría de arrancar.
    Si el agente ya está corriendo (por ejemplo, tras una actualización del código), no se vuelve
    a cargar: cargarlo dos veces duplicaría la memoria usada."""
    estado = {"error": None}
    if puerto_abierto():
        return estado

    def cargar():
        try:
            import agente
            agente.agente.run(sleep=False)   #Servidor WebSocket de BAF en segundo plano
        except Exception:
            estado["error"] = traceback.format_exc()
            print(estado["error"], flush=True)

    threading.Thread(target=cargar, daemon=True).start()
    return estado


@st.cache_resource
def conversaciones():
    """Conversaciones de todos los visitantes, guardadas en el servidor por un código que va en la
    dirección de la página (?c=...). Así, al recargar la página la conversación no se pierde.
    Se borran si la app se reinicia."""
    return {}


def enlace_diapositiva(metadata):
    """Enlace al PDF de la materia abierto en la diapositiva (carpeta static/documentos/, ver config.toml)."""
    texto = f"{metadata.get('tema', '')} · diapositiva {metadata.get('pagina', '')}"
    if not metadata.get("fuente"):
        return texto
    return f"[{texto}](app/static/documentos/{quote(metadata['fuente'])}#page={metadata.get('pagina', 1)})"


def preguntar(texto):
    """Envía la pregunta al agente BAF por WebSocket y retorna (respuesta, fuentes).
    Cada pregunta usa una conexión nueva: así no importa cuánto tiempo pase entre preguntas.
    Para que el agente recuerde la conversación ("no entendí", "¿y sus ventajas?"), se le envían
    al inicio del mensaje las últimas preguntas y respuestas (memoria de corto plazo)."""
    import websocket   #websocket-client (dependencia de BAF)
    historial = st.session_state.get("historial") or []
    if historial:
        texto = "[contexto]" + json.dumps({"historial": historial}, ensure_ascii=False) + "[/contexto]" + texto
    ws = websocket.create_connection(f"ws://localhost:{PUERTO_AGENTE}", timeout=120)
    try:
        json.loads(ws.recv())   #Saludo inicial del agente (se descarta)
        ws.send(json.dumps({"action": "user_message", "message": texto}))
        datos = json.loads(ws.recv())
    finally:
        ws.close()
    mensaje = datos.get("message")
    if isinstance(mensaje, dict):   #Respuesta con RAG: texto + fragmentos usados
        vistos = {}
        for d in mensaje.get("docs", []):
            m = d.get("metadata", {})
            vistos.setdefault((m.get("tema", ""), m.get("pagina", 0)), enlace_diapositiva(m))
        return mensaje.get("answer", ""), [vistos[k] for k in sorted(vistos)]
    return str(mensaje), []


def guardar():
    almacen = conversaciones()
    almacen[st.session_state.cid] = {"mensajes": st.session_state.mensajes, "historial": st.session_state.historial}
    while len(almacen) > MAX_CONVERSACIONES:   #Se olvidan las conversaciones más viejas
        almacen.pop(next(iter(almacen)))


def nueva_conversacion():
    st.session_state.cid = uuid.uuid4().hex[:12]
    st.query_params["c"] = st.session_state.cid
    st.session_state.mensajes = [{"rol": "assistant", "texto": SALUDO, "fuentes": []}]
    st.session_state.historial = []


estado_agente = iniciar_agente()
if not puerto_abierto():   #El agente todavía está cargando: se muestra un aviso y se revisa cada 3 s
    st.markdown("### 🤖 Tutor SIC")
    if estado_agente["error"]:
        st.error("El agente no pudo iniciar. Revisa los registros (Administrar aplicación).")
        st.code(estado_agente["error"][-1500:])
        st.stop()
    st.info("⏳ Cargando las diapositivas de la materia… la primera vez tarda 1 o 2 minutos. "
            "La página se actualiza sola.")

    @st.fragment(run_every=3)
    def esperar_agente():
        if puerto_abierto() or estado_agente["error"]:
            st.rerun()

    esperar_agente()
    st.stop()

#Conversación: se recupera por el código de la dirección (?c=...) o se empieza una nueva
if "cid" not in st.session_state:
    guardada = conversaciones().get(st.query_params.get("c", ""))
    if guardada:
        st.session_state.cid = st.query_params["c"]
        st.session_state.mensajes = guardada["mensajes"]
        st.session_state.historial = guardada["historial"]
    else:
        nueva_conversacion()

#Encabezado
col1, col2 = st.columns([5, 1])
with col1:
    st.markdown("### 🤖 Tutor SIC")
    st.caption("Sistemas Inteligentes Computacionales · responde con las diapositivas de la materia y fuentes web")
with col2:
    if st.button("🔄", help="Nueva conversación"):
        nueva_conversacion()
        st.rerun()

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
                    #Se recuerda la respuesta (sin la lista de fuentes web) para las preguntas siguientes
                    st.session_state.historial = (st.session_state.historial + [{
                        "pregunta": pregunta, "respuesta": respuesta.split("**🌐 Fuentes web:**")[0][:2000]}]
                    )[-TURNOS_MEMORIA:]
            except Exception as error:
                respuesta, fuentes = f"No pude comunicarme con el agente ({type(error).__name__}). Intenta de nuevo.", []
    st.session_state.mensajes.append({"rol": "assistant", "texto": PATRON_CLAVE.sub("", respuesta).strip(),
                                      "fuentes": fuentes})
    guardar()
    st.rerun()
