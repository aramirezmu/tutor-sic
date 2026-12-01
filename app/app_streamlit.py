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
import unicodedata
import uuid
from urllib.parse import quote

import streamlit as st

st.set_page_config(page_title="Tutor SIC", page_icon="🤖", layout="centered", initial_sidebar_state="auto")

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
#Sugerencias del inicio: texto del botón -> mensaje que se envía al tutor
SUGERENCIAS = {"📚 Temas": "temas",
               "🤖 Agente inteligente": "¿Qué es un agente inteligente?",
               "🧬 Algoritmo genético": "¿Cómo funciona un algoritmo genético?",
               "🧠 Sistema experto": "¿Qué es un sistema experto?",
               "📝 Quiz de redes neuronales": "Hazme un quiz de redes neuronales"}
AVATAR_TUTOR = ":material/smart_toy:"
AVATAR_ESTUDIANTE = ":material/school:"
CARPETA_PDF = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static", "documentos")
URL_REPOSITORIO = "https://github.com/aramirezmu/tutor-sic"
PATRON_CLAVE = re.compile(r"<!--clave:.*?-->", re.S)   #Clave del quiz: el agente la envía oculta
SALUDO = ("¡Hola! Soy **Tutor SIC**, tu tutor de Sistemas Inteligentes Computacionales. "
          "Respondo con base en las diapositivas del curso y, cuando hace falta, en fuentes de la web "
          "(esas respuestas llevan el ícono 🌐). Escribe *temas* para ver lo que sé o pídeme un *quiz*.")

#Estilo: encabezado con degradado y chat tipo mensajería (estudiante a la derecha, tutor a la izquierda).
#Los colores se definen como variables y cambian solos en modo oscuro.
st.markdown("""
<style>
:root {
  /* Colores que se leen bien tanto en modo claro como en modo oscuro */
  --sic-primario: #0f766e; --sic-primario-2: #1d4ed8;
  --sic-burbuja-est: #0f766e; --sic-texto-est: #ffffff;
  --sic-burbuja-tutor: rgba(127, 127, 127, .07); --sic-borde: rgba(127, 127, 127, .22);
  --sic-avatar-tutor: #0f766e; --sic-avatar-est: #1d4ed8;
}
/* Encabezado */
.sic-encabezado {
  background: linear-gradient(135deg, var(--sic-primario), var(--sic-primario-2));
  color: #fff; border-radius: 18px; padding: 1.1rem 1.3rem; margin-bottom: 1rem;
  box-shadow: 0 6px 18px rgba(15, 118, 110, .25);
}
.sic-encabezado h1 { color: #fff; font-size: 1.55rem; margin: 0; padding: 0; line-height: 1.25; }
.sic-encabezado p { margin: .25rem 0 .7rem; opacity: .9; font-size: .92rem; }
.sic-insignias { display: flex; flex-wrap: wrap; gap: .4rem; }
.sic-insignias span {
  background: rgba(255, 255, 255, .16); border: 1px solid rgba(255, 255, 255, .28);
  border-radius: 999px; padding: .15rem .6rem; font-size: .8rem; white-space: nowrap;
}
/* Burbujas */
[data-testid="stChatMessage"] {
  border-radius: 16px; padding: .7rem .9rem; max-width: 88%; gap: .6rem;
  background: var(--sic-burbuja-tutor); border: 1px solid var(--sic-borde);
}
[data-testid="stChatMessage"]:has([aria-label="Chat message from user"]) {
  flex-direction: row-reverse; margin-left: auto; background: var(--sic-burbuja-est);
  border-color: transparent; border-bottom-right-radius: 4px; color: var(--sic-texto-est);
}
[data-testid="stChatMessage"]:has([aria-label="Chat message from user"]) p { color: var(--sic-texto-est); }
[data-testid="stChatMessage"]:has([aria-label="Chat message from user"]) [data-testid^="stChatMessageAvatar"] {
  border: 2px solid rgba(255, 255, 255, .7); }
/* Botón principal (Nueva conversación) con el color del tutor */
button[kind="primary"] { background: var(--sic-primario) !important; border-color: var(--sic-primario) !important; color: #fff !important; }
[data-testid="stChatMessage"]:has([aria-label="Chat message from assistant"]) {
  margin-right: auto; border-bottom-left-radius: 4px;
}
/* Íconos (avatares) */
[data-testid="stChatMessage"] [data-testid^="stChatMessageAvatar"] {
  width: 2.1rem; height: 2.1rem; border-radius: 50%; color: #fff;
  display: flex; align-items: center; justify-content: center;
}
[data-testid="stChatMessage"]:has([aria-label="Chat message from assistant"]) [data-testid^="stChatMessageAvatar"] {
  background: var(--sic-avatar-tutor); }
[data-testid="stChatMessage"]:has([aria-label="Chat message from user"]) [data-testid^="stChatMessageAvatar"] {
  background: var(--sic-avatar-est); }
[data-testid="stChatMessage"] [data-testid^="stChatMessageAvatar"] span { color: #fff; font-size: 1.25rem; }
/* Fuentes desplegables y sugerencias */
[data-testid="stChatMessage"] [data-testid="stExpander"] details { border-radius: 10px; }
[data-testid="stChatInput"] > div:focus-within, [data-testid="stChatInput"] div:focus-within {
  border-color: var(--sic-primario) !important; }
.sic-pie { text-align: center; font-size: .75rem; opacity: .6; margin-top: .5rem; }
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


def temas_pdf():
    """Temas del curso a partir de los nombres de los PDF ('03_Búsqueda_Informada.pdf' -> 'Búsqueda Informada')."""
    try:
        archivos = sorted(a for a in os.listdir(CARPETA_PDF) if a.lower().endswith(".pdf"))
    except OSError:
        return []
    return [(re.sub(r"[_-]+", " ", re.sub(r"^[\d\s._-]+", "", os.path.splitext(a)[0])).strip(), a) for a in archivos]


def encabezado():
    st.markdown("""
<div class="sic-encabezado">
  <h1>🤖 Tutor SIC</h1>
  <p>Tu tutor de Sistemas Inteligentes Computacionales · UNAL Manizales</p>
  <div class="sic-insignias">
    <span>📚 Diapositivas del curso</span><span>🌐 Fuentes web</span>
    <span>📝 Quices</span><span>💬 Recuerda la conversación</span>
  </div>
</div>""", unsafe_allow_html=True)


def url_pdf(archivo):
    """Dirección del PDF. Se usa la copia con nombre sin tildes de static/pdf/ (enlaces a static/documentos/),
    porque Streamlit Cloud no encuentra las direcciones con tildes (404)."""
    sin_tildes = unicodedata.normalize("NFKD", archivo).encode("ascii", "ignore").decode()
    return f"app/static/pdf/{quote(sin_tildes)}"


def enlace_diapositiva(metadata):
    """Enlace al PDF de la materia abierto en la página de la diapositiva.
    'numero' es el número impreso en la diapositiva (si se detectó); si no, se indica la página del PDF."""
    pagina = metadata.get("pagina", 1)
    if metadata.get("numero"):
        texto = f"{metadata.get('tema', '')} · diapositiva {metadata['numero']}"
    else:
        texto = f"{metadata.get('tema', '')} · página {pagina} del PDF"
    if not metadata.get("fuente"):
        return texto
    return f"[{texto}]({url_pdf(metadata['fuente'])}#page={pagina})"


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
    encabezado()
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

#Panel lateral: cómo usarlo, temas (con enlace a cada PDF) y nueva conversación
with st.sidebar:
    st.markdown("## 🤖 Tutor SIC")
    if st.button("Nueva conversación", icon=":material/add_comment:", use_container_width=True, type="primary"):
        nueva_conversacion()
        st.rerun()
    st.markdown("#### 💡 Cómo usarlo")
    st.markdown("- Pregunta por un concepto: *¿qué es un agente racional?*\n"
                "- Pide comparaciones o ejemplos: *diferencia entre BFS y DFS*\n"
                "- Si no entiendes, escribe *no entendí* o *dame un ejemplo*\n"
                "- Practica con *hazme un quiz de* y el tema\n"
                "- 🌐 marca las respuestas que vienen de la web")
    st.markdown("#### 📚 Temas del curso")
    st.markdown("\n".join(f"- [{tema}]({url_pdf(archivo)})" for tema, archivo in temas_pdf()))
    st.divider()
    st.caption(f"Hecho con BESSER Agentic Framework · [Código fuente]({URL_REPOSITORIO})")

encabezado()

for m in st.session_state.mensajes:
    with st.chat_message(m["rol"], avatar=AVATAR_ESTUDIANTE if m["rol"] == "user" else AVATAR_TUTOR):
        st.markdown(m["texto"])
        if m["fuentes"]:
            with st.expander(f"📄 Fuentes ({len(m['fuentes'])})"):
                st.markdown("\n".join(f"- {f}" for f in m["fuentes"]))

#Sugerencias (solo al inicio de la conversación)
pregunta = None
if len(st.session_state.mensajes) == 1:
    st.caption("Prueba con una de estas:")
    if hasattr(st, "pills"):   #Chips pequeños (Streamlit 1.40 o más reciente)
        elegida = st.pills("Sugerencias", list(SUGERENCIAS), label_visibility="collapsed", key="sugerencia")
        if elegida:
            pregunta = SUGERENCIAS[elegida]
            del st.session_state["sugerencia"]
    else:
        for columna, (texto, mensaje) in zip(st.columns(len(SUGERENCIAS)), SUGERENCIAS.items()):
            if columna.button(texto, use_container_width=True):
                pregunta = mensaje

pregunta = st.chat_input("Escribe tu pregunta…") or pregunta
if pregunta:
    st.session_state.mensajes.append({"rol": "user", "texto": pregunta, "fuentes": []})
    with st.chat_message("user", avatar=AVATAR_ESTUDIANTE):
        st.markdown(pregunta)
    with st.chat_message("assistant", avatar=AVATAR_TUTOR):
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
