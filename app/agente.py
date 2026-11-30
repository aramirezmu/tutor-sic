"""
agente.py - Agente conversacional con BESSER Agentic Framework (BAF).

Máquina de estados del agente (apartado 6 del notebook):

    inicio ──> espera ──(saludo)──────> saludo ─────┐
                 ▲  ├──(despedida)────> despedida ──┤
                 │  ├──(ayuda/temas)──> ayuda ──────┤
                 │  ├──(no entendí...)─> aclarar ─────┤  (vuelve a explicar la respuesta anterior)
                 │  └──(cualquier otra)> responder ─┘  (RAG: busca en los PDF y redacta con el LLM;
                 │                                      si no está, respaldo web en Wikipedia)
                 └──────────────────────────────────┘

Ejecución:  python agente.py   ->  http://localhost:7860
Variables de entorno: GROQ_API_KEY o GOOGLE_API_KEY (una de las dos), MODELO_LLM, UMBRAL_SIMILITUD, PUERTO_WEB,
BUSQUEDA_WEB (si/no, por defecto si).
"""
import json
import logging
import os
import re
import threading
import time
import unicodedata

from baf import nlp
from baf.core.agent import Agent
from baf.core.session import Session
from baf.exceptions.logger import logger
from baf.library.transition.events.base_events import ReceiveTextEvent
from baf.nlp.llm.llm_google import LLMGoogle
import openai
import requests
from baf.nlp.rag.rag import HybridRAG, RAGMessage
from langchain.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever

import conocimiento

logger.setLevel(logging.INFO)
CARPETA = os.path.dirname(os.path.abspath(__file__))

#----------------------------------------------------------------------
#1. CONFIGURACIÓN
#----------------------------------------------------------------------
NOMBRE_BOT = "Tutor SIC"
#Proveedor del LLM: si existe la clave GROQ_API_KEY se usa Groq; si no, Gemini (GOOGLE_API_KEY).
#Se puede forzar con PROVEEDOR_LLM=gemini|groq. Si el modelo fue retirado, se elige otro solo (elegir_modelo).
PROVEEDOR_LLM = os.environ.get("PROVEEDOR_LLM") or ("groq" if os.environ.get("GROQ_API_KEY") else "gemini")
MODELO_LLM = os.environ.get("MODELO_LLM") or {"gemini": "gemini-3.8-flash", "groq": "llama-3.3-70b-versatile"}[PROVEEDOR_LLM]
CARPETA_DOCUMENTOS = os.environ.get("CARPETA_DOCUMENTOS", os.path.join(CARPETA, "documentos"))
UMBRAL_SIMILITUD = float(os.environ.get("UMBRAL_SIMILITUD", "0.30"))  #Se calibra en el apartado 7 del notebook
TOP_K = 5                                                               #Fragmentos que recibe el LLM
#Búsqueda web de respaldo (Wikipedia, gratis y sin clave): si la respuesta no está en las diapositivas
#y la pregunta es del área (IA, computación), se busca en internet y se avisa que no viene del curso.
BUSQUEDA_WEB = os.environ.get("BUSQUEDA_WEB", "si").strip().lower() not in ("no", "0", "false")
MARCA_SIN_INFO = "SIN_INFORMACION"

INSTRUCCION_LLM = (
    f"Eres {NOMBRE_BOT}, un tutor de la asignatura Sistemas Inteligentes Computacionales de la "
    "Universidad Nacional de Colombia. Ayudas a estudiantes a estudiar. Responde SIEMPRE en español, "
    "con un tono cercano y claro. Usa ÚNICAMENTE la información del contexto (fragmentos de las "
    "diapositivas de la materia). Explica con tus palabras, usa viñetas o pasos cuando ayude y, si "
    "sirve, da un ejemplo sencillo. Si el contexto tiene información relacionada con la pregunta, aunque "
    "sea parcial, responde con ella. Solo si el contexto NO tiene nada que ver con la pregunta, responde "
    f"únicamente con la palabra {MARCA_SIN_INFO} y nada más. No inventes autores, fechas ni fórmulas que no estén en el "
    "contexto. Máximo 200 palabras. Usa formato Markdown."
)

#----------------------------------------------------------------------
#2. AGENTE, PLATAFORMA Y LLM
#----------------------------------------------------------------------
agente = Agent("Tutor_SIC")
agente.load_properties(os.path.join(CARPETA, "config.yaml"))
if os.environ.get("GOOGLE_API_KEY"):   #La clave nunca va en el código: se lee del entorno
    agente.set_property(nlp.GOOGLE_API_KEY, os.environ["GOOGLE_API_KEY"])

#use_ui=False: en lugar de la interfaz genérica de BAF se usa la vista propia (servidor_web.py)
plataforma = agente.use_websocket_platform(use_ui=False)

llm_parametros = {}
if PROVEEDOR_LLM == "groq":
    llm_parametros = {"base_url": "https://api.groq.com/openai/v1", "api_key": os.environ.get("GROQ_API_KEY", "")}
if os.environ.get("LLM_BASE_URL"):     #Opcional: cualquier otro proveedor compatible con OpenAI
    llm_parametros = {"base_url": os.environ["LLM_BASE_URL"], "api_key": os.environ.get("LLM_API_KEY", "")}


class GeminiConReintentos(LLMGoogle):
    """El plan gratuito de Gemini limita las solicitudes por minuto (error 429).
    En lugar de fallar, espera y reintenta hasta 3 veces (15 s, 30 s y 45 s)."""

    def predict(self, *args, **kwargs):
        for intento in range(4):
            try:
                return super().predict(*args, **kwargs)
            except openai.RateLimitError as error:
                diario = any(p in str(error) for p in ("PerDay", "per day", "limit: 0", "daily"))
                if diario or intento == 3:   #Cuota diaria agotada: esperar no sirve
                    raise
                logger.warning(f"[LLM] Límite de solicitudes; reintentando en {15 * (intento + 1)} s")
                time.sleep(15 * (intento + 1))


def elegir_modelo(deseado):
    """Los proveedores retiran modelos con frecuencia: si el deseado no existe para esta clave,
    se elige automáticamente uno de chat disponible (ver apartado 1 del notebook)."""
    try:
        cliente = openai.OpenAI(api_key=llm_parametros.get("api_key") or os.environ.get("GOOGLE_API_KEY"),
                                base_url=llm_parametros.get("base_url") or LLMGoogle.DEFAULT_BASE_URL)
        ids = sorted(m.id.removeprefix("models/") for m in cliente.models.list())
    except Exception as error:
        logger.warning(f"[LLM] No se pudo consultar la lista de modelos ({type(error).__name__}); se usa {deseado}")
        return deseado
    if deseado in ids:
        return deseado
    excluir = ("whisper", "guard", "tts", "embed", "image", "vision", "audio", "orpheus", "compound",
               "imagen", "veo", "aqa", "live", "playai", "distil", "native", "robotics", "computer")
    candidatos = [i for i in ids if not any(x in i.lower() for x in excluir)] or ids
    for pref in ("llama-4-maverick", "llama-4", "gpt-oss-120b", "70b", "flash-lite", "flash", "llama", "qwen", "gpt-oss"):
        for i in candidatos:
            if pref in i and "preview" not in i and "exp" not in i:
                logger.warning(f"[LLM] {deseado} no está disponible; se usa {i}")
                return i
    logger.warning(f"[LLM] {deseado} no está disponible; se usa {candidatos[0]}")
    return candidatos[0]


MODELO_LLM = elegir_modelo(MODELO_LLM)
gemini = GeminiConReintentos(agent=agente, name=MODELO_LLM, parameters=llm_parametros)

#----------------------------------------------------------------------
#3. BASE DE CONOCIMIENTO (RAG híbrido de BAF: BM25 + embeddings)
#----------------------------------------------------------------------
class RAGTutor(HybridRAG):
    """HybridRAG de BAF con un BM25 que normaliza el texto (minúsculas, sin tildes, sin stopwords).
    El BM25 original de BAF solo separa por espacios y distingue mayúsculas y signos."""

    def _build_ensemble(self):
        bm25 = BM25Retriever.from_documents(self._bm25_docs, k=self.k, preprocess_func=conocimiento.tokenizar_bm25)
        vectorial = self.vector_store.as_retriever(search_kwargs={"k": self.k})
        return EnsembleRetriever(retrievers=[vectorial, bm25], weights=[1 - self._bm25_weight, self._bm25_weight])


almacen, fragmentos = conocimiento.construir_base(CARPETA_DOCUMENTOS)
rag = RAGTutor(agent=agente, vector_store=almacen, splitter=conocimiento.crear_divisor(),
                llm_name=MODELO_LLM, llm_prompt=INSTRUCCION_LLM, k=TOP_K, bm25_docs=fragmentos)
TEMAS = sorted({f.metadata["tema"] for f in fragmentos})


def _raices(texto):
    """Palabras normalizadas y recortadas a 6 letras ('genéticos' y 'genético' -> 'geneti')."""
    return {t[:6] for t in conocimiento.tokenizar_bm25(texto)}


RAICES_FRAGMENTOS = [_raices(f.page_content) for f in fragmentos]
PALABRAS_GENERICAS = {"que", "explica", "explicame", "define", "definicion", "significa", "concepto",
                      "funciona", "sirve", "para", "como", "cual", "cuales", "dame", "ejemplo", "ejemplos"}


def palabras_en_temario(pregunta):
    """Regla de palabras clave: la pregunta es del temario si TODAS sus palabras importantes
    aparecen juntas en algún fragmento de las diapositivas (complementa a la similitud de embeddings,
    que con preguntas muy cortas puede quedar por debajo del umbral)."""
    raices = {r for r in _raices(pregunta) if r not in PALABRAS_GENERICAS}
    return bool(raices) and any(raices <= f for f in RAICES_FRAGMENTOS)
logger.info(f"[conocimiento] {len(fragmentos)} fragmentos de {len(TEMAS)} temas | LLM={PROVEEDOR_LLM}/{MODELO_LLM}")
_CLAVE = llm_parametros.get("api_key") or os.environ.get("GOOGLE_API_KEY")
logger.warning(f"[LLM] proveedor={PROVEEDOR_LLM} | modelo={MODELO_LLM} | clave={'cargada' if _CLAVE else 'FALTA'}"
               f" | umbral={UMBRAL_SIMILITUD}")


#----------------------------------------------------------------------
#3.1 BÚSQUEDA WEB DE RESPALDO (Wikipedia)
#----------------------------------------------------------------------
INSTRUCCION_FILTRO = (
    "Eres el filtro de un tutor de la asignatura Sistemas Inteligentes Computacionales (inteligencia "
    "artificial, agentes, búsqueda, algoritmos genéticos, redes neuronales, sistemas expertos, lógica "
    "difusa, aprendizaje automático, IA generativa y LLM). Decide si la pregunta del estudiante está "
    "relacionada con esos temas o con la informática, la programación, las matemáticas o los datos. "
    "En caso de duda, considérala relacionada. Solo es false si claramente no tiene que ver (deportes, "
    "cocina, geografía, farándula...). Las SIGLAS interprétalas SIEMPRE con su significado en inteligencia "
    "artificial o informática, aunque tengan otros significados (ej.: MCP = Model Context Protocol, "
    "RAG = Retrieval Augmented Generation, CNN = red neuronal convolucional); si tienen un significado "
    "en IA o informática, la pregunta es relacionada. Si el mensaje NO es una pregunta ni un pedido de "
    "información, sino un comentario, una emoción o charla (ej.: 'me encantan estos temas', 'qué difícil', "
    "'estoy cansado', 'eres genial', 'jaja'), marca comentario=true y escribe una respuesta corta (1 o 2 "
    "frases), cálida y en español, que responda al comentario y anime a seguir aprendiendo, por ejemplo "
    "sugiriendo un tema de la materia. Responde SOLO con JSON, sin texto adicional: "
    '{"comentario": true o false, "respuesta_comentario": "solo si comentario es true", '
    '"relacionada": true o false, "consulta": "2 a 5 palabras para buscar en Wikipedia; si hay siglas, '
    'escribe su nombre completo en el contexto de la inteligencia artificial (ej.: RAG -> Retrieval '
    'Augmented Generation)"}'
)
INSTRUCCION_WEB = (
    f"Eres {NOMBRE_BOT}, tutor de Sistemas Inteligentes Computacionales. La pregunta del estudiante no "
    "está en las diapositivas del curso, así que respondes con los resultados de Wikipedia que se te dan. "
    "Responde SIEMPRE en español, claro y cercano, en máximo 150 palabras y en Markdown. Usa la "
    "información de esos resultados; si es parcial, responde con lo que haya. Solo si ningún resultado "
    f"tiene que ver con la pregunta, escribe únicamente {MARCA_SIN_INFO}."
)
AGENTE_HTTP = {"User-Agent": "TutorSIC/1.0 (chatbot academico de estudio)"}


def buscar_wikipedia(consulta, idioma="es", n=3):
    """Busca en Wikipedia y retorna título, enlace y resumen de los n primeros artículos."""
    parametros = {"action": "query", "generator": "search", "gsrsearch": consulta, "gsrlimit": n,
                  "prop": "extracts|info", "exintro": 1, "explaintext": 1, "exlimit": n, "inprop": "url",
                  "format": "json", "formatversion": 2}
    r = requests.get(f"https://{idioma}.wikipedia.org/w/api.php", params=parametros, headers=AGENTE_HTTP, timeout=10)
    r.raise_for_status()
    paginas = sorted(r.json().get("query", {}).get("pages", []), key=lambda p: p.get("index", 99))
    return [{"titulo": p["title"], "url": p["fullurl"], "texto": p["extract"][:1500]}
            for p in paginas if p.get("extract")]


def responder_con_web(session, pregunta):
    """Respaldo cuando las diapositivas no tienen la respuesta. Retorna True si respondió."""
    try:
        filtro = gemini.predict(pregunta, system_message=INSTRUCCION_FILTRO)
        filtro = json.loads(filtro[filtro.find("{"): filtro.rfind("}") + 1])
        logger.warning(f"[web] filtro={filtro}")
        if filtro.get("comentario") and filtro.get("respuesta_comentario"):   #Charla: se le sigue la conversación
            session.reply(str(filtro["respuesta_comentario"]).strip())
            return True
        if not filtro.get("relacionada"):
            return False
        consulta = filtro.get("consulta") or pregunta
        resultados = buscar_wikipedia(consulta, "es") + buscar_wikipedia(consulta, "en", n=2)
        if len(resultados) < 2:   #Pocos resultados: también se busca con las palabras de la pregunta
            resultados += buscar_wikipedia(" ".join(conocimiento.tokenizar_bm25(pregunta)) or pregunta, "es", n=2)
        logger.warning(f"[web] consulta={consulta!r} | resultados={[r['titulo'] for r in resultados]}")
        if not resultados:
            return False
        contexto = "\n\n".join(f"[{r['titulo']}] {r['texto']}" for r in resultados)
        texto = gemini.predict(f"Pregunta: {pregunta}\n\nResultados de Wikipedia:\n{contexto}",
                               system_message=INSTRUCCION_WEB)
    except Exception as error:
        logger.error(f"[web] {type(error).__name__}: {error}")
        return False
    if MARCA_SIN_INFO in texto[:60]:
        logger.warning("[web] los resultados de Wikipedia no responden la pregunta")
        return False
    enlaces = list(dict.fromkeys((r["titulo"], r["url"]) for r in resultados))[:3]   #Sin repetidos
    fuentes = "\n".join(f"- [{titulo}]({url})" for titulo, url in enlaces)
    recordar(session, pregunta, texto.strip())
    session.reply("🌐 " + texto.strip() + "\n\n**🌐 Fuentes web:**\n" + fuentes)
    logger.info(f"[web] respondida con Wikipedia | consulta={consulta!r}")
    return True


#----------------------------------------------------------------------
#4. CONDICIONES DE LAS TRANSICIONES (reglas SI-ENTONCES sobre el mensaje)
#----------------------------------------------------------------------
#Contexto de la conversación. La página de Streamlit abre una conexión nueva por pregunta, así que
#envía la pregunta y la respuesta anteriores al inicio del mensaje, entre estas marcas:
#   [contexto]{"pregunta": "...", "respuesta": "..."}[/contexto]mensaje del estudiante
#La página web propia (web/) mantiene la conexión abierta y el agente lo recuerda en la sesión.
PATRON_CONTEXTO = re.compile(r"^\[contexto\](.*?)\[/contexto\]", re.S)


def mensaje(session):
    """Texto que escribió el estudiante (sin el bloque de contexto)."""
    return PATRON_CONTEXTO.sub("", str(session.event.message), count=1).strip()


def contexto_anterior(session):
    """(pregunta, respuesta) anteriores: del bloque de contexto o de la sesión."""
    m = PATRON_CONTEXTO.match(str(session.event.message))
    if m:
        try:
            datos = json.loads(m.group(1))
            return datos.get("pregunta", ""), datos.get("respuesta", "")
        except ValueError:
            pass
    return session.get("ultima_pregunta", ""), session.get("ultima_respuesta", "")


def recordar(session, pregunta, respuesta):
    session.set("ultima_pregunta", pregunta)
    session.set("ultima_respuesta", respuesta)


def normalizar(texto):
    texto = unicodedata.normalize("NFD", str(texto).lower())
    texto = "".join(c for c in texto if unicodedata.category(c) != "Mn")
    return re.sub(r"[^a-z0-9ñ ]+", " ", texto).strip()


def _corto_y_empieza(session, patron):
    texto = normalizar(mensaje(session))
    return len(texto.split()) <= 4 and re.match(patron, texto) is not None


def es_saludo(session: Session):
    return _corto_y_empieza(session, r"^(hola|buenas|buenos dias|buenas tardes|buenas noches|hey|saludos|que mas)\b")


def es_despedida(session: Session):
    return _corto_y_empieza(session, r"^(adios|chao|hasta luego|nos vemos|gracias|muchas gracias|bye)\b")


def es_ayuda(session: Session):
    return _corto_y_empieza(session, r"^(ayuda|temas|menu|que sabes|que puedes hacer|help)\b")


PATRON_ACLARACION = re.compile(
    r"\b(no (le |lo )?entend|no (le |lo )?entiend|no comprend|no (me )?qued|explica(lo|me|mela)? (mejor|mas|de nuevo|otra)|"
    r"mas (facil|sencill|simple|claro|despacio|detalle)|en palabras (simples|sencillas)|otra vez|"
    r"(dame|da|pon|ponme) (un|otro|mas) ejemplo|un ejemplo|otro ejemplo|resume|resumelo|amplia|profundiza|"
    r"y eso|como asi|a que te refieres|que significa eso|"
    r"explic|repit|repet|vuelv|volver|nuevamente|de nuevo|otra (forma|manera)|no (le )?capt|no se entiende|confus)")
#Palabras propias de un pedido de aclaración (no cuentan como tema nuevo)
RAICES_ACLARACION = {"entend", "compre", "quedo", "quede", "explic", "mejor", "facil", "sencil", "simple", "claro",
                     "despac", "detall", "palabr", "otra", "vez", "dame", "pon", "ponme", "ejempl", "otro", "resume",
                     "amplia", "profun", "refier", "signif", "eso", "asi", "nuevo", "nueva", "porfa", "favor", "entien",
                     "repite", "repiti", "repeti", "vuelve", "volver", "vuelva", "nuevam", "forma", "manera",
                     "capte", "capto", "entiende", "confus", "puedes", "podria", "podes", "quiero", "gustar"}


def es_aclaracion(session: Session):
    """Mensaje que pide aclarar la respuesta anterior ("no entendí", "dame un ejemplo"...).
    Solo aplica si hubo una respuesta anterior y el mensaje es corto y no trae un tema nuevo."""
    texto = normalizar(mensaje(session))
    _, respuesta_anterior = contexto_anterior(session)
    if not respuesta_anterior or len(texto.split()) > 8 or PATRON_ACLARACION.search(texto) is None:
        return False
    #Si el mensaje trae un tema nuevo ("dame un ejemplo de lógica difusa"), no es aclaración: es otra pregunta
    pregunta_anterior, _ = contexto_anterior(session)
    nuevas = _raices(texto) - RAICES_ACLARACION - PALABRAS_GENERICAS - _raices(pregunta_anterior + " " + respuesta_anterior)
    return not nuevas


#----------------------------------------------------------------------
#5. ESTADOS Y SUS ACCIONES
#----------------------------------------------------------------------
inicio_state = agente.new_state("inicio_state", initial=True)
espera_state = agente.new_state("espera_state")
saludo_state = agente.new_state("saludo_state")
despedida_state = agente.new_state("despedida_state")
ayuda_state = agente.new_state("ayuda_state")
responder_state = agente.new_state("responder_state")
aclarar_state = agente.new_state("aclarar_state")


def texto_ayuda():
    lista = "\n".join(f"- {t}" for t in TEMAS) or "- (aún no hay documentos cargados)"
    return (f"Puedo ayudarte con los temas de las diapositivas de la materia:\n\n{lista}\n\n"
            "Pregúntame por un concepto (por ejemplo, *¿qué es un agente racional?*), "
            "pídeme que compare dos ideas o que te explique algo con un ejemplo.")


def inicio_body(session: Session):
    session.reply(f"¡Hola! Soy **{NOMBRE_BOT}**, tu tutor de Sistemas Inteligentes Computacionales. "
                  "Respondo con base en las diapositivas del curso y, cuando hace falta, en fuentes de la web "
                  "(esas respuestas llevan el ícono 🌐). Escribe *temas* para ver lo que sé.")


def saludo_body(session: Session):
    session.reply("¡Hola de nuevo! ¿Qué tema quieres repasar hoy?")


def despedida_body(session: Session):
    session.reply("¡Con gusto! Éxitos estudiando. Aquí estaré si te surge otra duda.")


def ayuda_body(session: Session):
    session.reply(texto_ayuda())


def espera_body(session: Session):
    """Estado de reposo: no hace nada, solo espera la siguiente pregunta."""
    pass


INSTRUCCION_ACLARAR = (
    f"Eres {NOMBRE_BOT}, tutor de Sistemas Inteligentes Computacionales. El estudiante pide que aclares tu "
    "respuesta anterior. Vuelve a explicarla en español, de forma más sencilla y con un ejemplo cotidiano, "
    "o haz lo que el estudiante pida (un ejemplo, un resumen, más detalle). Básate en la respuesta anterior "
    "y no agregues datos nuevos que no puedas sostener. Máximo 150 palabras, en Markdown."
)


def aclarar_body(session: Session):
    """Aclara la respuesta anterior (memoria de corto plazo de la conversación)."""
    pregunta_anterior, respuesta_anterior = contexto_anterior(session)
    pedido = mensaje(session)
    logger.warning(f"[traza] aclaración de la respuesta anterior | mensaje={pedido!r}")
    try:
        texto = gemini.predict(f"Pregunta anterior: {pregunta_anterior}\n\nTu respuesta anterior:\n"
                               f"{respuesta_anterior}\n\nMensaje del estudiante: {pedido}",
                               system_message=INSTRUCCION_ACLARAR)
    except Exception as error:
        logger.error(f"[LLM] {error}")
        session.reply("Tuve un problema consultando el modelo de lenguaje. Espera unos segundos e inténtalo de nuevo.")
        return
    recordar(session, pregunta_anterior, texto)
    session.reply(texto)


def responder_body(session: Session):
    """Percibe la pregunta, decide si está en el temario y responde con RAG.
    Si no está en las diapositivas, intenta con la búsqueda web (Wikipedia)."""
    pregunta = mensaje(session)
    similitud = conocimiento.mejor_similitud(almacen, pregunta)
    por_palabras = palabras_en_temario(pregunta)
    logger.warning(f"[traza] similitud={similitud:.3f} | palabras_en_temario={por_palabras} | pregunta={pregunta!r}")
    if similitud >= UMBRAL_SIMILITUD or por_palabras:   #Regla: solo se consulta el RAG si la pregunta es del temario
        try:
            respuesta: RAGMessage = session.run_rag(pregunta)
        except Exception as error:
            logger.error(f"[LLM] {error}")
            if isinstance(error, openai.RateLimitError):
                session.reply("Hay muchas consultas en este momento y se alcanzó el límite gratuito del modelo. "
                              "Espera un minuto e inténtalo de nuevo.")
                return
            session.reply("Tuve un problema consultando el modelo de lenguaje (puede ser el límite gratuito "
                          "de solicitudes o la clave). Espera unos segundos e inténtalo de nuevo. "
                          f"(Detalle técnico: {type(error).__name__})")
            return
        if MARCA_SIN_INFO not in respuesta.answer[:60]:
            session.set("ultima_similitud", similitud)
            recordar(session, pregunta, respuesta.answer)
            plataforma.reply_rag(session, respuesta)   #Envía la respuesta y los fragmentos usados (fuentes)
            return
        logger.warning("[traza] el LLM indica que las diapositivas no tienen la respuesta")
    if BUSQUEDA_WEB and responder_con_web(session, pregunta):
        return
    session.reply("No encontré información sobre ese tema, así que prefiero no inventar una respuesta. "
                  "Intenta reformular la pregunta o escribe *temas*.")


def fallback_body(session: Session):
    session.reply("Ocurrió un problema procesando tu mensaje. ¿Puedes escribirlo de nuevo?")


inicio_state.set_body(inicio_body)
espera_state.set_body(espera_body)
saludo_state.set_body(saludo_body)
despedida_state.set_body(despedida_body)
ayuda_state.set_body(ayuda_body)
responder_state.set_body(responder_body)
aclarar_state.set_body(aclarar_body)
agente.set_global_fallback_body(fallback_body)

#----------------------------------------------------------------------
#6. TRANSICIONES (se evalúan en orden: la primera condición que se cumple gana)
#----------------------------------------------------------------------
for origen in (inicio_state, espera_state):
    origen.when_event(ReceiveTextEvent()).with_condition(es_saludo).go_to(saludo_state)
    origen.when_event(ReceiveTextEvent()).with_condition(es_despedida).go_to(despedida_state)
    origen.when_event(ReceiveTextEvent()).with_condition(es_ayuda).go_to(ayuda_state)
    origen.when_event(ReceiveTextEvent()).with_condition(es_aclaracion).go_to(aclarar_state)
    origen.when_event(ReceiveTextEvent()).go_to(responder_state)

for estado in (saludo_state, despedida_state, ayuda_state, responder_state, aclarar_state):
    estado.go_to(espera_state)   #Transición automática: vuelve a esperar la siguiente pregunta

#----------------------------------------------------------------------
#7. EJECUCIÓN: agente BAF (WebSocket) + vista web de chat
#----------------------------------------------------------------------
if __name__ == "__main__":
    import servidor_web
    threading.Thread(target=servidor_web.iniciar, daemon=True).start()
    agente.run()
