"""
servidor_web.py - Vista web del chatbot.

Sirve la página de chat (carpeta web/) y hace de puente entre el navegador y el
servidor WebSocket del agente BAF:

    Navegador  <--ws /ws-->  servidor_web (puerto 7860)  <--ws-->  agente BAF (puerto 8765, interno)

Así el sitio público solo expone un puerto, como exige Hugging Face Spaces.
"""
import asyncio
import os

import aiohttp
from aiohttp import web

CARPETA_WEB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "web")
HOST_WEB = os.environ.get("HOST_WEB", "0.0.0.0")
PUERTO_WEB = int(os.environ.get("PUERTO_WEB", "7860"))
URL_AGENTE = os.environ.get("URL_AGENTE_WS", "ws://localhost:8765")


async def pagina_chat(request):
    return web.FileResponse(os.path.join(CARPETA_WEB, "index.html"))


async def puente_websocket(request):
    """Reenvía los mensajes en ambos sentidos. Cada pestaña abierta es una sesión distinta del agente."""
    navegador = web.WebSocketResponse(heartbeat=30)
    await navegador.prepare(request)
    async with aiohttp.ClientSession() as cliente:
        try:
            agente = await cliente.ws_connect(URL_AGENTE, max_msg_size=0)
        except aiohttp.ClientError:
            await navegador.send_json({"action": "agent_reply_str",
                                       "message": "El agente aún se está iniciando. Recarga la página en unos segundos."})
            await navegador.close()
            return navegador

        async def navegador_a_agente():
            async for msg in navegador:
                if msg.type == aiohttp.WSMsgType.TEXT:
                    await agente.send_str(msg.data)
            await agente.close()

        async def agente_a_navegador():
            async for msg in agente:
                if msg.type == aiohttp.WSMsgType.TEXT:
                    await navegador.send_str(msg.data)
            await navegador.close()

        await asyncio.gather(navegador_a_agente(), agente_a_navegador(), return_exceptions=True)
    return navegador


def crear_app():
    app = web.Application()
    app.router.add_get("/", pagina_chat)
    app.router.add_get("/ws", puente_websocket)
    app.router.add_static("/static", CARPETA_WEB)
    return app


def iniciar():
    """Se ejecuta en un hilo aparte desde agente.py."""
    asyncio.set_event_loop(asyncio.new_event_loop())
    print(f"[web] Chat disponible en http://localhost:{PUERTO_WEB}")
    web.run_app(crear_app(), host=HOST_WEB, port=PUERTO_WEB, handle_signals=False, print=None)


if __name__ == "__main__":
    iniciar()
