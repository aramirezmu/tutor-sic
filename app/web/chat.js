// chat.js - Cliente WebSocket de la vista de chat.
// Habla con el agente BAF usando su protocolo de "payloads": {action, message}.
(() => {
  const mensajes = document.getElementById("mensajes");
  const formulario = document.getElementById("formulario");
  const texto = document.getElementById("texto");
  const enviar = document.getElementById("enviar");
  const estado = document.getElementById("estado");
  const sugerencias = document.getElementById("sugerencias");
  let socket = null;
  let indicador = null;

  //Los enlaces (fuentes web) se abren en otra pestaña para no perder la conversación
  if (window.DOMPurify) {
    DOMPurify.addHook("afterSanitizeAttributes", (nodo) => {
      if (nodo.tagName === "A") { nodo.setAttribute("target", "_blank"); nodo.setAttribute("rel", "noopener noreferrer"); }
    });
  }

  const hora = () => new Date().toLocaleTimeString("es-CO", { hour: "2-digit", minute: "2-digit" });
  const md = (t) => (window.marked && window.DOMPurify)
    ? DOMPurify.sanitize(marked.parse(String(t)))
    : String(t).replace(/[&<>]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;" }[c]));

  function bajar() { mensajes.scrollTop = mensajes.scrollHeight; }

  function agregar(quien, contenido, { markdown = false, fuentes = [] } = {}) {
    quitarIndicador();
    const fila = document.createElement("div");
    fila.className = `fila ${quien}`;
    const burbuja = document.createElement("div");
    burbuja.className = "burbuja";
    const cuerpo = document.createElement("div");
    contenido = String(contenido).replace(/<!--clave:[\s\S]*?-->/, ""); // Clave oculta del quiz
    if (markdown) cuerpo.innerHTML = md(contenido); else cuerpo.textContent = contenido;
    burbuja.appendChild(cuerpo);
    if (fuentes.length) burbuja.appendChild(crearFuentes(fuentes));
    const h = document.createElement("span");
    h.className = "hora";
    h.textContent = hora();
    burbuja.appendChild(h);
    fila.appendChild(burbuja);
    mensajes.appendChild(fila);
    bajar();
  }

  function crearFuentes(docs) {
    // Agrupa los fragmentos por archivo y página para no repetir
    const vistos = new Map();
    for (const d of docs) {
      const m = d.metadata || {};
      const clave = `${m.fuente || "documento"}|${m.pagina || "?"}`;
      if (!vistos.has(clave)) vistos.set(clave, { ...m, contenido: d.content || "" });
    }
    const det = document.createElement("details");
    det.className = "fuentes";
    const sum = document.createElement("summary");
    sum.textContent = `📄 Fuentes (${vistos.size})`;
    det.appendChild(sum);
    const ul = document.createElement("ul");
    for (const f of vistos.values()) {
      const li = document.createElement("li");
      const b = document.createElement("b");
      b.textContent = `${f.tema || f.fuente} · diapositiva ${f.pagina}`;
      const p = document.createElement("span");
      p.className = "extracto";
      const limpio = f.contenido.replace(/^Tema:.*\n/, "").replace(/\s+/g, " ").trim();
      p.textContent = limpio.length > 180 ? limpio.slice(0, 180) + "…" : limpio;
      li.append(b, p);
      ul.appendChild(li);
    }
    det.appendChild(ul);
    return det;
  }

  function mostrarIndicador() {
    quitarIndicador();
    indicador = document.createElement("div");
    indicador.className = "fila ia escribiendo";
    indicador.innerHTML = '<div class="burbuja"><span></span><span></span><span></span></div>';
    mensajes.appendChild(indicador);
    estado.textContent = "escribiendo…";
    bajar();
  }
  function quitarIndicador() {
    if (indicador) { indicador.remove(); indicador = null; }
    if (socket && socket.readyState === 1) estado.textContent = "en línea";
  }

  function recibir(evento) {
    let p;
    try { p = JSON.parse(evento.data); } catch { return; }
    if (p.history) return;
    switch (p.action) {
      case "agent_reply_str":
      case "agent_reply_markdown":
        agregar("ia", p.message, { markdown: true });
        break;
      case "agent_reply_rag": {
        const r = typeof p.message === "string" ? JSON.parse(p.message) : p.message;
        agregar("ia", r.answer, { markdown: true, fuentes: r.docs || [] });
        break;
      }
      default:
        break; // Otros tipos de BAF (imágenes, botones…) no se usan en este agente
    }
  }

  function conectar() {
    const protocolo = location.protocol === "https:" ? "wss" : "ws";
    socket = new WebSocket(`${protocolo}://${location.host}/ws`);
    estado.textContent = "conectando…";
    socket.onopen = () => { estado.textContent = "en línea"; actualizarBoton(); };
    socket.onmessage = recibir;
    socket.onclose = () => {
      quitarIndicador();
      estado.textContent = "desconectado · reintentando…";
      actualizarBoton();
      setTimeout(conectar, 3000);
    };
  }

  function mandar(t) {
    t = t.trim();
    if (!t || !socket || socket.readyState !== 1) return;
    agregar("estudiante", t);
    socket.send(JSON.stringify({ action: "user_message", message: t }));
    texto.value = "";
    ajustarAltura();
    actualizarBoton();
    sugerencias.classList.add("oculto");
    mostrarIndicador();
  }

  function ajustarAltura() { texto.style.height = "auto"; texto.style.height = Math.min(texto.scrollHeight, 140) + "px"; }
  function actualizarBoton() { enviar.disabled = !texto.value.trim() || !socket || socket.readyState !== 1; }

  formulario.addEventListener("submit", (e) => { e.preventDefault(); mandar(texto.value); });
  texto.addEventListener("input", () => { ajustarAltura(); actualizarBoton(); });
  texto.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); mandar(texto.value); }
  });
  sugerencias.addEventListener("click", (e) => { if (e.target.tagName === "BUTTON") mandar(e.target.textContent); });
  document.getElementById("reiniciar").addEventListener("click", () => {
    if (socket && socket.readyState === 1) socket.send(JSON.stringify({ action: "reset", message: null }));
    mensajes.querySelectorAll(".fila").forEach((n) => n.remove());
    sugerencias.classList.remove("oculto");
  });

  conectar();
})();
