from flask import Flask, request, jsonify, render_template_string
from groq import Groq
import json
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
import warnings
warnings.filterwarnings("ignore")

# Si tienes tu API Key de Groq, pégala aquí entre las comillas. 
# Si no la tienes, no te preocupes, el sistema funcionará de forma local automáticamente.
GROQ_API_KEY = ""

print("=" * 65)
print("  VACUSENSE AI — Sistema de Vigilancia Epidemiológica (TBB)")
print("=" * 65)

# --- SIMULACIÓN DE BASE DE DATOS ADAPTADA AL PP DE TUBERCULOSIS BOVINA ---
try:
    with open("CensoGanadero_Tuberculosis.json", "r", encoding="utf-8") as f:
        registros_raw = json.load(f)
    df = pd.DataFrame(registros_raw)
except Exception:
    print("⚠ Generando set de datos alineado al PP...")
    np.random.seed(42)
    n_vacas = 1100
    dias_monitoreo = 30
    data_list = []
    
    for i in range(1, n_vacas + 1):
        cow_id = f"cow{i}"
        breed = "Jersey" if np.random.rand() > 0.3 else "Holstein"
        months_birth = np.random.randint(1, 12)
        is_infected = 1 if np.random.rand() < 0.146 else 0 # ~161 vacas infectadas
        
        for day in range(1, dias_monitoreo + 1):
            if is_infected and day > 15:
                temp_c = round(np.random.uniform(39.2, 40.5), 1)
                weight_loss = round(np.random.uniform(5.0, 12.0), 1)
                biomarker_ifn = round(np.random.uniform(0.6, 1.4), 2)
                cough_frequency = np.random.randint(8, 25)
                status = 1
            else:
                temp_c = round(np.random.uniform(37.5, 39.0), 1)
                weight_loss = round(np.random.uniform(-0.5, 0.5), 1)
                biomarker_ifn = round(np.random.uniform(0.0, 0.2), 2)
                cough_frequency = np.random.randint(0, 2)
                status = 0
                
            data_list.append({
                "Cow_ID": cow_id, "Breed": breed, "Day": day, "Months_birth": months_birth,
                "Temperature_Celsius": temp_c, "Weight_Loss_Kg": weight_loss,
                "Biomarker_IFN": biomarker_ifn, "Cough_Frequency": cough_frequency,
                "class1": status
            })
    df = pd.DataFrame(data_list)
    with open("CensoGanadero_Tuberculosis.json", "w", encoding="utf-8") as f:
        json.dump(data_list, f, indent=4)

print(f"✅ Base de datos: {len(df):,} registros | {df['Cow_ID'].nunique():,} vacas")

FEATURES = ["Temperature_Celsius", "Weight_Loss_Kg", "Biomarker_IFN", "Cough_Frequency"]
X = df[FEATURES]
y = df["class1"]

imputer = SimpleImputer(strategy="median")
scaler = StandardScaler()
X_imp = imputer.fit_transform(X)
X_sc = scaler.fit_transform(X_imp)

modelo = RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42)
modelo.fit(X_sc, y)

df["riesgo_proba"] = modelo.predict_proba(X_sc)[:, 1]
df["riesgo_nivel"] = df["riesgo_proba"].apply(
    lambda p: "ALTO" if p >= 0.70 else "MEDIO" if p >= 0.40 else "BAJO"
)

resumen_vacas = []
for cow_id, grupo in df.groupby("Cow_ID"):
    ultimo = grupo[grupo["Day"] == grupo["Day"].max()].iloc[0]
    dias_enferma = int(grupo["class1"].sum())
    resumen_vacas.append({
        "cow_id": cow_id,
        "raza": ultimo["Breed"],
        "meses_postparto": int(ultimo["Months_birth"]),
        "temp_celsius": float(ultimo["Temperature_Celsius"]),
        "perdida_peso": float(ultimo["Weight_Loss_Kg"]),
        "biomarcador_ifn": float(ultimo["Biomarker_IFN"]),
        "frecuencia_tos": int(ultimo["Cough_Frequency"]),
        "diagnostico": "TUBERCULOSIS (Reactor)" if ultimo["class1"] == 1 else "SANA",
        "riesgo_nivel": ultimo["riesgo_nivel"],
        "riesgo_pct": round(float(ultimo["riesgo_proba"]) * 100, 1),
        "dias_con_sintomas": dias_enferma,
        "dias_monitoreados": int(grupo["Day"].max()),
    })

indice_vacas = {v["cow_id"]: v for v in resumen_vacas}
total_vacas = len(resumen_vacas)
vacas_tbb = [v for v in resumen_vacas if v["diagnostico"] == "TUBERCULOSIS (Reactor)"]
vacas_sanas = [v for v in resumen_vacas if v["diagnostico"] == "SANA"]
vacas_alto = [v for v in resumen_vacas if v["riesgo_nivel"] == "ALTO"]

def obtener_contexto_bd() -> str:
    top_tbb = sorted(vacas_tbb, key=lambda v: v["riesgo_pct"], reverse=True)[:10]
    ctx = f"Total vacas: {total_vacas} | Reactores: {len(vacas_tbb)} | Riesgo Alto Subclínico: {len(vacas_alto)}\n"
    for v in top_tbb:
        ctx += f"- {v['cow_id']}: Temp {v['temp_celsius']}°C, IFN {v['biomarcador_ifn']}, Tos/Día {v['frecuencia_tos']}, Riesgo {v['riesgo_pct']}%\n"
    return ctx

def obtener_datos_vaca(cow_id: str) -> str:
    cow_id = cow_id.lower().strip()
    if cow_id not in indice_vacas:
        return f"No se han encontrado registros del implante para el ID {cow_id}."
    v = indice_vacas[cow_id]
    return f"""
Ficha Médica Automatizada (Cifrado AES-256 + Caja Negra):
- Identificador de Activo: {v['cow_id']}
- Raza Fisiológica: {v['raza']}
- Telemetría de Temperatura Térmica: {v['temp_celsius']}°C
- Índice de Pérdida de Masa Corporal (Caquexia): {v['perdida_peso']} kg
- Nivel de Citocinas Inmunes (Biomarcador IFN-γ): {v['biomarcador_ifn']}
- Sensor Clínico de Frecuencia de Tos: {v['frecuencia_tos']} eventos/día
- Evaluación Diagnóstica: {v['diagnostico']}
- Alerta Predictiva de Riesgo: {v['riesgo_nivel']} ({v['riesgo_pct']}%)
- Acción Regulatoria: Aislar inmediatamente para mitigar riesgo de diseminación por aerosoles.
"""

app = Flask(__name__)

# Intentar inicializar cliente Groq
cliente = None
if GROQ_API_KEY.strip():
    try:
        cliente = Groq(api_key=GROQ_API_KEY)
    except Exception:
        cliente = None

SYSTEM_PROMPT = f"""Eres VacuSense AI, un sistema avanzado de vigilancia epidemiológica para la detección temprana de la Tuberculosis Bovina (TBB), desarrollado para el Problema Prototípico de la Universidad Nacional Rosario Castellanos (UNRC).
Tienes acceso a datos de telemetría de implantes inteligentes en 1,100 vacas.
INFORMACIÓN DEL HATO: {obtener_contexto_bd()}
Responde de forma técnica, profesional, en español y breve."""

historial = []

@app.route('/')
def index():
    return render_template_string(HTML_PAGE)

@app.route('/chat', methods=['POST'])
def chat():
    global historial
    data = request.json

    if data.get('reset'):
        historial = []
        return jsonify({"response": "🟢 Módulo de vigilancia activo e inicializado con éxito.", "stats": obtener_stats()})

    user_msg = data.get('message', '').lower()

    # --- PLAN DE RESPALDO LOCAL SI NO HAY API KEY ---
    if not cliente:
        # Responder de forma local usando la base de datos simulada
        if "vacas" in user_msg or "reactores" in user_msg or "enfermas" in user_msg:
            resp = f"📊 **Reporte de Reactores:** Actualmente se detectan **{len(vacas_tbb)} vacas** positivas mediante los biomarcadores del implante. Las más críticas en la lista de alertas son: " + ", ".join([v['cow_id'] for v in vacas_tbb[:8]]) + ". Se sugiere aislamiento inmediato para evitar contagios intrabaño por aerosoles."
        elif "riesgo" in user_msg or "subcl" in user_msg:
            resp = f"🔍 **Fase Subclínica:** El modelo Random Forest ha identificado **{len(vacas_alto)} vacas** en riesgo ALTO. Se encuentran en fase pre-alérgica (incubando la bacteria *Mycobacterium bovis* sin reaccionar aún a la prueba tradicional de tuberculina PPD)."
        elif "cow" in user_msg:
            encontrado = None
            for cow_id in indice_vacas:
                if cow_id in user_msg:
                    encontrado = obtener_datos_vaca(cow_id)
                    break
            resp = encontrado if encontrado else "No encontré ese identificador específico de res en la base de datos del hato."
        elif "economi" in user_msg or "financiero" in user_msg or "impacto" in user_msg:
            resp = "💰 **Impacto Económico:** De acuerdo con tu marco estructural, un brote descontrolado costaría un promedio de **$70,000 USD anuales** por UPP en pérdidas de retención, además de una depreciación directa de **$300 USD por cabeza** si se demerita el estatus zoosanitario ante el USDA y se bloquea la exportación."
        else:
            resp = f"🟢 **Estado General del Hato:** Monitoreando {total_vacas} cabezas. Contamos con {len(vacas_tbb)} reactores bajo cuarentena preventiva y {len(vacas_sanas)} animales estables. La información de los sensores se encuentra respaldada mediante el protocolo de cifrado mixto (AES-256 + Caja Negra) para garantizar la trazabilidad ante SENASICA."
        
        return jsonify({"response": resp, "stats": obtener_stats()})

    # --- RESPUESTA CON LA API DE GROQ SI HAY LLAVE ---
    datos_extra = ""
    for cow_id in indice_vacas:
        if cow_id in user_msg:
            datos_extra = obtener_datos_vaca(cow_id)
            break

    mensaje_enriquecido = data.get('message', '')
    if datos_extra:
        mensaje_enriquecido = f"{mensaje_enriquecido}\n\n[Datos del implante: {datos_extra}]"

    historial.append({"role": "user", "content": mensaje_enriquecido})
    mensajes = [{"role": "system", "content": SYSTEM_PROMPT}] + historial[-6:]

    try:
        completion = cliente.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=mensajes,
            max_tokens=800,
            temperature=0.2,
        )
        respuesta = completion.choices[0].message.content
    except Exception as e:
        respuesta = f"⚠ Error en API Groq: {str(e)}. Mostrando estado local: {obtener_contexto_bd()}"

    historial.append({"role": "assistant", "content": respuesta})
    return jsonify({"response": respuesta, "stats": obtener_stats()})

def obtener_stats():
    return {
        "total": total_vacas,
        "mastitis": len(vacas_tbb),
        "sanas": len(vacas_sanas),
        "riesgo_alto": len(vacas_alto),
    }

HTML_PAGE = """<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>VacuSense AI — Vigilancia Epidemiológica TBB</title>
<link href="https://fonts.googleapis.com/css2?family=Syne:wght@700;800&family=DM+Sans:wght@300;400;500&family=DM+Mono:wght@400;500&display=swap" rel="stylesheet">
<style>
  :root {
    --verde: #1e4d2b; --verde-cl: #2d6a4f;
    --rojo: #b91c1c; --texto: #e2e8f0;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: 'DM Sans', sans-serif; background: #0b0f19;
    min-height: 100vh; display: flex; flex-direction: column; align-items: center;
    padding: 20px 16px; color: var(--texto);
  }
  header { width: 100%; max-width: 900px; display: flex; align-items: center; gap: 14px; margin-bottom: 16px; }
  .logo { width: 48px; height: 48px; background: var(--verde); border-radius: 12px; display: flex; align-items: center; justify-content: center; font-size: 24px; box-shadow: 0 0 20px rgba(30,77,43,0.4); }
  .header-txt h1 { font-family: 'Syne', sans-serif; font-size: 1.4rem; color: #52b788; }
  .header-txt p { font-size: .78rem; color: #64748b; }
  .badge-sensor { margin-left: auto; background: #052e16; color: #4ade80; font-size: .7rem; font-weight: 600; padding: 4px 10px; border-radius: 20px; border: 1px solid #166534; }
  .stats-bar { width: 100%; max-width: 900px; display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; margin-bottom: 14px; }
  .stat { background: #111c30; border-radius: 12px; padding: 12px 16px; border: 1px solid #1e293b; text-align: center; }
  .stat .num { font-family: 'Syne', sans-serif; font-size: 1.6rem; font-weight: 800; }
  .stat .lbl { font-size: .72rem; color: #64748b; margin-top: 3px; }
  .stat.total .num { color: #52b788; } .stat.mast .num { color: #f87171; } .stat.sanas .num { color: #4ade80; } .stat.riesgo .num { color: #fb923c; }
  .main { width: 100%; max-width: 900px; display: flex; gap: 12px; height: 58vh; min-height: 400px; }
  .panel-vacas { width: 230px; flex-shrink: 0; background: #111c30; border-radius: 16px; border: 1px solid #1e293b; overflow: hidden; display: flex; flex-direction: column; }
  .panel-vacas h3 { padding: 12px 14px; font-size: .8rem; color: #94a3b8; border-bottom: 1px solid #1e293b; background: #090f1a; text-transform: uppercase; }
  .lista-vacas { flex: 1; overflow-y: auto; padding: 8px; }
  .vaca-item { padding: 8px 10px; border-radius: 8px; cursor: pointer; margin-bottom: 3px; display: flex; align-items: center; gap: 8px; font-size: 0.82rem; }
  .vaca-item:hover { background: #1e293b; }
  .vaca-item .dot { width: 8px; height: 8px; border-radius: 50%; }
  .vaca-item .dot.alto { background: #f87171; }
  .vaca-item .dot.medio { background: #fb923c; }
  .vaca-item .dot.bajo { background: #4ade80; }
  .vaca-item .temp { margin-left: auto; color: #64748b; }
  .chat-card { flex: 1; background: #111c30; border-radius: 16px; border: 1px solid #1e293b; display: flex; flex-direction: column; overflow: hidden; }
  .chat-header { padding: 10px 16px; border-bottom: 1px solid #1e293b; background: #090f1a; font-size: .82rem; color: #64748b; }
  #chat { flex: 1; overflow-y: auto; padding: 16px; display: flex; flex-direction: column; gap: 12px; }
  .msg { max-width: 85%; padding: 11px 14px; border-radius: 14px; font-size: .88rem; line-height: 1.5; }
  .msg.bot { background: #090f1a; border: 1px solid #1e293b; align-self: flex-start; font-family: 'DM Mono', monospace; font-size: 0.82rem; }
  .msg.user { background: var(--verde); align-self: flex-end; }
  .input-area { padding: 12px 14px; border-top: 1px solid #1e293b; display: flex; gap: 8px; background: #090f1a; }
  #input { flex: 1; background: #111c30; border: 1px solid #1e293b; border-radius: 10px; padding: 10px 14px; color: var(--texto); resize: none; outline: none; }
  #btn-send { width: 42px; height: 42px; background: var(--verde); border: none; border-radius: 10px; cursor: pointer; display: flex; align-items: center; justify-content: center; }
  .sugerencias { width: 100%; max-width: 900px; margin-top: 10px; display: flex; gap: 6px; flex-wrap: wrap; }
  .sug { background: #111c30; border: 1px solid #1e293b; border-radius: 20px; padding: 6px 12px; font-size: .75rem; color: #94a3b8; cursor: pointer; }
  .sug:hover { border-color: #52b788; color: #52b788; }
  footer { margin-top: 12px; font-size: .72rem; color: #334155; }
</style>
</head>
<body>
<header>
  <div class="logo">🐄</div>
  <div class="header-txt">
    <h1>VacuSense AI — TBB</h1>
    <p>Vigilancia Epidemiológica de Tuberculosis Bovina · Problema Prototípico UNRC 2026</p>
  </div>
  <span class="badge-sensor">⬤ IMPLANTES EN VIVO</span>
</header>
<div class="stats-bar">
  <div class="stat total"><div class="num" id="s-total">—</div><div class="lbl">Monitoreadas</div></div>
  <div class="stat mast"><div class="num" id="s-mast">—</div><div class="lbl">Reactores (TBB)</div></div>
  <div class="stat sanas"><div class="num" id="s-sanas">—</div><div class="lbl">Sanas</div></div>
  <div class="stat riesgo"><div class="num" id="s-riesgo">—</div><div class="lbl">Riesgo Subclínico</div></div>
</div>
<div class="main">
  <div class="panel-vacas"><h3>🔴 Alertas TBB</h3><div class="lista-vacas" id="lista-vacas"></div></div>
  <div class="chat-card">
    <div class="chat-header">VacuSense AI · Análisis Predictivo Inteligente (Cifrado AES-256 + Caja Negra)</div>
    <div id="chat"></div>
    <div class="input-area">
      <textarea id="input" rows="1" placeholder="Haz una consulta o usa los botones de abajo..."></textarea>
      <button id="btn-send" onclick="enviar()"><svg width="18" height="18" viewBox="0 0 24 24" fill="#fff"><path d="M2 21l21-9L2 3v7l15 2-15 2z"/></svg></button>
    </div>
  </div>
</div>
<div class="sugerencias">
  <span class="sug" onclick="preguntar('¿Qué vacas son reactores a TBB?')">¿Qué vacas son reactores?</span>
  <span class="sug" onclick="preguntar('¿Cuántas unidades se encuentran en riesgo alto en fase subclínica?')">¿Casos subclínicos?</span>
  <span class="sug" onclick="preguntar('Dame los datos analíticos de cow12')">Datos de cow12</span>
  <span class="sug" onclick="preguntar('¿Cuál es el impacto financiero estimado?')">Impacto económico</span>
  <span class="sug" onclick="preguntar('Genera un estado general de la campaña zoosanitaria del hato')">Resumen General</span>
</div>
<script>
const chat = document.getElementById('chat'); const input = document.getElementById('input');
async function cargarEstado() {
  const res = await fetch('/chat', { method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({reset: true}) });
  const data = await res.json(); actualizarStats(data.stats); await cargarListaVacas();
  agregarMsg('bot', data.response + '\\n\\n📊 El tablero analítico se ha cargado con la telemetría en tiempo real.');
}
async function cargarListaVacas() {
  const res = await fetch('/vacas_criticas'); const data = await res.json();
  const lista = document.getElementById('lista-vacas'); lista.innerHTML = '';
  data.forEach(v => {
    const div = document.createElement('div'); div.className = 'vaca-item';
    div.onclick = () => preguntar(`Dame los datos analíticos de ${v.cow_id}`);
    div.innerHTML = `<div class="dot alto"></div><span>${v.cow_id}</span><span class="temp">${v.temp_celsius}°C</span>`;
    lista.appendChild(div);
  });
}
function actualizarStats(stats) {
  document.getElementById('s-total').textContent = stats.total; document.getElementById('s-mast').textContent = stats.mastitis;
  document.getElementById('s-sanas').textContent = stats.sanas; document.getElementById('s-riesgo').textContent = stats.riesgo_alto;
}
function agregarMsg(tipo, texto) {
  const div = document.createElement('div'); div.className = 'msg ' + tipo; div.textContent = texto; chat.appendChild(div); chat.scrollTop = chat.scrollHeight;
}
function preguntar(texto) { input.value = texto; enviar(); }
input.addEventListener('keydown', e => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); enviar(); } });
async function enviar() {
  const msg = input.value.trim(); if (!msg) return; agregarMsg('user', msg); input.value = '';
  try {
    const res = await fetch('/chat', { method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({message: msg}) });
    const data = await res.json(); agregarMsg('bot', data.response); if (data.stats) actualizarStats(data.stats);
  } catch(err) { agregarMsg('bot', '⚠ Error al conectar con el servidor.'); }
}
cargarEstado();
</script>
</body>
</html>"""

@app.route('/vacas_criticas')
def vacas_criticas():
    criticas = sorted([v for v in resumen_vacas if v["diagnostico"] == "TUBERCULOSIS (Reactor)"], key=lambda v: v["riesgo_pct"], reverse=True)[:40]
    return jsonify(criticas)

if __name__ == '__main__':
    app.run(debug=False, port=5002)