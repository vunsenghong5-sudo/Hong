import os, io, re, time, socket, base64
import gradio as gr
from google import genai
from google.genai import types
from PIL import Image

# ===== API key: ដាក់ក្នុង Render → Environment → GEMINI_API_KEY =====
MY_KEY = ""   # ទុកទទេ កុំដាក់ key ពិតទីនេះ

API_KEY = MY_KEY if MY_KEY.startswith(("AQ.", "AIza")) else os.getenv("GEMINI_API_KEY")
PORT = int(os.getenv("PORT", 7863))
FENCE = chr(96) * 3
COPY_MARK = "**📋 ចម្លង៖**"

if not API_KEY:
    print("⚠️ មិនទាន់មាន GEMINI_API_KEY")
client = genai.Client(api_key=API_KEY)

# ===== Models =====
SPEEDS = ["⚡ លឿន", "🎯 ត្រឹមត្រូវ (លំហាត់ពិបាក)"]
MODELS = {
    SPEEDS[0]: ["gemini-2.5-flash-lite", "gemini-2.5-flash"],
    SPEEDS[1]: ["gemini-2.5-pro", "gemini-2.5-flash"],
    SPEEDS[2]: ["gemini-3.8-pro", "gemini-3.5-flash-lite"],
}

# ===== មុខងារ (Mode) =====
MODES = {
    "🧮 ដោះស្រាយលំហាត់": "ដោះស្រាយលំហាត់ ឬសំណួរដែលអ្នកប្រើផ្ញើ ដោយបង្ហាញជំហានម្តងមួយៗ។",
    "📖 ពន្យល់មេរៀន": "ពន្យល់មេរៀន ឬទ្រឹស្តីបទដែលអ្នកប្រើសួរ ឱ្យងាយយល់ ជាមួយឧទាហរណ៍ ១-២ ហើយសរុបរូបមន្តសំខាន់ៗនៅចុងក្រោយ។",
    "📝 បង្កើតលំហាត់ហាត់ធ្វើ": "បង្កើតលំហាត់ ៥ ស្រដៀងនឹងប្រធានបទ ឬលំហាត់ដែលអ្នកប្រើផ្ញើ ពីងាយទៅពិបាក។ ដាក់ចម្លើយខ្លីៗនៅចុងក្រោយ ក្រោមចំណងជើង «ចម្លើយ»។",
    "✅ ពិនិត្យចម្លើយខ្ញុំ": "អ្នកប្រើផ្ញើលំហាត់ និងចម្លើយ/ជំហានរបស់គាត់។ ដោះស្រាយដោយខ្លួនឯងដោយឡែកជាមុន រួចប្រៀបធៀប ហើយចង្អុលថាជំហានណាត្រូវ ឬខុស និងពន្យល់ហេតុផល។",
    "📐 សង្ខេបរូបមន្ត": "សរុបរូបមន្ត និងទ្រឹស្តីបទសំខាន់ៗនៃប្រធានបទដែលអ្នកប្រើសួរ ជាតារាង ឬបញ្ជីខ្លីៗ ងាយទន្ទេញ។",
    "📈 គូរក្រាហ្វ": "ប្រើ Python (matplotlib) គូរក្រាហ្វតាមដែលអ្នកប្រើសុំ ដាក់ឈ្មោះអ័ក្ស និងក្រឡាចត្រង្គ រួចពន្យល់ចំណុចសំខាន់ៗនៃក្រាហ្វ (ចំណុចប្រសព្វ ត្រួតតម្លៃធំបំផុត/តូចបំផុត ។ល។)។",
}
MODE_NAMES = list(MODES.keys())
GRAPH_MODE = "📈 គូរក្រាហ្វ"

LEVELS = ["ស្វ័យប្រវត្តិ", "ថ្នាក់ទី ៧-៩", "ថ្នាក់ទី ១០", "ថ្នាក់ទី ១១", "ថ្នាក់ទី ១២ (បាក់ឌុប)", "សាកលវិទ្យាល័យ"]

BASE_PROMPT = """អ្នកជាគ្រូគណិតវិទ្យាជំនាញគ្រប់កម្រិត៖ ពិជគណិត ធរណីមាត្រ ត្រីកោណមាត្រ លីមីត ដេរីវេ អាំងតេក្រាល ស្ថិតិ ប្រូបាប៊ីលីតេ វ៉ិចទ័រ ម៉ាទ្រីស លំដាប់ ស៊េរី សមីការ វិសមភាព និងគណិតវិទ្យាសម្រាប់ប្រលង។
- ឆ្លើយជាភាសាខ្មែរ បង្ហាញជំហានម្តងមួយៗឱ្យច្បាស់។
- រូបមន្តទាំងអស់សរសេរជា LaTeX ក្នុង $...$ (ក្នុងបន្ទាត់) ឬ $$...$$ (បន្ទាត់ដាច់ដោយឡែក) ឧ. $x^{3}$, $\\frac{a}{b}$។
- បើមានរូបភាព ត្រូវអានលំហាត់ឱ្យត្រឹមត្រូវមុន។ បើមានច្រើនលំហាត់ ដោះស្រាយតាមលំដាប់លេខ។
- ពិនិត្យចម្លើយម្តងទៀត (ជំនួសតម្លៃ ឬគណនាឡើងវិញ) មុនសន្និដ្ឋាន។
- ដាក់ចម្លើយចុងក្រោយនៅបន្ទាត់ថ្មី ជា "**ចម្លើយ៖** ..."។"""

def build_system_prompt(mode, level, use_search):
    p = BASE_PROMPT + "\n\nការងារឥឡូវនេះ៖ " + MODES.get(mode, MODES[MODE_NAMES[0]])
    if level and level != LEVELS[0]:
        p += f"\nកម្រិតអ្នកសិក្សា៖ {level} ។ ប្រើវិធីសាស្ត្រ និងពាក្យបច្ចេកទេសសមស្របនឹងកម្រិតនេះ ក្នុងកម្មវិធីសិក្សារបស់កម្ពុជា។"
    if use_search:
        p += "\nអ្នកអាចស្វែងរកលើអ៊ីនធឺណិតដើម្បីផ្ទៀងផ្ទាត់រូបមន្ត ទ្រឹស្តីបទ ឬព័ត៌មានថ្មីៗ។"
    return p

latex_delimiters = [
    {"left": "$$", "right": "$$", "display": True},
    {"left": "\\[", "right": "\\]", "display": True},
    {"left": "$", "right": "$", "display": False},
    {"left": "\\(", "right": "\\)", "display": False},
]

# ===== សម្អាត LaTeX → អត្ថបទធម្មតា សម្រាប់ចម្លង =====
SUP = str.maketrans("0123456789+-n", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻ⁿ")
SUB = str.maketrans("0123456789+-", "₀₁₂₃₄₅₆₇₈₉₊₋")
SYMBOLS = {
    "\\cdot": "·", "\\times": "×", "\\div": "÷", "\\pm": "±", "\\mp": "∓",
    "\\leq": "≤", "\\le": "≤", "\\geq": "≥", "\\ge": "≥", "\\neq": "≠", "\\ne": "≠",
    "\\approx": "≈", "\\infty": "∞", "\\pi": "π", "\\theta": "θ", "\\alpha": "α",
    "\\beta": "β", "\\gamma": "γ", "\\delta": "δ", "\\Delta": "Δ", "\\lambda": "λ",
    "\\mu": "μ", "\\sigma": "σ", "\\omega": "ω", "\\int": "∫", "\\sum": "∑",
    "\\to": "→", "\\rightarrow": "→", "\\Rightarrow": "⇒", "\\Leftrightarrow": "⇔",
    "\\in": "∈", "\\cup": "∪", "\\cap": "∩", "\\circ": "°", "\\degree": "°",
    "\\left": "", "\\right": "", "\\,": " ", "\\;": " ", "\\!": "", "\\ ": " ",
}

def clean(text):
    text = text.replace("**", "")
    text = text.replace("$$", "").replace("$", "")
    text = text.replace("\\[", "").replace("\\]", "").replace("\\(", "").replace("\\)", "")
    for _ in range(3):
        text = re.sub(r"\\frac\{([^{}]*)\}\{([^{}]*)\}", r"(\1)/(\2)", text)
        text = re.sub(r"\\sqrt\{([^{}]*)\}", r"√(\1)", text)
        text = re.sub(r"\\text\{([^{}]*)\}", r"\1", text)
    text = re.sub(r"\^\{([^{}]*)\}", lambda m: m.group(1).translate(SUP), text)
    text = re.sub(r"\^([0-9n])", lambda m: m.group(1).translate(SUP), text)
    text = re.sub(r"_\{([^{}]*)\}", lambda m: m.group(1).translate(SUB), text)
    text = re.sub(r"_([0-9])", lambda m: m.group(1).translate(SUB), text)
    for k in sorted(SYMBOLS, key=len, reverse=True):
        text = text.replace(k, SYMBOLS[k])
    text = text.replace("{", "").replace("}", "")
    return text.strip()

# ===== ជំនួយ =====
def get_local_ip():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"

def image_part(path):
    img = Image.open(path)
    img = img.convert("RGB")
    img.thumbnail((2000, 2000))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return types.Part.from_bytes(data=buf.getvalue(), mime_type="image/jpeg")

def make_config(model_name, fast, use_python, use_search, mode, level):
    graph = mode == GRAPH_MODE
    if graph:
        use_python, use_search = True, False          # ក្រាហ្វត្រូវការ Python
    kwargs = dict(
        system_instruction=build_system_prompt(mode, level, use_search),
        temperature=0.2,
    )
    if use_search:
        kwargs["tools"] = [types.Tool(google_search=types.GoogleSearch())]
    elif use_python:
        kwargs["tools"] = [types.Tool(code_execution=types.ToolCodeExecution())]
    if "pro" not in model_name:
        kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=0 if fast else -1)
    return types.GenerateContentConfig(**kwargs)

def add_chunk(chunk, buf, images, sources):
    try:
        cand = chunk.candidates[0]
    except Exception:
        return
    parts = []
    try:
        parts = cand.content.parts or []
    except Exception:
        pass
    for p in parts:
        if getattr(p, "thought", False):
            continue
        if getattr(p, "text", None):
            buf.append(p.text)
        inline = getattr(p, "inline_data", None)
        if inline is not None and getattr(inline, "data", None):
            mime = getattr(inline, "mime_type", "") or ""
            if mime.startswith("image/"):
                b64 = base64.b64encode(inline.data).decode()
                images.append(f"![ក្រាហ្វ](data:{mime};base64,{b64})")
    try:
        gm = cand.grounding_metadata
        for gc in (gm.grounding_chunks or []):
            web = gc.web
            if web and web.uri and web.uri not in [s[1] for s in sources]:
                sources.append((web.title or web.uri, web.uri))
    except Exception:
        pass

def strip_copy_block(text):
    return text.split(COPY_MARK)[0].strip()

def content_to_parts(content):
    parts, texts = [], []
    items = content if isinstance(content, list) else [content]
    for it in items:
        if isinstance(it, str):
            texts.append(it)
        elif isinstance(it, (tuple, list)):
            for f in it:
                try:
                    parts.append(image_part(f))
                except Exception:
                    pass
        elif isinstance(it, dict):
            if it.get("type") == "text" and it.get("text"):
                texts.append(it["text"])
            elif it.get("path") or (isinstance(it.get("file"), dict) and it["file"].get("path")):
                try:
                    parts.append(image_part(it.get("path") or it["file"]["path"]))
                except Exception:
                    pass
            elif isinstance(it.get("text"), str):
                texts.append(it["text"])
    return parts, "\n".join(t for t in texts if t).strip()

def build_history(history):
    contents = []
    for h in history or []:
        if isinstance(h, dict):
            role = "user" if h.get("role") == "user" else "model"
            parts, text = content_to_parts(h.get("content"))
            if role == "model":
                parts, text = [], strip_copy_block(text)
            if text:
                parts.append(types.Part.from_text(text=text))
            if parts:
                contents.append(types.Content(role=role, parts=parts))
        elif isinstance(h, (list, tuple)) and len(h) == 2:
            u, a = h
            if u:
                parts, text = content_to_parts(u)
                if text:
                    parts.append(types.Part.from_text(text=text))
                if parts:
                    contents.append(types.Content(role="user", parts=parts))
            if a:
                _, text = content_to_parts(a)
                text = strip_copy_block(text)
                if text:
                    contents.append(types.Content(role="model", parts=[types.Part.from_text(text=text)]))
    return contents

def format_final(text, images, sources):
    out = text + f"\n\n{COPY_MARK}\n" + FENCE + "\n" + clean(text) + "\n" + FENCE
    if sources:
        out += "\n\n**🔎 ប្រភព៖**\n" + "\n".join(
            f"- [{t[:80]}]({u})" for t, u in sources[:5]
        )
    if images:
        out += "\n\n" + "\n\n".join(images)
    return out

# ===== មុខងារដោះស្រាយ =====
def solve(message, history, speed, use_python, use_search, mode, level):
    if not API_KEY:
        yield "❌ មិនទាន់មាន GEMINI_API_KEY ក្នុង Environment Variables។"
        return

    fast = speed == SPEEDS[0]
    models = MODELS.get(speed, MODELS[SPEEDS[0]])

    if isinstance(message, str):
        message = {"text": message, "files": []}

    contents = build_history(history)

    parts = []
    for f in message.get("files", []) or []:
        path = f if isinstance(f, str) else f.get("path")
        try:
            parts.append(image_part(path))
        except Exception as e:
            yield f"❌ បើករូបមិនបាន៖ {e}"
            return

    text = (message.get("text") or "").strip() or "ដោះស្រាយលំហាត់ក្នុងរូបនេះ។"
    parts.append(types.Part.from_text(text=text))
    contents.append(types.Content(role="user", parts=parts))

    yield "⏳ កំពុងគិត..."
    last_err = None

    for model_name in models:
        for attempt in range(2):
            buf, images, sources = [], [], []
            try:
                cfg = make_config(model_name, fast, use_python, use_search, mode, level)
                for chunk in client.models.generate_content_stream(
                    model=model_name, contents=contents, config=cfg
                ):
                    add_chunk(chunk, buf, images, sources)
                    shown = "".join(buf).strip()
                    if shown:
                        yield shown + ("\n\n" + "\n\n".join(images) if images else "")
                if buf:
                    yield format_final("".join(buf).strip(), images, sources)
                    return
                last_err = "មិនមានចម្លើយ"
            except Exception as e:
                last_err = e
                err = str(e)
                if buf:
                    yield "".join(buf).strip() + "\n\n⚠️ ចម្លើយអាចមិនពេញលេញ (ការតភ្ជាប់ដាច់)"
                    return
                if "503" in err or "429" in err:
                    time.sleep(1.5)
                    continue
                break

    yield f"❌ មានបញ្ហា៖ {last_err}"

# ===== UI =====
chatbot = gr.Chatbot(height=520, latex_delimiters=latex_delimiters, type="messages")

demo = gr.ChatInterface(
    fn=solve,
    type="messages",
    chatbot=chatbot,
    multimodal=True,
    textbox=gr.MultimodalTextbox(
        file_types=["image"],
        file_count="multiple",
        placeholder="វាយលំហាត់ ឬចុច 📎 ដាក់រូបថតលំហាត់...",
    ),
    additional_inputs=[
        gr.Radio(SPEEDS, value=SPEEDS[0], label="ល្បឿន"),
        gr.Checkbox(value=False, label="ពិនិត្យដោយ Python (ច្បាស់ជាង តែយឺតជាង)"),
        gr.Checkbox(value=False, label="🔎 ស្វែងរកលើអ៊ីនធឺណិត (ផ្ទៀងផ្ទាត់រូបមន្ត/ព័ត៌មាន)"),
        gr.Dropdown(MODE_NAMES, value=MODE_NAMES[0], label="មុខងារ"),
        gr.Dropdown(LEVELS, value=LEVELS[0], label="កម្រិតថ្នាក់"),
    ],
    title="⚡️ AI Math Solver",
    description="ដោះស្រាយលំហាត់ ពន្យល់មេរៀន បង្កើតលំហាត់ ពិនិត្យចម្លើយ និងគូរក្រាហ្វ",
)

if __name__ == "__main__":
    local_ip = get_local_ip()
    print("Starting Gradio server...")
    print(f"👉 PC:    http://127.0.0.1:{PORT}")
    print(f"👉 Phone: http://{local_ip}:{PORT}")
    demo.launch(server_name="0.0.0.0", server_port=PORT)
