import os, io, time, socket
import gradio as gr
from google import genai
from google.genai import types
from PIL import Image

# ===== ដាក់ API key (AQ...) នៅទីនេះ ចន្លោះ "" =====
MY_KEY = "YOU_API_KEY"

API_KEY = MY_KEY if MY_KEY.startswith(("AQ.", "AIza")) and "ដាក់" not in MY_KEY \
    else os.getenv("GEMINI_API_KEY")

PORT = 7863
FENCE = chr(96) * 3

# model លឿនមុនគេ ហើយមាន model បម្រុង
FAST_MODELS = ["gemini-3.5-flash-lite"]
DEEP_MODELS = ["gemini-3.5-flash-lite"]

client = genai.Client(api_key=API_KEY) if API_KEY else None

SYSTEM = """អ្នកជាគ្រូគណិតវិទ្យាជំនាញ។ ដោះស្រាយលំហាត់ឱ្យលឿន ខ្លី ច្បាស់ និងត្រឹមត្រូវ។
- បើមានរូបថត អានលំហាត់ឱ្យត្រឹមត្រូវ រួចដោះស្រាយតែម្តង (កុំសរសេរលំហាត់ឡើងវិញវែង)។
- សរសេរជាជំហានខ្លីៗ ហើយបញ្ចប់ដោយ **ចម្លើយ៖** ... ច្បាស់លាស់។
- រូបមន្តប្រើ LaTeX៖ $...$ ក្នុងបន្ទាត់ និង $$...$$ បន្ទាត់ដាច់។
- ឆ្លើយជាភាសាខ្មែរ។"""

latex_delimiters = [
    {"left": "$$", "right": "$$", "display": True},
    {"left": "$", "right": "$", "display": False},
    {"left": "\\[", "right": "\\]", "display": True},
    {"left": "\\(", "right": "\\)", "display": False},
]

SPEEDS = ["⚡ លឿនបំផុត", "🎯 ច្បាស់ (គិតជ្រៅ)"]


def get_local_ip():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))
        return s.getsockname()[0]
    except Exception:
        return "127.0.0.1"
    finally:
        s.close()


def image_part(path):
    img = Image.open(path).convert("RGB")
    img.thumbnail((1280, 1280))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return types.Part.from_bytes(data=buf.getvalue(), mime_type="image/jpeg")


def make_config(model_name, fast, use_python):
    kw = dict(system_instruction=SYSTEM)
    if use_python:
        kw["tools"] = [types.Tool(code_execution=types.ToolCodeExecution())]
    try:
        if model_name.startswith("gemini-3"):
            level = "low" if fast else "high"
            kw["thinking_config"] = types.ThinkingConfig(thinking_level=level)
        elif model_name.startswith("gemini-2.5"):
            budget = 0 if fast else 2048
            kw["thinking_config"] = types.ThinkingConfig(thinking_budget=budget)
    except Exception:
        pass
    return types.GenerateContentConfig(**kw)


def add_chunk(chunk, buf):
    """បន្ថែមផ្នែកនីមួយៗនៃចម្លើយចូលក្នុង buf (list)"""
    try:
        parts = chunk.candidates[0].content.parts or []
    except Exception:
        return
    for p in parts:
        if getattr(p, "text", None):
            buf.append(p.text)
        elif getattr(p, "executable_code", None):
            code = p.executable_code.code.strip()
            buf.append("\n\n🐍 **កូដគណនា៖**\n" + FENCE + "python\n" + code + "\n" + FENCE + "\n")
        elif getattr(p, "code_execution_result", None):
            res = (p.code_execution_result.output or "").strip()
            if res:
                buf.append("\n📟 **លទ្ធផល៖**\n" + FENCE + "\n" + res + "\n" + FENCE + "\n\n")


def solve(message, history, speed, use_python):
    if client is None:
        yield "❌ មិនទាន់មាន API key។ ដាក់ key ក្នុង MY_KEY ជាមុន។"
        return

    fast = speed.startswith("⚡")
    models = FAST_MODELS if fast else DEEP_MODELS

    contents = []
    for h in history[-6:]:                      # ចងចាំតែ 6 សារចុងក្រោយ ដើម្បីលឿន
        c = h.get("content")
        if isinstance(c, str) and c.strip():
            role = "user" if h["role"] == "user" else "model"
            contents.append(types.Content(role=role, parts=[types.Part.from_text(text=c)]))

    parts = []
    for f in message.get("files", []):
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
            buf = []
            try:
                cfg = make_config(model_name, fast, use_python)
                for chunk in client.models.generate_content_stream(
                    model=model_name, contents=contents, config=cfg
                ):
                    add_chunk(chunk, buf)
                    shown = "".join(buf).strip()
                    if shown:
                        yield shown
                if buf:
                    return
                last_err = "មិនមានចម្លើយ"
            except Exception as e:
                last_err = e
                msg = str(e)
                if buf:                       # មានចម្លើយខ្លះហើយ ទុកវាចោល កុំលុប
                    return
                if "503" in msg or "429" in msg:
                    time.sleep(1.5)
                    continue
                break                         # error ផ្សេង → model បន្ទាប់

    yield f"❌ មានបញ្ហា៖ {last_err}"


chatbot = gr.Chatbot(height=520, latex_delimiters=latex_delimiters)

demo = gr.ChatInterface(
    fn=solve,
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
    ],
    title="⚡ AI Math Solver (Fast)",
    description="ដោះស្រាយលំហាត់លឿន ចម្លើយចេញបន្តិចម្តងៗ",
)

if __name__ == "__main__":
    local_ip = get_local_ip()
    print("Starting Gradio server...")
    print(f"👉 PC:    http://127.0.0.1:{PORT}")
    print(f"👉 Phone: http://{local_ip}:{PORT}")
    demo.launch(server_name="0.0.0.0", server_port=PORT)
