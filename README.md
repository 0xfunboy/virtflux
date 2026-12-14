<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=gradient&customColorList=6,11,20&height=160&section=header&text=virtflux&fontSize=60&fontColor=fff&animation=fadeIn&fontAlignY=38&desc=Virtflux%20is%20an%20alpha-stage%20AI%20project%20that%20provides%20Image%20Analysis%2C%20Image...&descAlignY=60&descSize=14" width="100%"/>

<img src="https://skillicons.dev/icons?i=py,html,fastapi&theme=dark" alt="Tech stack"/>

</div>

# **Virtflux (Alpha 0.01t)**
**Owner:** [0xfunboy](https://github.com/0xfunboy)

## **Overview**

Virtflux is an experimental Python app for image analysis, image generation
and speech synthesis. The [FastAPI server](scripts/api_server.py) exposes
three model workflows.

| Request | Model options | Result |
| --- | --- | --- |
| `POST /analyze` | `blip-large`, `opt-2.7b` (BLIP-2), `donut-base` | Image caption or document text. Donut requires a task prompt. |
| `POST /generate` | `sd21`, `flux`, `dreamlike` | PNG from Stable Diffusion 2.1, FLUX.1 Schnell or Dreamlike Photoreal 2.0 |
| `GET /tts` | Kokoro | WAV by default, or MP3 with `fmt=mp3` and FFmpeg installed |

The [static frontend](frontend/index.html) and the API run on separate
ports. Generated files go to `outputs/` and `outputs/tts/`. The server
publishes those directories under `/files`.

## **Project Structure**

```text
virtflux/
├── frontend/            # Static interface
├── scripts/
│   ├── api_server.py    # FastAPI routes and model loaders
│   └── test/            # Individual pipeline experiments
└── outputs/             # Created as needed
    └── tts/             # Generated audio
```

---

## **Installation**
### **1. Clone the Repository**
```bash
git clone https://github.com/0xfunboy/virtflux.git
cd virtflux
```

### **2. Create and Activate a Virtual Environment**
```bash
python3 -m venv venv
source venv/bin/activate  # On Windows use `venv\Scripts\activate`
```

### **3. Install Dependencies**
```bash
pip install --upgrade pip
pip install torch torchvision torchaudio --extra-index-url https://download.pytorch.org/whl/cu118
pip install diffusers transformers accelerate xformers fastapi uvicorn pillow
pip install python-dotenv python-multipart psutil numpy soundfile pydub 'kokoro>=0.8.4'
```

### **4. Create a `.env` File**
Create a local `.env` in the repository root. Set `PUBLIC_IP=127.0.0.1`,
`API_PORT=2727` and `FRONTEND_PORT=2080`. Use a dedicated local test value
for `API_TOKEN`. Keep any model access credentials private.

> **Local development only.** The frontend receives the API token from
> `/config`. Keep the service on loopback and use non-sensitive test files.

---

## **Running the Application**

Start the API from the repository root. Invoking Uvicorn directly avoids the
script’s built-in port cleanup, which can stop existing processes.

```bash
python3 -m uvicorn scripts.api_server:app --host 127.0.0.1 --port 2727
```

Open [the API documentation](http://127.0.0.1:2727/docs) to inspect request
fields. For the optional frontend, use a second terminal at the repository root.

```bash
python3 -m http.server 2080 --bind 127.0.0.1 --directory frontend
```

Open [the browser interface](http://127.0.0.1:2080/).

---

## **License**
Previously released GPL-covered code retains its **GPL v3.0** permissions. See the [GPL text](LICENSES/GPL-3.0.txt) and [LICENSING.md](LICENSING.md) for the separate, limited scope of the non-commercial document.

---
## **Contributing**
1. Fork this repository.
2. Create a feature branch:
   ```bash
   git checkout -b feature/my-feature
   ```
3. Commit your changes:
   ```bash
   git commit -m 'Add new feature'
   ```
4. Push to the branch:
   ```bash
   git push origin feature/my-feature
   ```
5. Open a Pull Request.

---
## **Notes**
- **This is an alpha release.** Use with caution in production environments.
- Report issues and contribute via [GitHub Issues](https://github.com/0xfunboy/virtflux/issues).
