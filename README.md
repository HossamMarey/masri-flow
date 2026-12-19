# Masri Flow — Egyptian Arabic Voice Dictation for Windows

[![Tests](https://github.com/HossamMarey/masri-flow/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/HossamMarey/masri-flow/actions/workflows/tests.yml) [![Latest release](https://img.shields.io/github/v/release/HossamMarey/masri-flow?include_prereleases)](https://github.com/HossamMarey/masri-flow/releases/latest) [![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Hold a key, speak Egyptian Arabic (mixed with English if you like), let go, and the text is typed wherever your cursor is, in any Windows app.**

Masri Flow is built for the way Egyptians actually talk: Egyptian Arabic with English words and whole English sentences mixed in. English terms stay in Latin letters (`الـ client`, not `الكلاينت`), numbers come out as digits, filler sounds are removed, and your words are never translated or rephrased.

### Two modes
- **☁ Cloud (default):** audio goes to Google Gemini (`gemini-3.5-flash-lite`, standard API), which transcribes and cleans it up in one request, typically in about a second. Before upload, silence is trimmed on your machine with Silero VAD (Gemini bills audio by the second) and the audio is compressed to Ogg/Opus at 24 kbps (MP3 fallback). Needs internet and a free [Gemini API key](https://aistudio.google.com/apikey).
- **💻 Local (offline):** an Egyptian-tuned Whisper model runs on your machine through faster-whisper, on an NVIDIA GPU or the CPU, and audio never leaves your computer. An optional "Enhance text with Cloud AI" switch sends **text only** to an LLM to fix English terms, numbers and punctuation.

### Features
- On-demand model manager: no models are bundled; download, cancel, resume, select and delete them from Settings. The CUDA runtime (cuBLAS/cuDNN) is downloaded on demand too.
- Configurable dictation key, Left Ctrl by default: Ctrl, Alt, Shift (left or right), Caps Lock, F1–F12, mouse side buttons, or any key via "Detect key…". Hold-to-talk or press-to-toggle. Shortcuts like Ctrl+C keep working.
- Long recordings are transcribed in chunks while you're still talking.
- API keys are stored in Windows Credential Manager, never in plain files.
- Tray icon and a small floating pill above the taskbar. Starts automatically when you sign in to Windows (you can turn it off in Settings).

### Install
1. Download **MasriFlow-Setup-&lt;version&gt;.exe** from the [latest release](https://github.com/HossamMarey/masri-flow/releases/latest) and run it. It installs for your user only, so no admin rights are needed.
2. The installer isn't code-signed yet, so Windows SmartScreen may warn you: click **More info**, then **Run anyway**.
3. Masri Flow appears as a mic icon near the clock. Paste a Gemini API key (or pick Local mode), then hold **Left Ctrl** and talk.

Uninstall it from **Settings > Apps** in Windows.

### Run from source
Requires Windows 10/11 (x64), Python 3.11 or 3.12, and [uv](https://docs.astral.sh/uv/).
```powershell
git clone https://github.com/HossamMarey/masri-flow.git
cd masri-flow
uv run masri-flow
```
On first launch, paste a Gemini API key, or pick Local mode and download a model. Then hold **Left Ctrl** and talk. Run the tests with `uv run python -m pytest`.

### Build and release
- `packaging\build.ps1` builds `dist\MasriFlow\MasriFlow.exe` (PyInstaller) and `dist\MasriFlow-Setup-<version>.exe` (needs [Inno Setup 6](https://jrsoftware.org/isinfo.php)). Add `-SkipInstaller` to build only the app.
- The version lives only in `src/masri_flow/__init__.py`. To publish a release:
  ```powershell
  uv run python packaging/bump_version.py 0.4.1 --tag   # commits "Release v0.4.1" and tags v0.4.1
  git push origin main --follow-tags
  ```
  Pushing the tag runs the [Release workflow](.github/workflows/release.yml): it runs the tests, builds the installer on Windows and publishes it as a GitHub Release. Versions like `0.5.0b1` are published as pre-releases. You can also run the workflow by hand from the Actions tab to build an installer from any branch without publishing it.

Contributions and issues are welcome. The rest of this README is in Egyptian Arabic.

---

إملاء صوتي بالعامية المصرية (ومعاها إنجليزي) في أي برنامج على ويندوز. فيه وضعين تختار بينهم من الإعدادات.

## الوضعين

### ☁ Cloud — الوضع الافتراضي والمُقترح
الصوت بيروح لـ **Gemini 3.5 Flash-Lite** (`gemini-3.5-flash-lite`، عن طريق الـ Gemini API العادي مش الـ Live API)، وهو بيحوّله لنص وينضّفه في نفس الطلب: الكلمات الإنجليزي بحروف إنجليزي، والأرقام أرقام، وعلامات ترقيم، ومن غير تهتهة. **ومن غير ما يعيد صياغة كلامك ولا يرد على أسئلتك.**

قبل ما الصوت يترفع، بيحصل له تجهيز على جهازك:
1. **قص السكوت (Silero VAD):** السكتات الطويلة بتتقص، وأي سكتة أطول من ~0.35 ثانية بتتقصّر. لو مفيش كلام خالص، الطلب مبيتبعتش أصلاً. Gemini بيحاسب بالثانية، فده اللي بيوفّر الفلوس فعلاً.
2. **الضغط:** الصوت بيتضغط لـ **Ogg/Opus بـ 24 kbps، mono، 16 kHz**، يعني حوالي 3 KB في الثانية بدل 32 KB. لو Gemini رفض الـ Opus، البرنامج بيحوّل لـ **MP3 بـ 32 kbps** لوحده ويفتكر الاختيار ده.

محتاج نت ومفتاح Gemini، وتقدر تاخد مفتاح مجاني من [Google AI Studio](https://aistudio.google.com/apikey).

### 💻 Local (من غير نت)
التحويل بيحصل على جهازك بموديل Whisper مصري، والصوت مش بيخرج من الجهاز.
- خيار اختياري **"Enhance text with Cloud AI"**: بيبعت **النص بس** (مش الصوت) لـ Gemini، أو لأي مزوّد تاني، عشان يصلّح الكلمات الإنجليزي والأرقام وعلامات الترقيم. لو حصل أي فشل بيتلصق النص الخام.

## مدير الموديلز (مفيش موديلز جوه البرنامج)
مفيش ولا موديل متضمّن في البرنامج. من **Settings ← Mode ← Local** تقدر:
- **تحمّل** أي موديل وقت ما تحتاجه، بشريط تقدّم، وتقدر **تلغي** التحميل وتكمّله بعدين من نفس المكان.
- **تختار** الموديل اللي هيشتغل.
- **تمسح** أي موديل عشان تفضّي مساحة.

| الموديل | الدقة | السرعة | الحجم |
|---|---|---|---|
| `turbo-egy` *(المُقترح)* | عالية جداً | سريع على الـ GPU | 776 MB |
| `turbo-codeswitch` | عالية جداً (الأحسن مع الإنجليزي) | سريع على الـ GPU | 1.5 GB |
| `medium-egy` | عالية | متوسط | 1.4 GB |
| `small-egy` | كويسة | الأسرع، ومناسب للـ CPU | 461 MB |

**الـ GPU runtime:** مكتبات NVIDIA CUDA (cuBLAS و cuDNN) حجمها ~1.8 GB، فهي كمان مش جوه البرنامج. لو اخترت GPU في الوضع المحلي، بتتحمّل مرة واحدة (~1.2 GB) من نفس الشاشة، وفيها إلغاء واستكمال برضه. من غيرها الموديلز بتشتغل على الـ CPU.

## التسطيب
نزّل **MasriFlow-Setup** من [آخر Release](https://github.com/HossamMarey/masri-flow/releases/latest) وشغّله. بيتسطب لحسابك بس، فمش محتاج صلاحيات Admin. لو ويندوز طلّع تحذير SmartScreen، دوس **More info** وبعدين **Run anyway**، لأن البرنامج لسه مش موقّع رقمياً.

البرنامج بيفتح لوحده كل ما تفتح الجهاز، كأيقونة مايك جنب الساعة. تقدر تقفل ده من **Settings ← Dictation ← App Preferences ← Start Masri Flow when I sign in to Windows**.

## التشغيل من الكود
اضغط مرتين على `run.bat`، أو من التيرمينال:
```powershell
git clone https://github.com/HossamMarey/masri-flow.git
cd masri-flow
uv run masri-flow
```
أول مرة هتظهر لك شاشة ترحيب: يا تحط مفتاح Gemini وتبدأ على طول، يا تختار Local وتحمّل موديل.

## التحكم
- **التسجيل:** اضغط وخليك ضاغط على **`Left Ctrl`** واتكلم، والكلام هيتكتب مكان المؤشر. أو دوس على الـ Pill الصغيرة اللي فوق الـ Taskbar.
- **تغيير الزرار:** من Settings ← **Dictation** ← **Dictation key**. فيه Left/Right Ctrl و Alt و Shift، و Caps Lock و Scroll Lock و Num Lock و Pause و Insert وزرار الـ Menu، و F1–F12، وزراير الماوس الجانبية (Back/Forward). ولو عايز أي زرار تاني دوس **Detect key…** واضغطه.
  - Ctrl و Alt و Shift: لازم تفضل ضاغط عليهم لحظة صغيرة (ثلث ثانية) عشان التسجيل يبدأ، والاختصارات زي Ctrl+C بتفضل شغالة عادي ومش بتشغّل التسجيل.
  - باقي الزراير (زي Caps Lock أو زراير الماوس) بيبطلوا يعملوا شغلهم العادي طول ما هما زرار التسجيل.
  - زراير الكتابة (الحروف والأرقام والـ Space والـ Enter...) مش مسموح بيها.
- **الإعدادات:** من أيقونة المايك جنب الساعة ← **Settings…**، أو كليك يمين على الـ Pill.
- **من الـ Tray:** تبدّل بين Cloud والموديلز المحلية، وتغيّر وضع التسجيل، وتشغّل أو توقف "Enhance"، وتنسخ آخر نص.

## أماكن الملفات
- الإعدادات واللوجات: `%APPDATA%\MasriFlow\`
- الموديلز: `%LOCALAPPDATA%\MasriFlow\models` (تقدر تغيّرها). الموديلز اللي اتحمّلت قبل كده في `models_cache` البرنامج بيتعرّف عليها.
- الـ GPU runtime: `%LOCALAPPDATA%\MasriFlow\gpu-runtime`
- مفاتيح الـ API: في **Windows Credential Manager**. ولو مفيش مفتاح متسجّل، البرنامج بيقرا `GEMINI_API_KEY` أو `GOOGLE_API_KEY`.

## التسجيلات الطويلة
لو التسجيل عدّى 5 ثواني وسكتّ شوية، الجزء ده بيتبعت يتحوّل وانت لسه بتتكلم (في الوضعين)، وكل جزء بياخد معاه نص الجزء اللي قبله عشان الجملة تتكمّل صح. لما تسيب الزرار، الأجزاء بتتلصق بالترتيب.

## مزوّدين تانيين للـ Enhance (اختياري)
Gemini بيشتغل من Python على طول. لو عايز Anthropic أو OpenAI أو Groq أو OpenRouter/Ollama، دول بيشتغلوا عن طريق Sidecar بـ Node (`llm-sidecar/`، Vercel AI SDK)، ومحتاج تعمل مرة واحدة:
```powershell
cd llm-sidecar; npm install
```

## للمطوّرين: مكتبات CUDA من pip
```powershell
uv sync --extra gpu   # بدل ما تحمّل الـ GPU runtime من جوه البرنامج
```

## الاختبارات
```powershell
uv run python -m pytest
```

## License
MIT. See [LICENSE](LICENSE).
