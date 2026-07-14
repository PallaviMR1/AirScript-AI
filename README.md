# AirScript AI

Write in the air with a raised index finger. Raise the middle finger alongside
the index finger to pause or finish the current stroke.

## Setup

Use Python 3.10 or 3.11, then create a fresh environment. The checked-in
`.venv` is machine-specific and must not be copied between Python installs.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python app.py
```

On Windows, install the [Tesseract OCR application](https://github.com/UB-Mannheim/tesseract/wiki)
to enable text recognition. Exporting and drawing still work without it. Set
`GEMINI_API_KEY` (or `GOOGLE_API_KEY`) only if AI post-correction is wanted;
local cleanup is used when it is absent. The HUD confirms whether Gemini is
active. Press `s` after writing: it creates corrected-text TXT/PDF/DOCX files
and PNG/PDF/DOCX copies of the handwritten ink under `outputs/`.

## Controls

`q` / `Esc` quit, `c` clear, `z` undo, `y` redo, `t` change theme, `h` toggle
the HUD, `v` toggle camera preview, `s` recognize and export text, and `p`
write a performance log. Raise only the index finger to produce red-cursor
ink. Raise the index and middle fingers together to stop the stroke and return
to the green hover cursor.

Keep the AirScript window selected before pressing a shortcut. The persistent
bottom strip shows the controls, and every action displays a brief confirmation.
