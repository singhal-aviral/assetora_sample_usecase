#!/usr/bin/env bash
# One command to run the whole thing: ./run.sh
set -e
cd "$(dirname "$0")"

# 1. make a virtualenv the first time
if [ ! -d ".venv" ]; then
  echo "→ creating virtualenv..."
  python3 -m venv .venv
fi
source .venv/bin/activate

# 2. install deps (quiet; only does real work the first time)
echo "→ installing dependencies..."
pip install -q --disable-pip-version-check -r requirements.txt

# 3. check for a key
if [ ! -f ".env" ]; then
  echo ""
  echo "⚠  No .env file found. Run:  cp .env.example .env"
  echo "   then paste a GROQ_API_KEY or GEMINI_API_KEY into it."
  echo ""
  exit 1
fi

# 4. go
echo "→ starting on http://localhost:4455  (Ctrl+C to stop)"
python app.py
