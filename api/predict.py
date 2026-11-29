"""Vercel endpoint for one-image, stateless model inference."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app import Handler as AppHandler


class handler(AppHandler):
    def do_POST(self):
        self.path = "/api/predict"
        super().do_POST()
