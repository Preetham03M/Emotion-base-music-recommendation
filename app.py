# main file to run the project
# python app.py --gui                 -> open desktop window
# python app.py --gui --demo          -> window, select emotion manually
# python app.py --demo --emotion sad  -> just print songs in terminal
# python app.py --image face.jpg      -> predict emotion from a photo

import sys
from pathlib import Path

# our code is inside src folder, so add it to path first
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from emotion_music.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
