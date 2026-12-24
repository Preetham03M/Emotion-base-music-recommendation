# playing the song
# local mp3 file will play with playsound library
# sample songs are youtube search links, those will open in browser

import webbrowser
from pathlib import Path


class PlaybackUnavailable(RuntimeError):
    pass


def play_song(song):
    if song.is_local_file:
        path = Path(song.source)
        if not path.is_file():
            raise PlaybackUnavailable(f"Song file not found: {path}")
        try:
            from playsound import playsound
        except ImportError as exc:
            raise PlaybackUnavailable(
                "The 'playsound' package is not installed "
                "(pip install playsound==1.2.2), so local playback is "
                f"unavailable. File: {path}") from exc
        playsound(str(path))   # this blocks, so gui calls it in a thread
        return f"Played local file: {path.name}"

    # not a local file, open link in browser
    if song.source.startswith(("http://", "https://")):
        url = song.source
    else:
        url = song.youtube_search_url()
    webbrowser.open(url)
    return f"Opened in browser: {url}"
