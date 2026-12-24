# recommending songs based on emotion
# two ways: files in songs folder (name should have emotion, ex happy.mp3)
# and the list in data/sample_songs.csv

import csv
import random
import re
from pathlib import Path
from urllib.parse import quote_plus

from .config import EMOTIONS, normalise_emotion

AUDIO_EXTENSIONS = {".mp3", ".wav", ".ogg", ".m4a", ".flac"}


class Song:
    def __init__(self, title, artist, emotion, genre="", source=""):
        self.title = title
        self.artist = artist
        self.emotion = emotion
        self.genre = genre
        self.source = source   # local file path or youtube link

    @property
    def is_local_file(self):
        return bool(self.source) and not self.source.startswith(("http://", "https://"))

    def youtube_search_url(self):
        query = quote_plus(f"{self.title} {self.artist}".strip())
        return f"https://www.youtube.com/results?search_query={query}"


def load_songs_csv(csv_path):
    # read sample_songs.csv file, columns: title, artist, emotion, genre, source
    path = Path(csv_path)
    songs = []
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        required = {"title", "artist", "emotion"}
        if reader.fieldnames is None or not required.issubset(
                {name.strip().lower() for name in reader.fieldnames}):
            raise ValueError(
                f"{path} must have columns: title, artist, emotion[, genre, source]")

        for row in reader:
            row = {k.strip().lower(): (v or "").strip() for k, v in row.items()}
            if not row["title"]:
                continue
            song = Song(title=row["title"], artist=row["artist"],
                        emotion=normalise_emotion(row["emotion"]),
                        genre=row.get("genre", ""), source=row.get("source", ""))
            songs.append(song)
    return songs


def recommend(songs, emotion, limit=None, shuffle=False, seed=None):
    # pick songs which match given emotion
    label = normalise_emotion(emotion)
    matches = [song for song in songs if song.emotion == label]
    if shuffle:
        matches = list(matches)
        random.Random(seed).shuffle(matches)
    if limit is not None:
        matches = matches[:limit]
    return matches


def filename_matches_emotion(filename, emotion):
    # check emotion name is there in file name
    # unhappy.mp3 should not match happy, so we split name into words
    stem = Path(filename).stem.lower()
    words = re.split(r"[^a-z]+", stem)
    return emotion in words


def scan_songs_folder(songs_dir, emotion):
    # search songs folder for audio files with emotion name
    label = normalise_emotion(emotion)
    folder = Path(songs_dir)
    if not folder.is_dir():
        return []

    found = []
    for path in sorted(folder.rglob("*")):
        if path.is_file() and path.suffix.lower() in AUDIO_EXTENSIONS:
            if filename_matches_emotion(path.name, label):
                found.append(Song(title=path.stem, artist="Local file",
                                  emotion=label, genre="local", source=str(path)))
    return found


def recommend_for_emotion(emotion, songs_csv=None, songs_dir=None, limit=None):
    # local files first, then csv songs
    label = normalise_emotion(emotion)
    results = []
    if songs_dir is not None:
        results.extend(scan_songs_folder(songs_dir, label))
    if songs_csv is not None and Path(songs_csv).is_file():
        results.extend(recommend(load_songs_csv(songs_csv), label))
    if limit is not None:
        results = results[:limit]
    return results


def emotions_with_songs(songs):
    # count how many songs are there for each emotion
    counts = {emotion: 0 for emotion in EMOTIONS}
    for song in songs:
        counts[song.emotion] += 1
    return counts
