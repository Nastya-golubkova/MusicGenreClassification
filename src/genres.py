"""Subgenre -> macro-genre map for the Spotify tracks dataset.

Every label in the raw file must appear either in MACRO_GENRES or in
DROPPED_GENRES. prepare.py refuses to run if a label is missing, so a new
export of the CSV cannot silently change the target.
"""

# Mood, activity, audience, or soundtrack labels. They are not macro-genres
# and would smear class boundaries if folded into a neighbour.
DROPPED_GENRES: frozenset[str] = frozenset(
    {
        "sad",
        "happy",
        "chill",
        "study",
        "sleep",
        "party",
        "romance",
        "comedy",
        "kids",
        "children",
        "disney",
        "anime",
        "pop-film",
        # Playlist / texture tags, not a genre family.
        "groove",
        "guitar",
        "show-tunes",
    }
)

# j-rock is rock; the written plan omitted it, but the file contains it.
# Geographic pop catalogues (k-pop, j-pop, cantopop, ...) stay in pop:
# these 15 acoustic columns do not support a separate regional class.
MACRO_GENRES: dict[str, str] = {
    # rock_metal
    "rock": "rock_metal",
    "alt-rock": "rock_metal",
    "alternative": "rock_metal",
    "hard-rock": "rock_metal",
    "punk": "rock_metal",
    "punk-rock": "rock_metal",
    "grunge": "rock_metal",
    "emo": "rock_metal",
    "psych-rock": "rock_metal",
    "rock-n-roll": "rock_metal",
    "rockabilly": "rock_metal",
    "j-rock": "rock_metal",
    "metal": "rock_metal",
    "heavy-metal": "rock_metal",
    "death-metal": "rock_metal",
    "black-metal": "rock_metal",
    "metalcore": "rock_metal",
    "grindcore": "rock_metal",
    "hardcore": "rock_metal",
    "industrial": "rock_metal",
    "goth": "rock_metal",
    # electronic
    "edm": "electronic",
    "electro": "electronic",
    "electronic": "electronic",
    "house": "electronic",
    "deep-house": "electronic",
    "progressive-house": "electronic",
    "chicago-house": "electronic",
    "techno": "electronic",
    "minimal-techno": "electronic",
    "detroit-techno": "electronic",
    "trance": "electronic",
    "dubstep": "electronic",
    "drum-and-bass": "electronic",
    "hardstyle": "electronic",
    "breakbeat": "electronic",
    "club": "electronic",
    "dance": "electronic",
    "disco": "electronic",
    "idm": "electronic",
    "garage": "electronic",
    "dub": "electronic",
    "j-dance": "electronic",
    # pop, including regional pop catalogues
    "pop": "pop",
    "indie": "pop",
    "indie-pop": "pop",
    "power-pop": "pop",
    "synth-pop": "pop",
    "k-pop": "pop",
    "j-pop": "pop",
    "j-idol": "pop",
    "cantopop": "pop",
    "mandopop": "pop",
    "british": "pop",
    "swedish": "pop",
    "german": "pop",
    "french": "pop",
    "spanish": "pop",
    "malay": "pop",
    "turkish": "pop",
    # hiphop_soul
    "hip-hop": "hiphop_soul",
    "r-n-b": "hiphop_soul",
    "soul": "hiphop_soul",
    "funk": "hiphop_soul",
    "trip-hop": "hiphop_soul",
    # jazz_blues
    "jazz": "jazz_blues",
    "blues": "jazz_blues",
    "gospel": "jazz_blues",
    # folk_country
    "folk": "folk_country",
    "country": "folk_country",
    "bluegrass": "folk_country",
    "honky-tonk": "folk_country",
    "singer-songwriter": "folk_country",
    "songwriter": "folk_country",
    "acoustic": "folk_country",
    # latin
    "latin": "latin",
    "latino": "latin",
    "salsa": "latin",
    "samba": "latin",
    "brazil": "latin",
    "sertanejo": "latin",
    "pagode": "latin",
    "forro": "latin",
    "mpb": "latin",
    "tango": "latin",
    "reggaeton": "latin",
    # world
    "world-music": "world",
    "afrobeat": "world",
    "indian": "world",
    "iranian": "world",
    "reggae": "world",
    "dancehall": "world",
    "ska": "world",
    # classical
    "classical": "classical",
    "opera": "classical",
    "piano": "classical",
    "new-age": "classical",
    "ambient": "classical",
}

MACRO_ORDER: list[str] = [
    "rock_metal",
    "electronic",
    "pop",
    "hiphop_soul",
    "jazz_blues",
    "folk_country",
    "latin",
    "world",
    "classical",
]


def macro_genre(subgenre: str) -> str | None:
    """Return the macro label, or None when the subgenre is intentionally dropped."""
    if subgenre in DROPPED_GENRES:
        return None
    try:
        return MACRO_GENRES[subgenre]
    except KeyError as exc:
        raise KeyError(
            f"Subgenre {subgenre!r} is neither mapped nor listed as dropped. "
            "Add it to MACRO_GENRES or DROPPED_GENRES in src/genres.py."
        ) from exc
