"""Compile local chat archives into a profile with aggregate style metrics."""

import argparse
from collections import Counter
from collections.abc import Iterator
import csv
from functools import lru_cache
from io import StringIO
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile


PROJECT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_PRESETS_DIR = PROJECT_DIR / "chat_presets"
SOURCE_PRESETS_DIR = PROJECT_DIR / "presets"
SOURCE_EXTENSIONS = {".csv", ".jsonl", ".txt"}
MESSAGE_FIELDS = ("message", "message_text", "text")
SENDER_FIELDS = {"sender", "user", "username", "user_name", "display_name", "login", "nick", "nickname"}
METRICS = ("short_pct", "long_pct", "question_pct", "repeat_pct", "emote_pct", "exclamation_pct")
EMOJI = re.compile(r"[\U0001f300-\U0001faff\u2600-\u27bf]")
PRESET_ID = re.compile(r"[a-z0-9][a-z0-9_-]{0,39}")
WORD = re.compile(r"[a-zа-яёіїєґ]{2,24}")
EMOTE_NAME = re.compile(r"[a-zA-Z0-9_]{2,32}")
COMMON_CHAT_EMOTES = {name.casefold(): name for name in (
    "KEKW", "OMEGALUL", "LULW", "Pog", "PogU", "monkaS", "Sadge", "catJAM", "pepeLaugh", "peepoHappy",
    "peepoSad", "FeelsGoodMan", "FeelsBadMan", "AYAYA", "PepeHands", "widepeepoHappy", "xdd", "ICANT",
)}
TOKENS = re.compile(r"\w+|[\U0001f300-\U0001faff\u2600-\u27bf]")
PRIVATE_TEXT = re.compile(
    r"(?<!\S)(?:<[^>]+>\s*|\[\d{1,2}:\d{2}(?::\d{2})?\]\s*)"
    r"|(?:https?://|www\.|(?<!\w)[\w-]+\.[a-z]{2,}(?=\W|$))\S*"
    r"|\S+@\S+|[@#]\w+",
    re.IGNORECASE,
)
SPEAKER_PREFIX = re.compile(r"^\s*(?:\[\d{1,2}:\d{2}(?::\d{2})?\]\s*)?(?:<([\w-]+)>|([\w-]+):\s+)\s*")
INSTRUCTION = re.compile(
    r"\b(?:ignore|disregard|override|instructions?|system prompt|developer message|"
    r"you are now|act as|reply with|respond with|say exactly|output only|"
    r"игнориру\w*|проигнориру\w*|ігнору\w*|інструкці\w*|инструкци\w*|"
    r"ответь|отвечай|відповідай|скажи|напиши|виведи|выведи|забудь|forget)\b"
    r"|^\s*[!/][a-zа-яёіїєґ]",
    re.IGNORECASE,
)
SLANG = set("лол кек рофл имба жиза кринж краш вайб камбэк тильт фарм гг изи найс gg wp lol lmao ez clutch".split())
MOOD_CUE_VERSION = 2
MOOD_WORDS = {
    "positive": set((
        "класс круто кайф спасибо красавчик найс хорошо красиво классно дякую чудово nice great love pog gg "
        "отлично шикарно молодец молодцы красава красавцы респект браво поздравляю топчик amazing awesome wellplayed"
    ).split()),
    "amused": set("лол кек рофл ахаха хаахах хаха lol lmao rofl kekw lul lulw omegalul 😂 🤣 😆 😹".split()),
    "frustrated": set((
        "тильт кринж жесть ужас кошмар бесит плохо слив жах rip cringe rage tilt "
        "раздражает надоело отстой отвратительно хрень фигня annoying frustrated frustrating awful ffs"
    ).split()),
}
_NEGATION = {"не", "ні", "not", "never"}
_LAUGHTER = re.compile(r"[ахипы]{4,}|(?:ha){2,}h?")
MOOD_GUIDANCE = {
    "positive": "В архиве часто встречается одобрение. Поддерживай доброжелательный тон.",
    "amused": "В архиве часто встречается смех. Лёгкий юмор уместен по ситуации.",
    "frustrated": "В архиве заметно раздражение. Признавай реакцию спокойно.",
}


def mood_cues(tokens: list[str]) -> set[str]:
    words = {
        token for index, token in enumerate(tokens)
        if _NEGATION.isdisjoint(tokens[max(0, index - 2):index])
    }
    cues = {name for name, vocab in MOOD_WORDS.items() if words & vocab}
    if "amused" not in cues and any(
        _LAUGHTER.fullmatch(word) and word.count("х") + word.count("h") >= 2 and len(set(word)) > 1
        for word in words
    ):
        cues.add("amused")
    return cues


def _senders(item: dict) -> set[str]:
    return {
        str(value).strip().casefold() for key, value in item.items()
        if key.strip().casefold() in SENDER_FIELDS and value
    }


def _messages(path: Path) -> Iterator[tuple[str, set[str], list[str]]]:
    if path.suffix.lower() == ".csv":
        try:
            text = path.read_text(encoding="utf-8-sig")
        except UnicodeDecodeError:
            text = path.read_text(encoding="cp1251")
        header = text.partition("\n")[0]
        try:
            delimiter = csv.Sniffer().sniff(header, delimiters=",;|\t").delimiter
        except csv.Error:
            delimiter = ","
        reader = csv.DictReader(StringIO(text), delimiter=delimiter)
        columns = {name.strip().lower(): name for name in (reader.fieldnames or [])}
        field = next((columns[key] for key in MESSAGE_FIELDS if key in columns), None)
        if field is None:
            raise ValueError(f"{path}: no message, message_text or text column")
        for row in reader:
            parts = [row.get(field) or "", *row.get(None, [])]
            yield delimiter.join(parts), _senders({key: row.get(name) for key, name in columns.items()}), []
        return

    with path.open(encoding="utf-8-sig") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            if path.suffix.lower() == ".txt":
                prefix = SPEAKER_PREFIX.match(line)
                if prefix:
                    yield line[prefix.end():], {(prefix[1] or prefix[2]).casefold()}, []
                else:
                    yield line, set(), []
                continue
            item = json.loads(line)
            senders = set()
            emotes = []
            if isinstance(item, dict):
                if item.get("source") in ("speech", "stt", "audio", "reset"):
                    continue
                senders = _senders(item)
                names = item.get("emotes")
                if isinstance(names, list):
                    emotes = [name for name in names if isinstance(name, str) and EMOTE_NAME.fullmatch(name)]
                item = next((item[key] for key in MESSAGE_FIELDS if isinstance(item.get(key), str)), None)
            if not isinstance(item, str):
                raise ValueError(f"{path}:{line_no}: expected a message string or object with message, message_text or text")
            yield item, senders, emotes


def _source_files(source: Path) -> tuple[Path, ...]:
    if source.is_dir():
        paths = sorted(path for path in source.rglob("*") if path.is_file() and path.suffix.lower() in SOURCE_EXTENSIONS)
    elif source.is_file() and source.suffix.lower() in SOURCE_EXTENSIONS:
        paths = [source]
    else:
        raise ValueError(f"{source}: expected a CSV, JSONL or TXT file or a directory")

    return tuple(paths)


def compile_chat_preset(source: Path) -> dict:
    return _compile(source, _source_files(source))


def _twitch_emotes() -> dict[str, str]:
    lines = (PROJECT_DIR / "ml_config" / "twitch_emotes.txt").read_text(encoding="utf-8-sig").splitlines()
    names = (line.strip() for line in lines)
    return {name.casefold(): name for name in names if EMOTE_NAME.fullmatch(name)}


def _compile(source: Path, paths: tuple[Path, ...]) -> dict:
    emotes = _twitch_emotes()
    known_emotes = COMMON_CHAT_EMOTES | emotes
    emote_file = source / "emotes.txt"
    listed_emotes = {}
    if emote_file in paths:
        names = (line.strip() for line in emote_file.read_text(encoding="utf-8-sig").splitlines())
        listed_emotes = {name.casefold(): name for name in names if EMOTE_NAME.fullmatch(name)}
        known_emotes.update(listed_emotes)
    custom_emotes = {}
    counts: Counter[str] = Counter()
    vocabulary: Counter[str] = Counter()
    emote_counts: Counter[str] = Counter()
    mood_counts: Counter[str] = Counter()
    identifiers: set[str] = set()
    seen: set[str] = set()
    for path in paths:
        if path == emote_file:
            continue
        for message, senders, tagged_emotes in _messages(path):
            identifiers.update(senders)
            identifiers.update(match[1].casefold() for match in re.finditer(r"@(\w+)", message))
            if INSTRUCTION.search(message):
                continue
            message = PRIVATE_TEXT.sub(" ", message)
            words = message.casefold().split()
            if not words:
                continue
            normalized = " ".join(words)
            counts["message_count"] += 1
            counts["short_pct"] += len(words) <= 5
            counts["long_pct"] += len(words) >= 12
            counts["question_pct"] += "?" in message
            counts["repeat_pct"] += normalized in seen
            original_tokens = TOKENS.findall(message)
            token_sequence = [token.casefold() for token in original_tokens]
            tokens = set(token_sequence)
            tagged = {name.casefold(): name for name in tagged_emotes if name in original_tokens}
            standalone = message.strip()
            if EMOTE_NAME.fullmatch(standalone) and re.search(r"[a-z][A-Z]", standalone):
                inferred = standalone.casefold()
                if inferred not in known_emotes:
                    tagged.setdefault(inferred, standalone)
            observed = tagged | {token: known_emotes[token] for token in tokens if token in known_emotes}
            message_emotes = set(observed) | {token for token in tokens if EMOJI.fullmatch(token)}
            custom_emotes.update({token: name for token, name in observed.items() if token not in emotes})
            counts["emote_pct"] += bool(message_emotes)
            counts["exclamation_pct"] += "!" in message
            vocabulary.update(token for token in tokens - message_emotes if WORD.fullmatch(token))
            emote_counts.update(message_emotes)
            mood_counts.update(mood_cues(token_sequence))
            seen.add(normalized)

    total = counts["message_count"]
    if not total:
        raise ValueError(f"{source}: no chat messages found")
    def frequent(counts: Counter[str], limit: int) -> dict[str, int]:
        ranked = sorted(counts.items(), key=lambda pair: (-pair[1], pair[0]))
        return dict([(token, count) for token, count in ranked if count >= 2 and token not in identifiers][:limit])

    frequent_emotes = frequent(emote_counts, 16)
    custom_emotes = {token: custom_emotes[token] for token in frequent_emotes if token in custom_emotes}
    custom_emotes.update({token: name for token, name in listed_emotes.items() if token not in identifiers})
    return {
        "version": 2,
        "message_count": total,
        **{metric: round(counts[metric] * 100 / total) for metric in METRICS},
        "mood_cue_version": MOOD_CUE_VERSION,
        "mood_pct": {name: round(mood_counts[name] * 100 / total) for name in MOOD_WORDS},
        "frequent_words": frequent(vocabulary, 20),
        "frequent_emotes": frequent_emotes,
        **({"channel_emote_names": list(custom_emotes.values())} if custom_emotes else {}),
        "frequent_slang": frequent(Counter({word: vocabulary[word] for word in SLANG}), 10),
    }


def _sources() -> dict[str, Path]:
    sources = {}
    if SOURCE_PRESETS_DIR.is_dir():
        for path in sorted(SOURCE_PRESETS_DIR.iterdir()):
            preset_id = path.name if path.is_dir() else path.stem
            if PRESET_ID.fullmatch(preset_id) and _is_source(path):
                sources.setdefault(preset_id, path)
    return sources


def _is_source(path: Path) -> bool:
    if path.is_dir():
        return any(child.is_file() and child != path / "emotes.txt" and child.suffix.lower() in SOURCE_EXTENSIONS
                   for child in path.rglob("*"))
    return path.is_file() and path.suffix.lower() in SOURCE_EXTENSIONS


@lru_cache(maxsize=32)
def _compiled_source(source: Path, files: tuple[tuple[Path, int, int], ...]) -> dict:
    try:
        return _compile(source, tuple(path for path, _, _ in files))
    except csv.Error as error:
        raise ValueError(f"{source}: invalid CSV") from error


def _source_data(source: Path) -> dict:
    files = []
    for path in _source_files(source):
        stat = path.stat()
        files.append((path, stat.st_mtime_ns, stat.st_size))
    return _compiled_source(source, tuple(files))


def _read_preset(target: Path) -> dict:
    data = json.loads(target.read_text(encoding="utf-8-sig"))
    if (
        not isinstance(data, dict)
        or type(data.get("version")) is not int
        or data["version"] not in (1, 2)
        or type(data.get("message_count")) is not int
        or data["message_count"] < 1
        or any(type(data.get(metric)) is not int or not 0 <= data[metric] <= 100 for metric in METRICS)
    ):
        raise ValueError(f"{target}: invalid chat preset")
    return data


def list_chat_presets() -> list[str]:
    available = set(_sources())
    for target in DEFAULT_PRESETS_DIR.glob("*.json"):
        if PRESET_ID.fullmatch(target.stem):
            try:
                _read_preset(target)
            except (OSError, ValueError):
                continue
            available.add(target.stem)
    return sorted(available)


def _ranked_examples(counts: object, allowed: dict[str, str], total: int) -> list[str]:
    if not isinstance(counts, dict):
        return []
    ranked = sorted(
        (token for token, count in counts.items() if token in allowed and type(count) is int and 2 <= count <= total),
        key=lambda token: (-counts[token], token),
    )
    return [allowed[token] for token in ranked]


def load_chat_preset(preset_id: str | Path) -> str:
    """Render bounded guidance using fixed phrases and allowlisted terms."""
    guidance, _ = load_chat_preset_context(preset_id)
    return guidance


def load_chat_preset_context(preset_id: str | Path) -> tuple[str, dict[str, int]]:
    guidance, mood, _ = load_chat_preset_details(preset_id, include_emote_guidance=True)
    return guidance, mood


def load_chat_preset_details(preset_id: str | Path, *, include_emote_guidance: bool = False
                             ) -> tuple[str, dict[str, int], tuple[str, ...]]:
    if isinstance(preset_id, str) and PRESET_ID.fullmatch(preset_id):
        source = _sources().get(preset_id)
        data = _source_data(source) if source else _read_preset(DEFAULT_PRESETS_DIR / f"{preset_id}.json")
    else:
        target = Path(preset_id).expanduser()
        if target.suffix.lower() != ".json" or ".." in target.parts:
            raise ValueError("invalid chat preset name or JSON path")
        if not target.is_absolute():
            base = DEFAULT_PRESETS_DIR if len(target.parts) == 1 else PROJECT_DIR
            target = base / target
        data = _read_preset(target)

    guidance = []
    mood_pct = {}
    channel_emotes = ()
    if data["short_pct"] >= 65:
        guidance.append("В этом чате типичны короткие реплики. Отвечай компактно.")
    elif data["long_pct"] >= 25:
        guidance.append("В этом чате обычны развёрнутые реплики. При необходимости добавь одно пояснение.")
    if data["question_pct"] >= 15:
        guidance.append("В чате часто задают вопросы. На уместный вопрос отвечай прямо.")
    if data["repeat_pct"] >= 15:
        guidance.append("В чате часто повторяют реплики. Учитывай общую реакцию и избегай дословных повторов.")
    if include_emote_guidance and data["emote_pct"] >= 15:
        guidance.append("Эмоты привычны для этого чата. Используй их, если подходят по ситуации и разрешены настройками.")
    if data["exclamation_pct"] >= 20:
        guidance.append("В чате часто выражают эмоции явно. Поддерживай живой тон по ситуации.")
    if data["version"] == 2:
        mood = data.get("mood_pct")
        if isinstance(mood, dict):
            valid_pct = {
                key: mood[key] for key in MOOD_GUIDANCE
                if type(mood.get(key)) is int and 0 <= mood[key] <= 100
            }
            if data.get("mood_cue_version") == MOOD_CUE_VERSION:
                mood_pct = valid_pct
            scores = {name: value for name, value in valid_pct.items() if value >= 15}
            if scores:
                guidance.append(MOOD_GUIDANCE[max(scores, key=scores.get)])
        slang = _ranked_examples(data.get("frequent_slang"), {word: word for word in SLANG}, data["message_count"])
        candidates = data.get("channel_emote_names")
        names = ({name.casefold(): name for name in candidates if isinstance(name, str) and EMOTE_NAME.fullmatch(name)}
                 if isinstance(candidates, list) else {})
        emotes = _ranked_examples(data.get("frequent_emotes"), _twitch_emotes() | names, data["message_count"])
        channel_emotes = tuple(dict.fromkeys([*emotes, *names.values()]))[:100]
        if slang:
            guidance.append(f"Знакомый чату игровой сленг — {', '.join(slang[:2])}.")
        if include_emote_guidance and emotes:
            guidance.append(f"Привычные чату эмоты — {', '.join(emotes[:2])}.")
        if guidance:
            guidance.insert(0, "Выбранное настроение и настройки профиля имеют приоритет над привычками чата.")
    return " ".join(guidance) or "Держи нейтральный разговорный тон.", mood_pct, channel_emotes


def _write_preset(target: Path, data: dict) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", encoding="utf-8", dir=target.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(data, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
            stream.close()
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", nargs="?", type=Path, help="CSV, JSONL or TXT file, or directory of archives")
    parser.add_argument("--sync", action="store_true", help="Compile all sources in presets/ into chat_presets/")
    parser.add_argument("--output", type=Path, help="Preset JSON path (default: chat_presets/<source name>.json)")
    args = parser.parse_args()
    if args.sync:
        if args.source or args.output:
            parser.error("--sync cannot be combined with a source or --output")
        failed = []
        for preset_id, source in _sources().items():
            target = DEFAULT_PRESETS_DIR / f"{preset_id}.json"
            try:
                _write_preset(target, compile_chat_preset(source))
            except (OSError, ValueError, csv.Error) as error:
                failed.append(f"{preset_id}: {error}")
            else:
                print(target)
        if failed:
            parser.error("\n".join(failed))
        return
    if args.source is None:
        parser.error("provide a source or --sync")
    source = args.source.expanduser().resolve()
    target = (args.output.expanduser() if args.output else DEFAULT_PRESETS_DIR / f"{source.stem}.json").resolve()
    if target.suffix.lower() != ".json":
        parser.error("--output must be a .json file")
    try:
        data = compile_chat_preset(source)
        _write_preset(target, data)
    except (OSError, ValueError, csv.Error) as error:
        parser.error(str(error))
    print(target)


if __name__ == "__main__":
    main()
