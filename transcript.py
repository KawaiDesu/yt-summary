#!/usr/bin/env python3
"""Fetch a YouTube video's subtitles in its original language and turn them
into a clean, timestamped plain-text transcript.

Usage: transcript.py URL [--para SECONDS]

Video metadata goes to stdout; the transcript is written to
/tmp/yt-summary/<video id>/transcript.txt (one paragraph per line,
prefixed with [mm:ss], chapter titles as "## ..." lines).
"""
import argparse
import html
import json
import os
import re
import stat
import subprocess
import sys
import textwrap

# Keeps a single Read call under its token limit. Counted in UTF-8 bytes, not
# characters: bytes track tokens far better across scripts (a CJK character is
# about a token, a Latin letter about a quarter of one).
CHUNK_BYTES = 40_000
DESCRIPTION_CHARS = 2_000
YTDLP_TIMEOUT = 90  # seconds per yt-dlp call
# A fixed location rather than $TMPDIR (a per-user /var/folders path on macOS),
# so that the Read rule in SKILL.md's allowed-tools can name it. realpath turns
# macOS's /tmp symlink into /private/tmp: Read allow rules must match the
# resolved path as well, so the printed path has to be the resolved one.
BASE_DIR = os.path.join(os.path.realpath("/tmp"), "yt-summary")

# [Music], [музыка], [Applause], ♪, HTML-like tags (not "x<5 and y>3")
NOISE = re.compile(r"\[[^\]\n]{1,40}\]|♪+|</?[A-Za-z][^>\n]*>")
SENTENCE_END = re.compile(r"[.!?…][\"»”')]*$")


def die(msg):
    print(f"ERROR: {msg}", file=sys.stderr)
    sys.exit(1)


def ensure_base_dir():
    try:
        os.makedirs(BASE_DIR, mode=0o700, exist_ok=True)
    except OSError as e:
        die(f"cannot create {BASE_DIR}: {e}")
    st = os.lstat(BASE_DIR)  # /tmp is shared: refuse a dir or symlink planted by someone else
    if not stat.S_ISDIR(st.st_mode) or st.st_uid != os.getuid():
        die(f"{BASE_DIR} is not a directory owned by the current user")


def ytdlp(*args):
    # cwd=BASE_DIR: yt-dlp reads ./yt-dlp.conf from its working directory, and the
    # user's current directory may be an untrusted checkout with a planted config.
    try:
        p = subprocess.run(["yt-dlp", *args], capture_output=True, text=True,
                           timeout=YTDLP_TIMEOUT, cwd=BASE_DIR)
    except FileNotFoundError:
        die("yt-dlp is not installed")
    except subprocess.TimeoutExpired:
        die(f"yt-dlp did not finish in {YTDLP_TIMEOUT}s (network problem?)")
    if p.returncode != 0:
        tail = "\n".join(p.stderr.strip().splitlines()[-5:])
        die(f"yt-dlp failed:\n{tail}")
    return p.stdout


def fmt_ts(sec):
    h, rem = divmod(int(sec), 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def pick_track(info):
    """Return (track key, is_manual, human-readable description).

    Only original-language tracks are considered: every automatic caption key
    except '<lang>-orig' is YouTube's machine translation of some other track.
    """
    manual = {k: v for k, v in (info.get("subtitles") or {}).items() if k != "live_chat"}
    asr = [k.removesuffix("-orig") for k in info.get("automatic_captions") or {} if k.endswith("-orig")]
    meta_lang = info.get("language")

    def base(code):
        return code.split("-")[0].lower()

    def match(codes, code):
        """Exact code first, then the same base language ('en-US' ~ 'en')."""
        if not code:
            return None
        return (next((c for c in codes if c == code), None)
                or next((c for c in codes if base(c) == base(code)), None))

    # Videos with YouTube auto-dubbing have an ASR '-orig' track for every dubbed
    # audio track, so the metadata language decides which one is the original.
    # With a single ASR track, trust it over the metadata: it is recognised from the audio.
    ambiguous = False
    if asr:
        lang = match(asr, meta_lang)
        if not lang:
            lang = asr[0]
            ambiguous = len(asr) > 1
    else:
        lang = meta_lang

    if lang and (key := match(manual, lang)):
        return key, True, "manual subtitles in the original language"
    if asr:
        if ambiguous:
            return f"{lang}-orig", False, (
                f"WARNING: {len(asr)} auto-generated tracks (dubbed audio?) and none matches "
                f"the video language {meta_lang or 'unknown'}; picked one arbitrarily, "
                "it may be a dub of the original")
        return f"{lang}-orig", False, "auto-generated (ASR) in the original language"
    if manual:
        key = match(manual, "ru") or match(manual, "en") or next(iter(manual))
        return key, True, ("WARNING: no original-language track, using manual subtitles "
                           "that may be a translation")

    die("no usable subtitles: the video has no auto-generated captions "
        "(live stream, captions disabled or video too fresh)"
        + (f"; manual tracks: {', '.join(manual)}" if manual else ""))


def clean(text):
    text = html.unescape(text).replace("\n", " ")
    text = NOISE.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip()


def parse_json3(path):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    cues = []
    for ev in data.get("events", []):
        text = clean("".join(s.get("utf8", "") for s in ev.get("segs") or []))
        if not text or (cues and cues[-1][1] == text):
            continue
        cues.append((ev.get("tStartMs", 0) / 1000, text))
    return cues


def build_lines(cues, chapters, para):
    """Group cues into ~para-second paragraphs, breaking at sentence ends and chapters."""
    lines, cur, cur_start = [], [], 0.0
    chapters = sorted(chapters, key=lambda c: c["start_time"])
    ci = 0

    def flush():
        if cur:
            lines.append(f"[{fmt_ts(cur_start)}] " + " ".join(cur))
            cur.clear()

    def heading(ch):
        return f"## {ch['title']} [{fmt_ts(ch['start_time'])}]"

    for t, text in cues:
        while ci < len(chapters) and t >= chapters[ci]["start_time"]:
            flush()
            lines.append(heading(chapters[ci]))
            ci += 1
        if cur:
            elapsed = t - cur_start
            if (elapsed >= para and SENTENCE_END.search(cur[-1])) or elapsed >= para * 1.5:
                flush()
        if not cur:
            cur_start = t
        cur.append(text)
    flush()
    # Chapters after the last cue have no speech (outro, music), but keep their headings.
    lines.extend(heading(ch) for ch in chapters[ci:])
    return lines


def chunk_ranges(lines):
    ranges, start, size = [], 1, 0
    for i, line in enumerate(lines, 1):
        n = len(line.encode("utf-8")) + 1
        if size and size + n > CHUNK_BYTES:
            ranges.append((start, i - 1))
            start, size = i, 0
        size += n
    ranges.append((start, len(lines)))
    return ranges


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("url")
    ap.add_argument("--para", type=int, default=60, help="target paragraph length in seconds (default 60)")
    args = ap.parse_args()

    ensure_base_dir()
    # SKILL.md lets this script run without a permission prompt, so the URL is
    # untrusted input:
    # - "--" stops yt-dlp from reading a URL that starts with "-" as an option
    #   (--exec, --print-to-file, ...);
    # - --use-extractors limits it to YouTube, so it never fetches arbitrary
    #   URLs (internal hosts included) through the generic extractor.
    # --flat-playlist keeps a playlist or channel URL from fetching every video in it.
    info_raw = ytdlp("-J", "--skip-download", "--no-playlist", "--flat-playlist",
                     "--use-extractors", "youtube.*", "--", args.url)
    try:
        info = json.loads(info_raw)
    except json.JSONDecodeError:
        die("yt-dlp returned invalid JSON")
    if info.get("_type") == "playlist":
        die("the URL is a playlist, a channel or a search, not a single video")
    vid = info.get("id", "")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", vid):
        die(f"unexpected video id: {vid!r}")

    workdir = os.path.join(BASE_DIR, vid)
    os.makedirs(workdir, exist_ok=True)
    out_path = os.path.join(workdir, "transcript.txt")
    if os.path.exists(out_path):
        os.remove(out_path)  # never leave a stale transcript behind on failure
    info_path = os.path.join(workdir, "info.json")
    with open(info_path, "w", encoding="utf-8") as f:
        f.write(info_raw)

    key, is_manual, kind = pick_track(info)
    subs_path = os.path.join(workdir, f"subs.{key}.json3")
    if os.path.exists(subs_path):
        os.remove(subs_path)
    ytdlp("--load-info-json", info_path, "--skip-download",
          "--write-subs" if is_manual else "--write-auto-subs",
          "--sub-langs", re.escape(key), "--sub-format", "json3",
          "-P", workdir, "-o", "subs")
    if not os.path.exists(subs_path):
        die(f"subtitle track '{key}' was not downloaded (no json3 format?)")

    chapters = info.get("chapters") or []
    cues = parse_json3(subs_path)
    if not cues:
        die(f"subtitle track '{key}' is empty")
    lines = build_lines(cues, chapters, args.para)
    text = "\n".join(lines)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(text + "\n")

    upload = info.get("upload_date") or ""
    if len(upload) == 8:
        upload = f"{upload[:4]}-{upload[4:6]}-{upload[6:]}"
    print(f"title: {info.get('title')}")
    print(f"channel: {info.get('channel') or info.get('uploader')}")
    print(f"url: https://www.youtube.com/watch?v={vid}")
    print(f"uploaded: {upload}")
    print(f"duration: {fmt_ts(info.get('duration') or 0)}")
    print(f"video language: {info.get('language') or 'unknown'}")
    print(f"subtitles: {key} — {kind}")
    if chapters:
        print("chapters:")
        for ch in chapters:
            print(f"  {fmt_ts(ch['start_time'])} {ch['title']}")
    desc = (info.get("description") or "").strip()
    if desc:
        if len(desc) > DESCRIPTION_CHARS:
            desc = desc[:DESCRIPTION_CHARS] + " […]"
        print("description:")
        print(textwrap.indent(desc, "  "))
    print(f"transcript: {out_path} ({len(lines)} lines, {len(text.split())} words, {len(text)} chars)")
    ranges = chunk_ranges(lines)
    if len(ranges) > 1:
        print("read in chunks (offset-limit): " + ", ".join(f"{a}-{b}" for a, b in ranges))


if __name__ == "__main__":
    main()
