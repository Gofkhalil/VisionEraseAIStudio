"""Decode display-order frames on disk and remux all original audio streams with their timestamps."""

import hashlib
import json
import shutil
import subprocess
from fractions import Fraction

import av
import cv2
import numpy as np
from backend.common import CFG, pic, write


def probe(path):
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_streams",
        "-show_format",
        "-of",
        "json",
        str(path),
    ]
    return json.loads(subprocess.check_output(cmd, timeout=90))


def dump_image(path, img, params=()):
    # imencode + tofile handles Unicode paths on Windows.
    ok, data = cv2.imencode(path.suffix, img, list(params))
    if not ok:
        raise OSError(f"Encodage impossible : {path.name}")
    data.tofile(path)


def image(path, gray=False):
    img = cv2.imdecode(
        np.fromfile(path, np.uint8), cv2.IMREAD_GRAYSCALE if gray else cv2.IMREAD_COLOR
    )
    if img is None:
        raise OSError(f"Image illisible : {path.name}")
    return img


def audio_info(info):
    return [s for s in info["streams"] if s["codec_type"] == "audio"]


def shown_size(w, h, limit):
    scale = min(1, limit / max(w, h))
    return max(1, round(w * scale)), max(1, round(h * scale))


def acquire(src, out, progress, *, keep_full=True):
    info = probe(src)
    if "mp4" not in info["format"]["format_name"].split(","):
        raise ValueError("Conteneur MP4 requis.")
    v = next(
        (
            s
            for s in info["streams"]
            if s["codec_type"] == "video"
            and not s.get("disposition", {}).get("attached_pic")
        ),
        None,
    )
    if v is None or v["width"] * v["height"] > CFG["max_pixels"]:
        raise ValueError(
            "Piste vidéo absente ou résolution supérieure à la limite configurée."
        )
    if v.get("color_transfer") in ("smpte2084", "arib-std-b67") or v.get(
        "sample_aspect_ratio", "1:1"
    ) not in ("1:1", "N/A"):
        raise ValueError("Convertir cette source en SDR à pixels carrés avant import.")
    work, full = out / "work", out / "full"
    work.mkdir()
    if keep_full:
        full.mkdir()
    estimate = int(v.get("nb_frames") or 0)
    if estimate > CFG["max_frames"]:
        raise ValueError("Séquence trop longue pour le quota configuré.")
    stamps, durations = [], []
    with av.open(str(src)) as container:
        stream = container.streams[v["index"]]
        tb = stream.time_base
        for i, frame in enumerate(container.decode(stream)):
            if i >= CFG["max_frames"] or (
                i % 16 == 0
                and shutil.disk_usage(out).free
                < max(256 * 2**20, v["width"] * v["height"] * 12)
            ):
                raise ValueError("Quota d’images ou espace disque insuffisant.")
            if frame.pts is None or (stamps and frame.pts <= stamps[-1]):
                raise ValueError("Horodatage absent ou non croissant.")
            bgr = frame.to_ndarray(format="bgr24")
            if frame.rotation % 90:
                raise ValueError("Rotation vidéo non orthogonale.")
            bgr = np.ascontiguousarray(np.rot90(bgr, (frame.rotation // 90) % 4))
            hh, ww = bgr.shape[:2]
            if i == 0:
                w, h = ww, hh
                size = shown_size(w, h, 960)
            if (ww, hh) != (w, h):
                raise ValueError("Changement de résolution au milieu de la vidéo.")
            if keep_full:
                dump_image(pic(full, i), bgr, [cv2.IMWRITE_PNG_COMPRESSION, 1])
            path = pic(work, i, "jpg")
            staged = work / "first.jpg" if i == 0 else path
            dump_image(
                staged,
                cv2.resize(bgr, size, interpolation=cv2.INTER_AREA),
                [cv2.IMWRITE_JPEG_QUALITY, 95],
            )
            if i == 0:
                staged.replace(path)
            stamps.append(frame.pts)
            durations.append(frame.duration)
            progress(i + 1, estimate, "Décodage des images")
    if not stamps:
        raise ValueError("Vidéo vide.")
    if estimate and len(stamps) != estimate:
        # MP4 edit lists can mark encoded samples as discard (decode-only or outside the presentation).
        with av.open(str(src)) as check:
            discarded = sum(
                1
                for pkt in check.demux(check.streams[v["index"]])
                if pkt.size and pkt.is_discard
            )
        if len(stamps) + discarded != estimate:
            raise ValueError(
                f"Source incomplète : {len(stamps)} images présentées, {discarded} écartées sur {estimate} déclarées."
            )
    diffs = np.diff(stamps).tolist()
    guessed_rate = (
        Fraction(v["avg_frame_rate"])
        if v.get("avg_frame_rate") not in (None, "0/0", "0/1")
        else Fraction(25)
    )
    fallback = max(1, round(1 / (guessed_rate * tb)))
    stream_end = int(v.get("start_pts", stamps[0])) + int(v.get("duration_ts", 0))
    declared_tail = stream_end - stamps[-1] if v.get("duration_ts") else 0
    if v.get("duration_ts") and declared_tail <= 0:
        raise ValueError(
            "Durée finale ambiguë : l’horodatage final atteint ou dépasse la fin de piste annoncée."
        )
    last = declared_tail or durations[-1] or (diffs[-1] if diffs else fallback)
    durations = diffs + [int(last)]
    seconds = float((stamps[-1] + last - stamps[0]) * tb)
    meta = dict(
        count=len(stamps),
        video_stream_index=v["index"],
        width=w,
        height=h,
        work_width=size[0],
        work_height=size[1],
        time_base=str(tb),
        pts=stamps,
        durations=durations,
        seconds=seconds,
        fps=len(stamps) / seconds,
        avg_rate=str(Fraction(len(stamps), 1) / ((stamps[-1] + last - stamps[0]) * tb)),
        audio=len(audio_info(info)),
        vfr=bool(diffs and max(diffs) - min(diffs) > 1),
    )
    write(out / "meta.json", meta)
    progress(0, 0, "Préparation de la copie de lecture H.264")
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-y",
            "-i",
            str(src),
            "-map",
            f"0:{v['index']}",
            "-map",
            "0:a:0?",
            "-vf",
            "scale=w='min(960,iw)':h='min(960,ih)':force_original_aspect_ratio=decrease:force_divisible_by=2",
            "-fps_mode",
            "vfr",
            "-c:v",
            "libx264",
            "-threads",
            "2",
            "-preset",
            "veryfast",
            "-crf",
            "22",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-movflags",
            "+faststart",
            str(out / "preview.mp4"),
        ],
        check=True,
    )
    return meta


def export(src, frames, meta, out, progress):
    """Emit every frame at its original presentation time. No -shortest truncation."""
    raw = out / "silent.mp4"
    tb = Fraction(meta["time_base"])
    with av.open(
        str(raw), "w", options={"movie_timescale": str(tb.denominator)}
    ) as mux:
        s = mux.add_stream(
            "libx264", rate=Fraction(meta["avg_rate"]).limit_denominator(10000)
        )
        first = image(pic(frames, 0))
        s.height, s.width = first.shape[:2]
        s.pix_fmt = "yuv420p" if s.width % 2 == 0 and s.height % 2 == 0 else "yuv444p"
        s.codec_context.time_base = tb
        s.time_base = tb
        s.codec_context.thread_count = 2
        s.options = {"crf": "17", "preset": "fast", "bf": "0"}
        durations = dict(zip(meta["pts"], meta["durations"]))

        def push(packets):
            for pkt in packets:
                stamp = round(pkt.pts * pkt.time_base / tb)
                pkt.duration = round(durations[stamp] * tb / pkt.time_base)
                mux.mux(pkt)

        for i, pts in enumerate(meta["pts"]):
            fr = av.VideoFrame.from_ndarray(
                first if i == 0 else image(pic(frames, i)), format="bgr24"
            )
            fr.pts, fr.time_base = pts, tb
            push(s.encode(fr))
            progress(i + 1, meta["count"], "Encodage H.264")
        push(s.encode())
    target = out / "result.mp4"
    audio_options = []
    signatures = audio_signatures(src)
    for j, sig in enumerate(signatures):
        tail = sig["tail"]
        if tail is not None and tail > 0 and tail != sig["packet_duration"]:
            # MP4 edit lists can trim a final AAC packet while FFmpeg reports its full frame size.
            expression = (
                f"setts=duration='if(eq(N,{sig['count'] - 1}),{tail},DURATION)'"
            )
            audio_options.extend([f"-bsf:a:{j}", expression])
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-y",
            "-copyts",
            "-i",
            str(raw),
            "-i",
            str(src),
            "-map",
            "0:v:0",
            "-map",
            "1:a?",
            "-c",
            "copy",
            *audio_options,
            "-avoid_negative_ts",
            "disabled",
            "-movie_timescale",
            "1000000",
            "-movflags",
            "+faststart",
            str(target),
        ],
        check=True,
    )
    verified = verify(target, src, meta, signatures)
    raw.unlink()
    return verified


def audio_signatures(path):
    with av.open(str(path)) as container:
        streams = list(container.streams.audio)
        records = {
            s.index: dict(
                count=0, digest=hashlib.sha256(), tail=None, packet_duration=None
            )
            for s in streams
        }
        if streams:
            for packet in container.demux(streams):
                if not packet.size:
                    continue
                s = packet.stream
                rec = records[s.index]
                rec["count"] += 1
                rec["digest"].update(bytes(packet))
                rec["packet_duration"] = packet.duration
                if None not in (s.start_time, s.duration, packet.pts):
                    rec["tail"] = s.start_time + s.duration - packet.pts
        return [r | {"digest": r["digest"].hexdigest()} for r in records.values()]


def verify(target, src, meta, signatures=None):
    tb = Fraction(meta["time_base"])
    count = 0
    last_end = None
    with av.open(str(target)) as f:
        v = f.streams.video[0]
        for i, frame in enumerate(f.decode(v)):
            if i >= meta["count"] or abs(
                frame.pts * v.time_base - meta["pts"][i] * tb
            ) > max(tb, Fraction(1, 1000)):
                raise ValueError(f"Horodatage de sortie incorrect à l’image {i}.")
            count += 1
            last_end = (
                (frame.pts + frame.duration) * v.time_base if frame.duration else None
            )
        if last_end is None and v.start_time is not None and v.duration is not None:
            last_end = (v.start_time + v.duration) * v.time_base
    expected = (meta["pts"][-1] + meta["durations"][-1]) * tb
    if (
        count != meta["count"]
        or last_end is None
        or abs(last_end - expected) > max(tb, Fraction(1, 1000))
    ):
        raise ValueError("Nombre d’images ou fin de piste incorrect.")
    a, b = audio_info(probe(src)), audio_info(probe(target))
    if len(a) != len(b):
        raise ValueError("Piste audio perdue.")
    for x, y in zip(a, b):
        if any(
            x.get(k) != y.get(k)
            for k in ("codec_name", "channels", "sample_rate", "nb_frames")
        ):
            raise ValueError("Flux audio incomplet ou altéré.")
        for k in ("start_time", "duration"):
            if k in x and k in y and abs(float(x[k]) - float(y[k])) > 0.002:
                raise ValueError("Décalage de la piste audio.")
    source_sigs = signatures if signatures is not None else audio_signatures(src)
    out_sigs = audio_signatures(target)
    if [(s["digest"], s["count"]) for s in source_sigs] != [
        (s["digest"], s["count"]) for s in out_sigs
    ]:
        raise ValueError("Les paquets audio de sortie diffèrent de la source.")
    return dict(
        frames=count,
        audio_tracks=len(a),
        seconds=meta["seconds"],
        pts_verified=True,
        audio_payload_verified=True,
    )
