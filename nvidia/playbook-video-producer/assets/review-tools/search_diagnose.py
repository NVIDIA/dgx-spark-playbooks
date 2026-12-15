"""Why does a search find nothing? Read-only diagnosis of the prepared clips for one query.

Run through Diagnose-Search.ps1 (it uses the checkout's own Python). Changes nothing: it reads the
prep indexes, transcripts and settings, runs the same search code the agent runs (without touching
Resolve), and prints what it sees clip by clip, with a plain-language verdict.
"""
import argparse
import glob
import json
import os
from pathlib import Path
import re
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
if '--root' in sys.argv:                                 # inspect another checkout's data (read from before imports)
    ROOT = Path(sys.argv[sys.argv.index('--root') + 1]).resolve()
os.environ.setdefault('HF_HUB_OFFLINE', '1')            # same as the tool server (deploy/run_mcp.py)
os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
os.environ.setdefault('PYTHONIOENCODING', 'utf-8')
os.environ.setdefault('HF_HUB_DISABLE_PROGRESS_BARS', '1')
os.environ.setdefault('TQDM_DISABLE', '1')
# deploy/run_mcp.py puts the project's ffmpeg first on PATH; do the same so this matches the tool server.
if os.environ.get('VP_DIAG_NO_FFMPEG_PATH') != '1':
    os.environ['PATH'] = str(ROOT / 'vendor' / 'ffmpeg') + os.pathsep + os.environ.get('PATH', '')
sys.path[:0] = [str(ROOT / 'tools'), str(ROOT / 'surfaces')]

NOT_CLIPS = ('_', 'find_', 'prep_', 'deliver', 'sort_plan')    # helper files that share data/index


def ascii_(text, n=90):
    return str(text).replace('\n', ' ').encode('ascii', 'replace').decode()[:n]


def section(title):
    print(f'\n== {title}')


def vision_probe(stem, t, phrase, model=None, label=''):
    """Make the same yes/no vision call the search's confirm step makes, on one real frame, and show the
    raw outcome. The search treats ANY failure here as "not visible" and drops the match, so a broken
    vision call looks exactly like "nothing found"."""
    import time
    import requests
    import model_config
    import segment_finder
    import visual_index
    video = segment_finder._video_from_index(stem)
    for ext in ('.mp4', '.mov', '.mkv', '.webm', '.m4v', '.avi'):
        p = ROOT / 'data' / f'{stem}{ext}'
        if not video and p.exists():
            video = str(p)
    print(f'  vision probe at t={t:.0f}s')
    print(f'    footage path       : {video or "NOT FOUND (the index points at a file that is gone or moved)"}')
    if not video:
        print('    -> the confirm step cannot extract frames, so it drops every match that has no index hit.')
        return
    b64, tmp = visual_index._frame_b64(video, round(float(t), 2))
    if not b64:
        print('    frame extraction  : FAILED (ffmpeg missing, or the footage is unreadable)')
        return
    try:
        os.remove(tmp)
    except OSError:
        pass
    model = model or model_config.orchestrator()
    print(f'    model used         : {model}   {label}')
    t0 = time.time()
    try:
        r = requests.post(f'{visual_index.OLLAMA}/api/chat', json={
            'model': model, 'think': False,
            'messages': [{'role': 'user', 'content': f"Does this image show '{phrase}', or something clearly the same subject/"
                          "product/device even if not an exact literal match? Answer only yes or no.", 'images': [b64]}],
            'stream': False, 'options': {'num_predict': 4, 'temperature': 0}}, timeout=120)
        took = time.time() - t0
        body = r.text.replace('\n', ' ')[:300]
        if r.status_code != 200:
            print(f'    Ollama answered    : HTTP {r.status_code} after {took:.1f}s: {body}')
            print('    -> every vision check fails like this, so every unconfirmed match is dropped.')
            return
        ans = ((r.json().get('message') or {}).get('content') or '').strip()
        print(f'    Ollama answered    : {ans!r} in {took:.1f}s')
        if not ans:
            print('    -> an empty answer counts as "no". The model may not accept images.')
    except Exception as e:                                # noqa: BLE001
        print(f'    Ollama call FAILED : {type(e).__name__}: {e}   (after {time.time() - t0:.1f}s)')
        print('    -> Ollama not running, a timeout, or the model could not load. The search reads this as "not visible".')


def _norm(name):
    """A clip name reduced to what a person would call 'the same file': case, spacing, punctuation and a
    trailing ' (1)' download suffix ignored."""
    base = re.sub(r'\s*\(\d+\)\s*$', '', os.path.splitext(os.path.basename(str(name or '')))[0])
    return re.sub(r'[^a-z0-9]', '', base.lower())


def explain_spans(stem, res, q, terms, budget):
    """Why did this clip produce spans? Shows the spoken/pseudo-transcript moments behind them and what the
    vision confirm says on frames inside the span, because a span with no visual evidence is decided there."""
    import transcript_search
    import segment_finder
    import model_config
    sig = {}
    for item in res.get('signals', []):
        sig[item[0]] = sig.get(item[0], 0) + 1
    print(f'  signals behind the spans: {sig}   (said = transcript or visual-description text, seen = frame descriptions)')
    try:
        tr = transcript_search.search(q, clip=stem, n=14, read_only=True)
        moms = [mm for mm in tr.get('moments', []) if mm.get('start_s') is not None]
        print(f'  text-search source: {tr.get("source")}   moments: {len(moms)}')
        for mm in sorted(moms, key=lambda x: -x.get('score', 0))[:3]:
            print(f'     t={float(mm["start_s"]):.0f}s score={mm.get("score", 0):.2f}: {ascii_(mm.get("text") or mm.get("snippet") or mm, 100)}')
    except Exception as e:                                # noqa: BLE001
        print('  could not read the text-search moments:', e)
    if budget['n'] <= 0 or not res.get('spans'):
        return
    budget['n'] -= 1
    video = segment_finder._video_from_index(stem)
    for ext in ('.mp4', '.mov', '.mkv', '.webm', '.m4v', '.avi'):
        p = ROOT / 'data' / f'{stem}{ext}'
        if not video and p.exists():
            video = str(p)
    if not video:
        print('  (cannot probe: the footage path is not resolvable)')
        return
    a, b = res['spans'][0]
    obj = re.sub(r's$', '', ' '.join(terms)) if terms else q
    print(f'  vision confirm inside the first span ({a:.0f}s-{b:.0f}s), asking about {obj!r}:')
    for model in dict.fromkeys([model_config.vision(), model_config.orchestrator()]):
        answers = []
        for frac in (0.25, 0.5, 0.75):
            t = a + (b - a) * frac
            try:
                r = segment_finder._sees(video, t, obj, model)
                ans, err = r if isinstance(r, tuple) else (r, None)
            except Exception as e:                        # noqa: BLE001
                ans, err = None, str(e)
            answers.append('yes' if ans is True else 'no' if ans is False else f'ERROR({str(err)[:40]})')
        print(f'     {model:34} {answers}')


def search_cache_report(q, stems):
    """What the search remembers for this query. A cached EMPTY answer makes the next search say
    'none contained X' without looking again, so a stale one can outlive the problem that caused it."""
    section('Search cache (data\\index\\find_cache.json)')
    try:
        import find_cache
        cache = find_cache.load()
        keys = [(find_cache._key(q, True), 'with vision confirm'), (find_cache._key(q, False), 'quick pass')]
        found = False
        for key, label in keys:
            ent = cache.get(key)
            if not ent:
                continue
            found = True
            print(f'  cached for this query ({label}):')
            for stem, rec in sorted((ent.get('clips') or {}).items()):
                spans = rec.get('spans') or []
                fresh = rec.get('sig') == find_cache.clip_sig(stem)
                if spans:
                    note = f'{len(spans)} span(s)'
                elif rec.get('ok'):
                    note = 'EMPTY (checked by the current logic, so it is trusted)'
                else:
                    note = 'EMPTY, written by an OLDER build: it may have come from a failed vision check (the fixed build re-searches it once)'
                print(f'     {stem[:46]:46} {note}{"" if fresh else "  [stale: the clip was re-prepared]"}')
        if not found:
            print('  nothing cached for this query: the next search looks at every candidate clip afresh.')
        others = len([k for k in cache if isinstance(cache[k], dict)])
        print(f'  ({others} cached quer{"y" if others == 1 else "ies"} in total)')
    except Exception as e:                                # noqa: BLE001
        print('  could not read the search cache:', e)


def resolve_bin_report(stems):
    """The search covers only clips that are in the OPEN Resolve bin AND prepared, matched by file name.
    A bin clip whose name differs from its index (even by ' (1)') counts as not prepped and is skipped."""
    section('Resolve bin: which clips the search can actually cover')
    try:
        import scope
        st = scope.resolve_state()
    except Exception as e:                                # noqa: BLE001
        print('  could not reach Resolve:', e)
        return
    if not st:
        print('  Resolve is not reachable (open it with a saved project, External scripting = Local), so the bin is unknown.')
        return
    clips = (st.get('bin') or {}).get('clips') or []
    selected = st.get('selected') or []
    print(f'  open bin clips: {len(clips)}    selected in Resolve: {len(selected)}')
    if not clips:
        print('  The bin is empty or no bin is open. Open the bin that holds the videos (Media Pool) and ask again.')
        return
    covered = 0
    for c in clips:
        name = c.get('name') or ''
        stem = scope._stem(name)
        prepped = scope.is_prepped(stem)
        covered += bool(prepped)
        if prepped:
            note = 'PREPPED: will be searched'
        else:
            twins = [s for s in stems if _norm(s) == _norm(stem)]
            note = ('NOT counted as prepped. A prepared index exists under a DIFFERENT name: '
                    + ', '.join(repr(t) for t in twins) + ' (names must match exactly)') if twins else 'not prepped'
        print(f'  {name[:52]:52} {note}')
    print(f'  -> {covered} of {len(clips)} bin clip(s) would be searched.')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('query', nargs='?', default='RTX spark laptop')
    ap.add_argument('--clip', help='only this clip (file name without extension)')
    ap.add_argument('--top', type=int, default=3, help='best-matching frame descriptions to show per clip')
    ap.add_argument('--root', help='checkout to inspect (default: the checkout this file sits in)')
    ap.add_argument('--no-vision', action='store_true', help='skip the live vision-model probe (it sends one frame to Ollama)')
    ap.add_argument('--no-resolve', action='store_true', help='skip reading the open Resolve bin')
    args = ap.parse_args()
    q = args.query
    print(f'Query   : {q!r}')
    print(f'Checkout: {ROOT}')

    # ---- settings and models -------------------------------------------------------------------
    section('Settings and models')
    try:
        import model_config
        print('vision model        :', model_config.vision())
        print('orchestrator        :', model_config.orchestrator())
        print('prep_frame_interval :', getattr(model_config, 'prep_frame_interval_s', lambda: '?')())
        print('prep_max_frames     :', getattr(model_config, 'prep_max_frames', lambda: '?')())
        print('prep_concurrency    :', model_config.prep_concurrency())
    except Exception as e:                                # noqa: BLE001 - diagnostic, report and go on
        print('could not read model_config:', e)
    try:
        import embed_rank
        m = embed_rank._model()
        print('embedding model     :', 'loaded' if m is not None else 'NOT AVAILABLE (search falls back to keywords only)')
    except Exception as e:                                # noqa: BLE001
        m = None
        print('embedding model     : failed to load:', e)
    try:
        import requests
        tags = [t['name'] for t in requests.get('http://127.0.0.1:11434/api/tags', timeout=5).json().get('models', [])]
        print('ollama models       :', ', '.join(tags) or '(none)')
    except Exception as e:                                # noqa: BLE001
        print('ollama              : not reachable:', e)

    # ---- clips -----------------------------------------------------------------------------------
    stems = sorted({Path(p).stem for p in glob.glob(str(ROOT / 'data' / 'index' / '*.json'))
                    if not p.endswith('_audio.json') and not Path(p).name.startswith(NOT_CLIPS)})
    if args.clip:
        stems = [s for s in stems if s == args.clip]
    section(f'Prepared clips found in data\\index: {len(stems)}')
    if not stems:
        print('No visual index at all. Prepare the footage first (ask Hermes to prep the current bin).')
        return

    import segment_finder
    cands, scores, floor = (None, {}, None)
    try:
        cands, scores, floor = segment_finder.triage_candidates(q, stems)
    except Exception as e:                                # noqa: BLE001
        print('triage failed:', e)
    print(f'Clip-level triage floor {floor}; clips above it: {cands if cands is not None else "(no vectors: every clip is searched)"}')

    terms = segment_finder._object_terms(q)
    print(f'Words a frame description must contain to count by keyword: {terms}')

    verdicts = []
    explain_budget = {'n': 3}                              # live vision probes are slow; explain at most 3 clips
    for s in stems:
        section(f'Clip: {s}')
        try:
            idx = json.load(open(ROOT / 'data' / 'index' / f'{s}.json', encoding='utf-8'))
        except Exception as e:                            # noqa: BLE001
            print('  cannot read the visual index:', e)
            verdicts.append((s, 'unreadable index'))
            continue
        frames = idx.get('frames', [])
        descs = [str(f.get('desc', '')) for f in frames]
        times = [float(f.get('t', 0)) for f in frames]
        failed = sum(d.startswith('(describe failed') for d in descs)
        short = sum(len(d.strip()) < 20 and not d.startswith('(describe failed') for d in descs)
        step = statistics.median([b - a for a, b in zip(times, times[1:])]) if len(times) > 1 else None
        dur = (max(times) if times else 0)
        print(f'  frames: {len(frames)}  covering ~{dur:.0f}s  median step: {step if step is None else round(step, 1)}s')
        print(f'  descriptions failed: {failed}   empty/very short: {short}')
        counts = {t: sum(bool(re.search(r"\b" + re.escape(t) + r"s?\b", d.lower())) for d in descs) for t in terms}
        print('  frames mentioning each word:', counts)
        ep = ROOT / 'data' / 'index' / f'{s}.emb.npy'
        rows = None
        if ep.exists():
            try:
                import numpy as np
                rows = int(np.load(ep).shape[0])
            except Exception as e:                        # noqa: BLE001
                rows = f'unreadable ({e})'
        print(f'  vector index: {"missing" if rows is None else rows} (frames: {len(frames)})')
        tdir = ROOT / 'data' / 'transcripts'
        tr = [(e, (tdir / f'{s}{e}').stat().st_size) for e in ('.json', '.srt', '.txt') if (tdir / f'{s}{e}').exists()]
        print(f'  transcript files: {tr or "none"}    audio index: {(ROOT / "data" / "index" / f"{s}_audio.json").exists()}')
        sc = scores.get(s)
        print(f'  best frame similarity to the query: {None if sc is None else round(sc, 3)} (floor {floor})')
        try:
            res = segment_finder.find_object_spans(q, clip=s, read_only=True)
            print(f'  SEARCH RESULT: {res["n_spans"]} span(s), {res["said_hits"]} spoken hit(s), {res["total_s"]}s total, source={res.get("source")}')
            for sp in res['spans'][:6]:
                print(f'     {sp[0]:.1f}s - {sp[1]:.1f}s')
            if res['n_spans'] and not args.no_vision:
                explain_spans(s, res, q, terms, explain_budget)
        except Exception as e:                            # noqa: BLE001
            res = None
            print('  search failed:', e)
        if frames and m is not None:
            try:
                sem = segment_finder._semantic(q, idx, str(ROOT / 'data' / 'index' / f'{s}.json'), descs)
                best = sorted(range(len(descs)), key=lambda i: -sem[i])[:args.top]
                print(f'  closest {len(best)} frame description(s):')
                for i in best:
                    print(f'     t={times[i]:.0f}s score={sem[i]:.2f}: {ascii_(descs[i])}')
            except Exception as e:                        # noqa: BLE001
                print('  could not score frames:', e)
        elif frames:
            print('  first description:', ascii_(descs[0]))

        # plain-language verdict for this clip
        if not frames:
            why = 'NO FRAMES: visual preparation produced nothing for this clip (the vision model never ran or failed)'
        elif failed and failed >= len(frames) * 0.5:
            why = f'{failed}/{len(frames)} descriptions FAILED: the vision model did not answer; prepare this clip again'
        elif short >= len(frames) * 0.5:
            why = 'most descriptions are empty or very short: the vision model returned little text'
        elif res and res['n_spans']:
            why = f'OK: {res["n_spans"]} matching span(s)'
        elif rows is None:
            why = 'no vector index: only keyword matching works for this clip; none of the query words appear in its descriptions'
        elif sc is not None and sc < (floor or 0.30):
            why = (f'the clip simply does not look like the query (best similarity {sc:.2f} < {floor}); '
                   'if it should, compare the closest descriptions above with what is on screen')
        else:
            why = 'candidate frames exist but none passed the match rules; compare the closest descriptions above'
        print(f'  VERDICT: {why}')
        verdicts.append((s, why))

    search_cache_report(q, stems)
    if not args.no_resolve:
        resolve_bin_report(stems)

    if not args.no_vision and stems:
        section('Live vision-confirm probe (one frame sent to Ollama)')
        best = max(stems, key=lambda s: scores.get(s, -1))
        try:
            idx = json.load(open(ROOT / 'data' / 'index' / f'{best}.json', encoding='utf-8'))
            frames = idx.get('frames', [])
            descs = [str(f.get('desc', '')) for f in frames]
            if frames and m is not None:
                sem = segment_finder._semantic(q, idx, str(ROOT / 'data' / 'index' / f'{best}.json'), descs)
                i = max(range(len(descs)), key=lambda k: sem[k])
            else:
                i = 0
            print(f'  clip: {best}')
            if frames:
                import model_config
                phrase = ' '.join(terms) or q
                tt = float(frames[i].get('t', 0))
                print('  A) the chat model (only the FALLBACK now: it was the default before 2026-10-02 and was lenient with look-alikes):')
                vision_probe(best, tt, phrase, model_config.orchestrator(), '(fallback)')
                print('  B) the dedicated vision model (what the search asks FIRST; preparation uses it to describe frames):')
                vision_probe(best, tt, phrase, model_config.vision(), '(asked first)')
            else:
                print('  no frames to probe')
        except Exception as e:                            # noqa: BLE001
            print('  probe could not run:', e)

    section('Summary')
    for s, why in verdicts:
        print(f'  {s[:48]:48} {why}')
    print('\nThe agent searches only clips that are prepared AND open in the current Resolve bin.')


if __name__ == '__main__':
    try:
        main()
    except Exception:                                    # noqa: BLE001 - never hide a crash from the person running this
        import traceback
        print('\nDIAGNOSTIC CRASHED:')
        traceback.print_exc(file=sys.stdout)
        sys.exit(1)
