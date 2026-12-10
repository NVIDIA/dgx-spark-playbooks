"""Unit tests for the modules added in the find/cards/output consolidation (no Resolve, no GPU needed
except the embed test, which self-skips if sentence-transformers is absent). Each test isolates itself
with tmp dirs / monkeypatch so it never touches the real data/index."""
import os
import sys
import json
import time
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "tools"))


# ----------------------------------------------------------------- find_cache
def test_find_cache_roundtrip_and_signature(tmp_path, monkeypatch):
    import find_cache
    monkeypatch.setattr(find_cache, "ROOT", str(tmp_path))
    monkeypatch.setattr(find_cache, "CACHE_PATH", str(tmp_path / "fc.json"))
    idx = tmp_path / "data" / "index"
    idx.mkdir(parents=True)
    (idx / "clipA.json").write_text("{}")

    c = find_cache.load()
    assert find_cache.get(c, "cheetah", True, "clipA") is None          # cold miss -> None
    find_cache.put(c, "cheetah", True, "clipA", [(1.0, 3.0)])
    find_cache.put(c, "cheetah", True, "clipA_nomatch", [])             # searched, no match
    find_cache.save(c)
    c = find_cache.load()

    assert find_cache.get(c, "  Cheetah. ", True, "clipA") == [(1.0, 3.0)]   # normalized query hits
    assert find_cache.get(c, "cheetah", True, "clipA_nomatch") == []        # [] (searched) != None
    assert find_cache.get(c, "cheetah", False, "clipA") is None             # refine vs coarse = separate key

    time.sleep(0.01)
    (idx / "clipA.json").write_text('{"changed": true}')               # bump size/mtime
    assert find_cache.get(c, "cheetah", True, "clipA") is None         # signature invalidates


def test_find_cache_key_has_version(monkeypatch):
    import find_cache
    monkeypatch.setattr(find_cache, "VERSION", "9")
    assert find_cache._key("Robots", True) == "robots|9|r"
    assert find_cache._key("Robots", False) == "robots|9|c"


# ------------------------------------------------------------- output_paths
def test_output_paths_deliverable_and_recent(tmp_path, monkeypatch):
    import output_paths
    monkeypatch.setattr(output_paths, "DATA", str(tmp_path))
    p = output_paths.deliverable("renders", "My Clip!!", ext="mp4")
    assert p.endswith(".mp4") and "My_Clip" in os.path.basename(p)
    assert os.path.isdir(os.path.dirname(p))                            # dir created
    open(os.path.join(output_paths.root("renders"), "x.mp4"), "w").close()
    names = [it["name"] for cat in output_paths.recent() for it in cat["items"]]
    assert "x.mp4" in names


# ------------------------------------------------------------- clip_metadata
def test_clip_metadata_summarize(tmp_path, monkeypatch):
    import clip_metadata
    monkeypatch.setattr(clip_metadata, "ROOT", str(tmp_path))
    idx = tmp_path / "data" / "index"
    idx.mkdir(parents=True)
    (idx / "clipA.json").write_text(json.dumps({"frames": [
        {"desc": "A large cheetah with spots running across a sandy landscape."},
        {"desc": "A large cheetah with spots running across a sandy landscape."},   # near-dup
        {"desc": "A cheetah resting under a tree in the shade."}]}))
    s = clip_metadata.summarize_index("clipA")
    assert s and "cheetah" in s["keywords"]
    assert s["description"].count(" | ") == 1                          # dedup -> 2 unique captions
    assert clip_metadata.summarize_index("missing") is None


# ------------------------------------------------------------- segment_finder
def test_stem_handles_dotted_names():
    import segment_finder as sf
    assert sf._stem("LTX_2.3_t2v_00001_.mp4") == "LTX_2.3_t2v_00001_"  # strips a REAL ext
    assert sf._stem("LTX_2.3_t2v_00001_") == "LTX_2.3_t2v_00001_"      # dotted, no ext -> NOT mangled to LTX_2
    assert sf._stem("C:/x/Clip.MOV") == "Clip"
    assert sf._stem(None) == sf.DEFAULT_CLIP


def test_duration_falls_back_to_index(tmp_path, monkeypatch):
    import segment_finder as sf
    monkeypatch.setattr(sf, "ROOT", str(tmp_path))
    idx = tmp_path / "data" / "index"
    idx.mkdir(parents=True)
    (idx / "clipA.json").write_text(json.dumps({"duration": 4.84, "frames": []}))
    assert sf._duration("clipA") == pytest.approx(4.84)               # off-project -> index duration
    assert sf._duration("nope") == 0.0


def test_triage_candidate_selection(monkeypatch):
    import segment_finder as sf
    scores = {"a": 0.62, "b": 0.60, "c": 0.28, "d": 0.12, "e": 0.11}   # a,b are the real hits
    monkeypatch.setattr(sf, "triage_scores", lambda q, stems: scores)
    cands, sc, thr = sf.triage_candidates("cheetah", list(scores))
    assert set(cands) == {"a", "b"} and cands[0] == "a"               # floor 0.30 separates; sorted desc

    many = {f"c{i}": 0.5 for i in range(40)}
    monkeypatch.setattr(sf, "triage_scores", lambda q, stems: many)
    assert len(sf.triage_candidates("x", list(many), top_k=25)[0]) == 25   # top_k cap

    monkeypatch.setattr(sf, "triage_scores", lambda q, stems: {})
    assert sf.triage_candidates("x", ["a"])[0] is None                # no vectors -> None (caller searches all)


# ------------------------------------------------------------- progress
def test_progress_stop_pause_and_flag_clear(tmp_path, monkeypatch):
    import progress
    monkeypatch.setattr(progress, "PAUSE_FLAG", str(tmp_path / "pause.flag"))
    monkeypatch.setattr(progress, "STOP_FLAG", str(tmp_path / "stop.flag"))
    monkeypatch.setattr(progress, "STATUS_PATH", str(tmp_path / "status.json"))

    open(progress.STOP_FLAG, "w").close()                              # stale flag before start
    j = progress.job("t", total=3)                                    # start() must clear stale flags
    try:
        assert not os.path.exists(progress.STOP_FLAG)
        j.check()                                                     # no flags -> no raise
        open(progress.STOP_FLAG, "w").close()
        with pytest.raises(progress.JobStopped):
            j.check()
        j.stopped("halted")
        assert j.st["state"] == "stopped"
    finally:
        j._stop.set()                                                 # kill the heartbeat thread


# ------------------------------------------------------------- embed_rank (vector path)
def test_embed_rank_encode_and_rank_with():
    import embed_rank
    emb = embed_rank.encode(["a cheetah running across the savanna", "a modern glass office building"])
    if emb is None:
        pytest.skip("sentence-transformers not installed")
    assert emb.shape == (2, 384)
    scores = embed_rank.rank_with("cheetah", emb)
    assert scores is not None and scores[0] > scores[1]              # query matches the cheetah caption more


def test_find_cache_malformed_row_degrades_to_miss(tmp_path, monkeypatch):
    import find_cache
    monkeypatch.setattr(find_cache, "ROOT", str(tmp_path))
    monkeypatch.setattr(find_cache, "CACHE_PATH", str(tmp_path / "fc.json"))
    idx = tmp_path / "data" / "index"
    idx.mkdir(parents=True)
    (idx / "c.json").write_text("{}")
    c = find_cache.load()
    find_cache.put(c, "q", True, "c", [(1.0, 2.0)])
    c[find_cache._key("q", True)]["clips"]["c"]["spans"] = [[1.0]]   # corrupt row (len 1)
    assert find_cache.get(c, "q", True, "c") is None                # no crash -> miss


def test_card_html_escapes_markup():
    import cards
    h = cards.card_html(1920, 1080, "Eyebrow", "Tom & Jerry <b>", "A < B")
    assert "Tom &amp; Jerry &lt;b&gt;" in h and "A &lt; B" in h


# ------------------------------------------------------- remove_spans (removal primitive)
def test_keep_segments_complement():
    import remove_spans as rs
    # remove two spans from a 10s clip -> the 3 kept ranges in between
    assert rs.keep_segments(10.0, [(2.0, 3.0), (6.0, 6.5)]) == [(0.0, 2.0), (3.0, 6.0), (6.5, 10.0)]
    # overlapping / adjacent removes merge; slivers below min_len are dropped
    assert rs.keep_segments(10.0, [(2.0, 4.0), (3.5, 5.0)]) == [(0.0, 2.0), (5.0, 10.0)]
    # a remove that starts at 0 -> no leading keep sliver
    assert rs.keep_segments(5.0, [(0.0, 1.0)]) == [(1.0, 5.0)]
    # removing everything -> nothing kept
    assert rs.keep_segments(5.0, [(0.0, 5.0)]) == []


# ------------------------------------------------------- filler_removal (detection is pure)
def test_find_fillers_safe_vs_aggressive():
    import filler_removal as fr
    words = [{"word": "So,", "start": 0.0, "end": 0.3}, {"word": "um", "start": 0.3, "end": 0.6},
             {"word": "the", "start": 0.6, "end": 0.8}, {"word": "Uh...", "start": 0.8, "end": 1.1},
             {"word": "robot", "start": 1.1, "end": 1.6}, {"word": "like", "start": 1.6, "end": 1.8}]
    spans, hits = fr.find_fillers(words, aggressive=False)
    got = sorted(h["word"].lower() for h in hits)
    assert got == ["uh...", "um"]                       # only the safe disfluencies; 'So'/'like' kept
    assert all(e > s for s, e in spans)

    spans_a, hits_a = fr.find_fillers(words, aggressive=True)
    got_a = sorted(fr._norm(h["word"]) for h in hits_a)
    assert "so" in got_a and "like" in got_a and "um" in got_a    # aggressive adds discourse markers


def test_find_fillers_multiword_phrase():
    import filler_removal as fr
    words = [{"word": "It's", "start": 0.0, "end": 0.3}, {"word": "you", "start": 0.3, "end": 0.5},
             {"word": "know", "start": 0.5, "end": 0.8}, {"word": "hard", "start": 0.8, "end": 1.2}]
    _spans, hits = fr.find_fillers(words, aggressive=True)
    assert any(h["word"] == "you know" for h in hits)   # phrase matched as one filler
    # each word consumed once: 'you'/'know' not ALSO matched as singles
    assert sum(1 for h in hits if fr._norm(h["word"]) in ("you", "know")) == 0


def test_silence_to_spans_trims_middle():
    import filler_removal as fr
    # a 0.4s silence is below dead_air -> ignored; a 1.0s silence -> keep 0.15 each side, remove the middle
    spans, gaps = fr.silence_to_spans([(1.0, 1.4), (5.0, 6.0)], dead_air=0.6, keep_pad=0.15)
    assert spans == [(5.15, 5.85)] and len(gaps) == 1 and gaps[0]["gap"] == 1.0


def test_build_spans_merges_filler_and_deadair():
    import filler_removal as fr
    words = [{"word": "um", "start": 0.9, "end": 1.2}]           # filler overlapping the trimmed silence
    r = fr.build_spans(words, [(0.8, 2.0)], aggressive=False, dead_air=0.6, keep_pad=0.15)
    assert len(r["fillers"]) == 1 and len(r["gaps"]) == 1
    # filler (0.84-1.26) + dead-air (0.95-1.85) overlap -> merged into one contiguous span
    assert len(r["spans"]) == 1 and r["removed_s"] > 0


# ------------------------------------------------------- model_config (runtime model swap)
def test_model_config_override_precedence(tmp_path, monkeypatch):
    import model_config as mc
    monkeypatch.setattr(mc, "OVERRIDE", str(tmp_path / "mc.json"))
    monkeypatch.setattr(mc, "DEFAULT_ORCH", "orch-default")
    monkeypatch.setattr(mc, "DEFAULT_VISION", "vis-default")
    monkeypatch.setattr(mc, "DEFAULT_NUM_CTX", 8192)
    mc._cache["mtime"] = None                                    # ignore any real override file

    assert (mc.orchestrator(), mc.vision(), mc.num_ctx()) == ("orch-default", "vis-default", 8192)
    mc.set_models(vision="vis-new", num_ctx=4096)               # partial override
    assert mc.vision() == "vis-new" and mc.num_ctx() == 4096
    assert mc.orchestrator() == "orch-default"                 # untouched key still falls back to default
    assert mc.current()["defaults"]["vision"] == "vis-default"  # defaults still reported for the UI
    mc._cache["mtime"] = None


def test_recommended_vision_vram_tiers():
    import model_config as mc
    # ADR-039: gemma4:12b covers every verified tier now (>=100 GB moved off gemma4:26b) - all three
    # rows resolve to the same model today, but stay distinct tiers so a future benchmark can split
    # them again without restructuring the table.
    assert mc.recommended_vision(128)["model"] == "gemma4:12b"
    assert mc.recommended_vision(100)["model"] == "gemma4:12b"          # boundary: inclusive
    assert mc.recommended_vision(64)["model"] == "gemma4:12b"
    assert mc.recommended_vision(40)["model"] == "gemma4:12b"           # boundary: inclusive
    r = mc.recommended_vision(24)
    assert r["model"] == "gemma4:12b" and r["verified"] is False        # below the smallest verified tier


def test_default_vision_env_wins_over_tier(monkeypatch):
    import model_config as mc
    monkeypatch.setattr(mc, "DEFAULT_VISION", "pinned-model")
    assert mc.default_vision() == "pinned-model"                       # explicit VLM_MODEL beats the tier guess
    monkeypatch.setattr(mc, "DEFAULT_VISION", None)
    monkeypatch.setattr(mc, "_phys_mem_gb", lambda: (64, 30))
    assert mc.default_vision() == "gemma4:12b"


def test_config_warning(tmp_path, monkeypatch):
    import model_config as mc
    monkeypatch.setattr(mc, "OVERRIDE", str(tmp_path / "o.json"))
    monkeypatch.setattr(mc, "DEFAULT_ORCH", "orchX")
    monkeypatch.setattr(mc, "DEFAULT_VISION", "visX")
    mc._cache["mtime"] = None
    assert mc.config_warning() is None                          # distinct roles -> no warning
    mc.set_models(vision="orchX")                               # vision == orchestrator -> the trap
    assert "both" in (mc.config_warning() or "")
    mc.set_models(vision="somethingelse")                       # override moves vision off default -> milder
    assert "override" in (mc.config_warning() or "").lower()
    mc._cache["mtime"] = None


# ------------------------------------------------------- prep CLI arg parsing (value-flag leak)
def test_prep_positionals_skips_flag_values():
    import prep
    assert prep._positionals(["clip.mp4", "--frames", "12"]) == ["clip.mp4"]     # 12 must NOT leak in
    assert prep._positionals(["--frames", "12", "clip.mp4"]) == ["clip.mp4"]     # order-independent
    assert prep._positionals(["--fast", "a.mp4", "--no-transcript", "b.mp4"]) == ["a.mp4", "b.mp4"]
    assert prep._positionals(["--paths-file", "list.json"]) == []               # value not a positional
    assert prep._positionals(["folder"]) == ["folder"]


# ------------------------------------------------------- organize primitive (plan builder is pure)
def test_organize_build_plan_normalizes():
    import organize
    p = organize.build_plan([("a.mp4", "fast"), {"clip": "b.mp4", "bin": "slow", "mode": "copy"}],
                            source_bin="Inbox")
    assert p["source_bin"] == "Inbox" and p["parent"] is None and p["mode"] == "move"
    assert p["assignments"][0] == {"clip": "a.mp4", "bin": "fast"}          # tuple -> dict
    assert p["assignments"][1] == {"clip": "b.mp4", "bin": "slow", "mode": "copy"}  # per-item mode kept
    assert organize.sort_into_bins([]) == {"error": "no assignments - nothing to sort"}  # empty guard


def test_duration_bucket_thresholds():
    import organize
    L, M, S = organize.DURATION_BINS
    assert organize.duration_bucket(5499) == L        # 91 min -> Long
    assert organize.duration_bucket(3600) == L        # exactly 1h -> Long (>=)
    assert organize.duration_bucket(3599) == M        # just under 1h -> Medium
    assert organize.duration_bucket(189) == M         # 3 min -> Medium
    assert organize.duration_bucket(60) == M          # exactly 1 min -> Medium
    assert organize.duration_bucket(59.9) == S        # just under 1 min -> Short
    assert organize.duration_bucket(0.5) == S
    assert organize.duration_bucket(None) is None     # unknown -> None (skipped, never guessed)


# ------------------------------------------------------- ingest (extract/collect logic is pure)
def test_ingest_video_files_and_guards(tmp_path):
    import ingest
    (tmp_path / "a.mp4").write_bytes(b"x")
    (tmp_path / "b.txt").write_text("x")             # non-video ignored
    sub = tmp_path / "sub"
    sub.mkdir()
    (sub / "c.mov").write_bytes(b"x")                # recursive
    vids = ingest.video_files(str(tmp_path))
    assert len(vids) == 2 and any(v.endswith("a.mp4") for v in vids) and any(v.endswith("c.mov") for v in vids)
    assert ingest.ingest(str(tmp_path / "nope.zip")).get("error")       # missing path -> error, not crash
    with pytest.raises(RuntimeError):
        ingest.extract(str(tmp_path / "x.rar"))                         # unsupported archive type


def test_ingest_extract_isolates(tmp_path):
    import ingest
    import zipfile
    (tmp_path / "stray.mp4").write_bytes(b"x")                          # a video ALONGSIDE the archive
    z = tmp_path / "pack.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("pack/a.mp4", "x")                                  # the archive's own content
    folder = ingest.extract(str(z))
    vids = ingest.video_files(folder)
    # must scan ONLY the archive's content, NOT stray.mp4 next to it (the 222-clip bug)
    assert len(vids) == 1 and vids[0].endswith("a.mp4")
    assert os.path.basename(folder) == "pack"                          # isolated subfolder, not the parent dir


def test_classify_clip_loud_fails_on_bad_path():
    import content_classify as cc
    # the ADR-025 discipline: a missing/relative path must FAIL LOUD, never silently classify 'other'
    r = cc.classify_clip("data/does_not_exist_12345.mp4")
    assert r["label"] is None and r["error"] == "unresolved_video"
    r2 = cc.classify_clip("relative/path.mp4")                          # non-absolute -> also loud-fail
    assert r2["label"] is None and r2["error"] == "unresolved_video"


def test_classify_frame_thinking_model_truncation_loud_fails(monkeypatch):
    """A 'thinking' model (e.g. qwen3-vl) can send its whole num_predict budget into a separate
    `thinking` field and leave `content` empty - must be caught, never silently scored as 'other'."""
    import content_classify as cc

    class _FakeResp:
        def json(self):
            return {"message": {"content": "", "thinking": "<think>\nreasoning that never finished"}}

    monkeypatch.setattr(cc, "requests", type("R", (), {"post": staticmethod(lambda *a, **k: _FakeResp())}))
    monkeypatch.setattr(cc.visual_index, "_frame_b64", lambda video, t: ("fakebase64", "/tmp/fake.jpg"))
    monkeypatch.setattr(cc.os, "remove", lambda p: None)
    r = cc.classify_frame("C:/fake.mp4", 1.0, model="qwen3-vl:8b")
    assert r["label"] is None and r["error"] == "empty_content_thinking_model_truncated"


# ------------------------------------------------------- tutorial engine (coaching state machine is pure)
def test_tutorial_coaching_advance(tmp_path, monkeypatch):
    import tutorial
    monkeypatch.setattr(tutorial, "STATE", str(tmp_path / "ts.json"))
    assert tutorial.active() is False
    s0 = tutorial.start()
    assert tutorial.active() and s0["id"] == "navigate" and s0["n"] == 1

    # the tour WAITS for the right command: a non-matching tool doesn't advance it
    assert tutorial.advance_if_matched(["ingest"]) is None          # navigate expects show_resolve, not ingest
    assert tutorial.current()["id"] == "navigate"
    # the current step's tool fires -> advance
    assert tutorial.advance_if_matched(["show_resolve"])["id"] == "import"
    assert tutorial.advance_if_matched(["ingest"])["id"] == "sort_duration"
    # same tool (sort_clips) advances the two sequential sort steps
    assert tutorial.advance_if_matched(["sort_clips"])["id"] == "sort_content"
    assert tutorial.advance_if_matched(["sort_clips"])["id"] == "chunk"
    # inactive -> never advances
    tutorial.stop()
    assert tutorial.advance_if_matched(["batch_cut"]) is None

    # run cleanly to the end -> {"done": True} and deactivates
    tutorial.start()
    seq = [["show_resolve"], ["ingest"], ["sort_clips"], ["sort_clips"], ["batch_cut"],
           ["find_all_to_timeline"], ["reframe_all_ratios"], ["reframe_all_ratios"], ["where_is_it"]]
    last = None
    for tools in seq:
        last = tutorial.advance_if_matched(tools)
    assert last == {"done": True} and tutorial.active() is False


# ------------------------------------------------------- navigation intent router (pure)
def test_nav_intent_routing():
    sys.path.insert(0, os.path.join(ROOT, "surfaces"))
    import agent_core as a
    # navigation phrasings -> (page, True)
    assert a._nav_intent("show me resolve") == ("", True)
    assert a._nav_intent("I need to color grade something") == ("color", True)
    assert a._nav_intent("I need to edit something") == ("edit", True)
    assert a._nav_intent("I need to export something") == ("deliver", True)
    assert a._nav_intent("take me to the color page")[0] == "color"
    # real WORK commands must NOT be hijacked by the nav router
    for cmd in ["sort the clips by length", "cut the fast gaming clips into 300-frame clips",
                "unzip and ingest my footage", "find every GPU moment and put them on a timeline",
                "reframe this to 9:16 and track the subject", "remove the ums and export the timeline"]:
        assert a._nav_intent(cmd)[1] is False, cmd


def test_reframe_intent_routing():
    sys.path.insert(0, os.path.join(ROOT, "surfaces"))
    import agent_core as a
    # one ratio -> that ratio; two/social -> all (ratio=None)
    assert a._reframe_intent("reframe this to 9:16 and track the subject") == ({"ratio": "9:16"}, True)
    assert a._reframe_intent("crop it to 1:1 and 9:16 on the subject") == ({"ratio": None}, True)
    assert a._reframe_intent("make this vertical, tracking the subject") == ({"ratio": "9:16"}, True)
    # NOT a reframe -> not routed
    assert a._reframe_intent("crop out the logo")[1] is False        # 'crop' with no ratio/aspect
    assert a._reframe_intent("sort the clips by length")[1] is False
    assert a._reframe_intent("cut this into 300-frame clips")[1] is False


def test_export_intent_routing():
    sys.path.insert(0, os.path.join(ROOT, "surfaces"))
    import agent_core as a
    for cmd in ["render the timeline out to a video", "export the timeline", "publish all my videos",
                "export all the videos"]:
        assert a._export_intent(cmd) is True, cmd
    # specific export formats + package must NOT be hijacked (they route to their own tools)
    for cmd in ["export for premiere", "export a drt for the workstation", "save the media package",
                "export an edl for avid", "sort the clips by length"]:
        assert a._export_intent(cmd) is False, cmd


# ------------------------------------------------------- Codex MCP bridge (surfaces/mcp_server.py)
def test_mcp_server_tool_defs_match_agent_core():
    sys.path.insert(0, os.path.join(ROOT, "surfaces"))
    import mcp_server, agent_core
    defs = mcp_server._tool_defs()
    assert len(defs) == len(agent_core.TOOLS)
    names = {d["name"] for d in defs}
    assert names == set(agent_core.DISPATCH.keys())
    # OpenAI function-calling "parameters" IS the MCP "inputSchema" - no conversion, so it must round-trip
    where = next(d for d in defs if d["name"] == "where_is_it")
    assert where["inputSchema"]["type"] == "object"


def test_mcp_server_call_tool_dispatches_and_loud_fails_unknown():
    sys.path.insert(0, os.path.join(ROOT, "surfaces"))
    import mcp_server
    # where_is_it's exact wording depends on whether anything has been rendered on THIS box yet (empty
    # -> "Nothing's been rendered..."; otherwise a real deliverables listing) - assert it dispatched to
    # the real tool (not an error/exception string) rather than pinning one specific phrasing.
    r = mcp_server._call_tool("where_is_it", {})
    assert r and not r.startswith("ERROR")
    assert mcp_server._call_tool("not_a_real_tool", {}) == "ERROR: unknown tool 'not_a_real_tool'"


@pytest.mark.parametrize("fail", [False, True])
def test_mcp_tool_diagnostics_leave_protocol_stdout_clean(monkeypatch, capsys, fail):
    sys.path.insert(0, os.path.join(ROOT, "surfaces"))
    import mcp_server

    def noisy_tool():
        print("Rendering progress")
        if fail:
            raise RuntimeError("render failed")
        return "done"

    monkeypatch.setitem(mcp_server.agent_core.DISPATCH, "noisy_test_tool", noisy_tool)
    result = mcp_server._call_tool("noisy_test_tool", {})
    assert result == ("ERROR: render failed" if fail else "done")
    captured = capsys.readouterr()
    assert captured.out == "" and captured.err == "Rendering progress\n"
    print("protocol restored")
    assert capsys.readouterr().out == "protocol restored\n"
