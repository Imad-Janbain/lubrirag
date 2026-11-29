# AI Filmmaking Pipeline

Multi-agent system that turns a one-line concept into a finished short film:

```
Idea → Story → Screenplay → Story Bible → Storyboard → Reference assets → Shots
     → Video (generate → QC → regenerate) → Voice / Ambience / Score → Film QC → Edit → Final
```

Zero Python dependencies (stdlib only) + `ffmpeg`. Runs fully offline in `--mock` mode.

## Quick start

```bash
# offline demo: canned agents + ffmpeg placeholder media, exercises every stage incl. the QC loop
python -m ai_film.cli "A detective discovers that his future self is committing the murders." \
    --project out/recursion --mock --length 60

# real LLM agents (needs ANTHROPIC_API_KEY); media backends still placeholders until you wire them
python -m ai_film.cli "..." --project out/recursion --length 90 --genre thriller --tone "slow dread"
```

Output folder:

| File | Stage | Produced by |
|---|---|---|
| `story.json` | logline, characters, world, themes, 3 acts, scene list | `StoryAgent` |
| `screenplay.json` / `.fountain` | action + dialogue per scene | `ScreenwriterAgent` |
| `bible.json` | canonical character/location prompts, style, palette, voices | `DirectorAgent` |
| `shotlist.json` | every shot: camera, action, dialogue, duration, resolved prompt, refs, QC status | `StoryboardAgent` + `ShotAgent` |
| `refs/` | character sheets + location plates (reused for every video shot) | image backend |
| `shots/` | one clip per attempt, `S02_SH01_a2.mp4` = scene 2, shot 1, attempt 2 | video backend |
| `audio/` | per-line TTS, per-shot ambience, score | TTS / audio backend |
| `qc_report.json` | story-level continuity / coherence / pacing issues | `FilmQCAgent` |
| `edl.json` | edit decision list (order, transitions, subtitles) | `Editor` |
| `<title>_final.mp4` | rendered film | `Editor` (ffmpeg) |

## Architecture

```
ai_film/
  models.py           typed artifacts (Idea, Story, Screenplay, StoryBible, Shot, QCReport, EDL...)
  llm.py              LLM abstraction: AnthropicLLM (urllib, no SDK) / MockLLM
  agents/
    story.py          Idea -> Story
    screenwriter.py   Story -> Screenplay
    director.py       Story + Screenplay -> StoryBible   (consistency source of truth)
    storyboard.py     Screenplay scene -> shots (3-8s, one action each)
    shot.py           injects bible fragments + reference images into each shot prompt (deterministic)
    qc.py             ShotQC (vision critic on sampled frames) + FilmQCAgent (story-level)
  generators/
    base.py           protocols: ImageGenerator, VideoGenerator, TTS, AudioGenerator, VisionCritic
    mock.py           offline ffmpeg-based implementations (with simulated bad takes)
    anthropic_critic.py  real multimodal critic (frames + refs -> rubric JSON)
    template_real.py  skeleton for wiring Higgsfield / Runway / Kling / ElevenLabs / Suno ...
  audio.py            TTS casting from bible voices, timing inside shots, ambience, score
  editing.py          EDL builder + ffmpeg render (mix, subtitles, transitions, grade)
  orchestrator.py     stage runner with JSON checkpoints and the generate/QC/regenerate loop
  cli.py
```

### How consistency is enforced
1. `DirectorAgent` writes one **canonical `visual_prompt` per character and location**. The
   `ShotAgent` never paraphrases it; it concatenates it verbatim into every shot prompt.
2. Reference images are generated once from those prompts (`refs/`) and attached to every
   shot that features the character/location, so the video backend can condition on them.
3. `ShotQC` samples frames from each clip and asks a vision critic to score
   character consistency, continuity, visual quality, action match against the references.
   Fail → the critic's `fix_prompt_delta` is appended and the shot is regenerated
   (up to `--max-attempts`). Still failing → kept and tagged `[NEEDS HUMAN REVIEW]`.
4. `FilmQCAgent` reviews the whole shot list against the screenplay for story-level issues.

### Human in the loop
Every stage is a JSON checkpoint. Edit `bible.json` (recast a character, change the palette)
then rerun with `--from assets` to regenerate refs, shots, audio and the cut. Edit
`shotlist.json` and rerun with `--from video`. Nothing upstream is recomputed.

## Wiring real backends
Implement the protocols in `generators/base.py` (see `template_real.py`) and register them in
`cli.build_backends`. The agents and orchestrator are backend-agnostic. Recommended mapping:

| Protocol | Good fits |
|---|---|
| `ImageGenerator` | Flux, Imagen, Higgsfield image models |
| `VideoGenerator` | image-to-video with reference conditioning (Kling, Runway Gen-4, Veo, Higgsfield) |
| `TTS` | ElevenLabs (create one voice per bible character, cache the id) |
| `AudioGenerator` | Stable Audio / Suno for score, ElevenLabs SFX for ambience |
| `VisionCritic` | `AnthropicVisionCritic` (ships here) |

## Extending
- Parallel generation: shots are independent; wrap the video loop in a `ThreadPoolExecutor`.
- Lip sync: after TTS, pass `audio/<shot>_dlg*.wav` to a lip-sync model before QC.
- Per-act score: split the music cue in `audio.py` by `Scene.act`.
- Cost control: `Shot.attempts` + a budget counter in the orchestrator.
