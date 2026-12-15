# Configuration and outputs

Use the [setup script](reviewer-installation.md) to create the project environment and Hermes configuration. `.env.example` is a development template; setup writes the selected model and transport values into ignored local state.

## Local configuration

| Setting | Purpose |
| --- | --- |
| `LLM_BASE_URL` | Local Ollama OpenAI-compatible endpoint; Hermes setup uses `http://127.0.0.1:11434/v1` |
| `LLM_MODEL`, `LLM_NUM_CTX` | Orchestrator model and context; setup selects `devstral-small-2:hermes-static` with 65,536 tokens |
| `VLM_MODEL` | Vision override; current setup selects `gemma4:12b` |
| `VP_RESOLVE_BACKEND` | Use `mcp` for the supported vendor ResolveMCP transport |
| `VP_TRANSCRIBE_BACKEND` | Use `whispercpp` to require the installed native CLI and model; see the [Hermes guide](reviewer-installation.md#transcription-and-troubleshooting) for other modes |
| `VP_WHISPERCPP_MODEL` | Optional path to the Whisper model file |
| `VP_CUDA_DIR` | Explicit demo CUDA DLL directory; leave unset for the editor/playbook baseline. See the [demo runtime option](#demo-runtime-option) and its DLL-loading limitation |
| `VP_MCP_TOOLS` | Optional comma-separated tool names to expose; filtering does not remove code dependencies |
| `OLLAMA_MODELS`, `HF_HOME` | Optional cache locations for Ollama and Hugging Face assets |

Hermes configuration lives in `vendor/hermes-home/config.yaml`. Setup also writes overrides to `data/model_config.json`; editing `.env` alone may not change an existing override. Use the agent's `get_setting` and `set_setting` tools for supported runtime settings. Keep local settings and credentials untracked.

## Saved outputs

Ask the agent “Where did you save it?” to call `where_is_it`. `tools/output_paths.py` defines these categories:

| Folder under `data/` | Contents |
| --- | --- |
| `resolve_render/` | Resolve renders |
| `publish_for_media/` | Default social-delivery output; configurable through `publish_dir` |
| `packages/` | Media bundles with manifest and HTML preview |
| `cuts/`, `extracts/` | Split segments and content extracts |
| `reframes/`, `highlights/` | Reframed media and highlight clips |
| `recipes/` | Edit recipes and timeline interchange files |
| `edits/` | Ripple-removed edits |
| `archives/` | Resolve project archives |

Preparation indexes and caches live under `data/`; setup reports live under `data/setup/`. Preserve caches to reuse preparation. To reset an example, identify its output files and named Resolve timeline, then remove only those outputs after saving any work you need. Do not clear all of `data/` as a routine reset.

## Demo runtime option

Demos may use Ollama's CUDA DLLs for transcription performance. This is an explicit
local choice; setup continues to install the pinned public Whisper bundle for
editors and the playbook. Both paths use Hermes's native ARM64 Python 3.14.

After installing, fully quit Hermes and set the directory containing the chosen
Ollama CUDA DLLs in the PowerShell session used to launch it. For a standard Ollama
installation, the directory may be under
`$env:LOCALAPPDATA\Programs\Ollama\lib\ollama\cuda_v13`; confirm the actual location
and compatible DLLs on the demo machine before setting it:

```powershell
$env:VP_CUDA_DIR = 'C:\path\to\Ollama\lib\ollama\cuda_v13'
.\deploy\run-hermes.ps1 -Desktop
```

This setting adds a DLL search directory; it does not replace DLLs beside
`whisper-cli.exe`. The current wrapper puts the Whisper directory first on `PATH`,
and application-local DLLs can take precedence. Setting the variable alone is
therefore not proof that the public bundle uses Ollama's runtime. Verify the
loaded DLL paths during transcription before reporting demo performance. The
clean-install demo configuration still needs that validation; setup does not
automatically swap or remove bundled DLLs.

Record the Whisper build, model, Ollama version, loaded CUDA DLL paths, and cold
versus cached timings with the demo results. To return to the editor/playbook
baseline, fully quit Hermes, remove any persistent `VP_CUDA_DIR` setting, and launch
from a session without it:

```powershell
Remove-Item Env:VP_CUDA_DIR -ErrorAction SilentlyContinue
.\deploy\run-hermes.ps1 -Desktop
```

See the [runtime delivery decision](adr/0002-editor-and-demo-runtimes.md).
